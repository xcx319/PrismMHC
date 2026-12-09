"""Stage 2 v3 AR: S39-grade Joint Autoregressive Sidechain Mode Refiner for [15 pep + 59 contact MHC].

Brings EVERY key architectural secret of PrismMHC S39 (66.8% chi1 / 59.0% chi2 pre-PIPPack) into full
joint peptide + contact-MHC refinement:
1. Exact local backbone frame R_bb = [ex, ey, ez] per residue + Ramachandran (phi, psi) + bond ratios.
2. 3D local-frame directional edge vectors R_i^T (x_j - ca_i) inside 4-block Interface Graph Transformer.
3. Autoregressive 36-bin + bounded within-bin offset decoder (chi1 -> chi2 -> chi3 -> chi4) with exact
   2-branch symmetry-marginalized joint NLL (-logsumexp) + Huber offset + Proline pucker NLL.
4. Beam-search (W=4) exact joint mode decoding (NEVER averaging multimodal rotamer distributions!).
5. Exact S250 project_backbone(iterations=128) before sidechain build + 32-step GeometryLayer(ca_sigma=0.05).
6. Peptide-grouped 2-fold OOF training (--fold {all,0,1}) for unbiased Stage 3 policy learning.
"""
from pathlib import Path
import argparse
import collections
import hashlib
import json
import math
import os
import random
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(CODE_DIR / "inherited_code"))
sys.path.insert(0, str(CODE_DIR / "vendor"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stage2_joint import InterfaceGraphBlock, _rbf_dist, _collate_cache, _load_shards, _RESTYPE_1
from dataset_a2 import LockedTestA2Dataset
from eval_a2_full import score_predictions, chi1_accuracy
from path_a_geometry import restype_atom14_mask
from prismmhc.structure.sidechain_head import (
    _CONSTANTS as SC_CONST,
    _tables,
    _unit,
    _torsion,
    chi_from_coordinates,
    PRO,
)
from prismmhc.structure.chemical_decoder import build_from_chi
from prismmhc.structure.graph_projector import project_backbone
from prismmhc.structure.integrated_geometry import GeometryLayer, GeometryConfig

N_BINS = 36


def peptide_fold(peptide: str) -> int:
    return int(hashlib.md5(peptide.encode("utf-8")).hexdigest()[:8], 16) % 2


def _local_frames(xyz, chem_mask):
    """Build right-handed local N-CA-C frame R [B, N, 3, 3] and validity mask."""
    ca = xyz[:, :, 1]
    ex = _unit(xyz[:, :, 2] - ca)
    raw = xyz[:, :, 0] - ca
    orth = raw - (raw * ex).sum(-1, keepdim=True) * ex
    ey = _unit(orth)
    ez = torch.cross(ex, ey, dim=-1)
    R = torch.stack((ex, ey, ez), dim=-1)  # [B, N, 3, 3]
    ok = chem_mask[:, :, :3].all(-1) & (torch.linalg.vector_norm(orth, dim=-1) > 1e-5) & (torch.linalg.vector_norm(xyz[:, :, 2] - ca, dim=-1) > 1e-5)
    return R, ok


def _backbone_dihedrals_and_ratios(xyz, chem_mask, pep_mask):
    """Compute exact Ramachandran (phi, psi) sin/cos + valid flags + CA-N/CA-C bond ratios."""
    B, L = pep_mask.shape
    dev, dt = xyz.device, xyz.dtype
    bbt = torch.zeros(B, L, 2, 2, device=dev, dtype=dt)
    bbt[..., 1] = 1.0
    bbv = torch.zeros(B, L, 2, device=dev, dtype=torch.bool)
    if L > 1:
        sc, v = _torsion(torch.stack((xyz[:, :-1, 2], xyz[:, 1:, 0], xyz[:, 1:, 1], xyz[:, 1:, 2]), -2))
        bbt[:, 1:, 0] = sc
        bbv[:, 1:, 0] = v & chem_mask[:, :-1, 2] & chem_mask[:, 1:, :3].all(-1) & pep_mask[:, :-1] & pep_mask[:, 1:]
        sc, v = _torsion(torch.stack((xyz[:, :-1, 0], xyz[:, :-1, 1], xyz[:, :-1, 2], xyz[:, 1:, 0]), -2))
        bbt[:, :-1, 1] = sc
        bbv[:, :-1, 1] = v & chem_mask[:, :-1, :3].all(-1) & chem_mask[:, 1:, 0] & pep_mask[:, :-1] & pep_mask[:, 1:]
    missing = torch.zeros_like(bbt); missing[..., 1] = 1.0
    bbt = torch.where(bbv[..., None], bbt, missing)
    ca = xyz[:, :, 1]
    ca_n = (torch.linalg.vector_norm(xyz[:, :, 0] - ca, dim=-1) / 1.46 - 1.0).clamp(-1.0, 1.0)
    ca_c = (torch.linalg.vector_norm(xyz[:, :, 2] - ca, dim=-1) / 1.53 - 1.0).clamp(-1.0, 1.0)
    length = pep_mask.sum(-1).clamp_min(1).to(dt)
    rel_pos = torch.arange(L, device=dev, dtype=dt)[None].expand(B, -1) / length[:, None]
    len_norm = (length[:, None].expand(B, L) / 15.0)
    return torch.cat([
        bbt.flatten(-2), bbv.to(dt),
        ca_n[..., None], ca_c[..., None], rel_pos[..., None], len_norm[..., None],
    ], dim=-1)  # [B, L, 10]


def _extract_2branch_targets(true_a14, obs_mask, restypes):
    """Extract symmetry-equivalent 2-branch chi targets + proline pucker target (exact S39 convention)."""
    tab = _tables(true_a14.device)
    rt = restypes.long().clamp(0, 20)
    sc0, v0 = chi_from_coordinates(true_a14, rt, obs_mask)
    perm = tab["perm"][rt]  # [B, N, 14]
    swapped = torch.gather(true_a14, 2, perm[..., None].expand_as(true_a14))
    obs_sw = torch.gather(obs_mask.bool(), 2, perm)
    sc1, v1 = chi_from_coordinates(swapped, rt, obs_sw)
    chi_2b = torch.stack((sc0, sc1), dim=2)    # [B, N, 2, 4, 2]
    val_2b = torch.stack((v0, v1), dim=2)      # [B, N, 2, 4]
    is_pro = rt.eq(PRO)
    pro_valid = is_pro & v0[..., 0]
    pro_pucker = (sc0[..., 0, 0] > 0.0).long()  # 0=negative sin(chi1) endo, 1=positive exo
    # Zero out proline from ordinary chi NLL
    val_2b = val_2b & (~is_pro[:, :, None, None])
    return chi_2b, val_2b, pro_pucker, pro_valid


class JointARSidechainRefiner(nn.Module):
    """S39-grade Joint Autoregressive Mode Decoder over [15 pep + 59 contact MHC]."""

    def __init__(self, n_contact=59, d_model=256, n_blocks=4, n_heads=8, n_bins=N_BINS, dropout=0.12):
        super().__init__()
        self.n_contact = n_contact
        self.n_bins = n_bins
        self.rt_emb = nn.Embedding(21, 32)
        self.chain_emb = nn.Embedding(2, 16)
        self.pos_emb = nn.Embedding(15 + n_contact, 24)

        # Node raw dim: s(512) + rt(32) + chain(16) + pos(24) + cur_chi(8) + cur_valid(4) +
        #               ens_mean(8) + ens_conc(4) + rmsf(1) + bb_geom(10) + frame_ok(1) + clash_proxy(3) = 623
        self.node_in = nn.Sequential(
            nn.LayerNorm(623),
            nn.Linear(623, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.pair_proj = nn.Sequential(nn.LayerNorm(256), nn.Linear(256, 16))
        # Edge raw dim: rbf_ca(16) + rbf_cb(16) + rbf_sc(16) + dir_ca_local(3) + dir_cb_local(3) + pair(16) + same_chain(1) = 71
        self.edge_in = nn.Sequential(
            nn.LayerNorm(71),
            nn.Linear(71, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
        )
        self.blocks = nn.ModuleList([
            InterfaceGraphBlock(d_model=d_model, d_edge=64, n_heads=n_heads, dropout=dropout)
            for _ in range(n_blocks)
        ])
        self.ln_out = nn.LayerNorm(d_model)

        # Autoregressive chi1..4 categorical mode + bounded offset head (exact S39 design!)
        self.step_emb = nn.Embedding(4, 16)
        self.ar_head = nn.Sequential(
            nn.LayerNorm(d_model + 12 + 16),
            nn.Linear(d_model + 12 + 16, 192),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(192, 2 * n_bins),
        )
        self.proline_head = nn.Sequential(nn.Linear(d_model, 64), nn.SiLU(), nn.Linear(64, 2))
        self.register_buffer("centers", -math.pi + (torch.arange(n_bins) + 0.5) * (2.0 * math.pi / n_bins), persistent=True)

    def encode(self, b):
        B, Lp = b["pep_rt"].shape
        Nc = b["mhc_c_rt"].shape[1]
        N = Lp + Nc
        dev = b["pep_a14_in"].device

        pep_in = b["pep_a14_in"].float()
        mhc_in = b["mhc_c_in"].float()
        chem_p = b["chem_pep"].bool()
        chem_m = b["chem_mhc_c"].bool()
        prt = b["pep_rt"].long().clamp(0, 20)
        mrt = b["mhc_c_rt"].long().clamp(0, 20)
        pm = b["pep_mask"].bool()
        mm = chem_m.any(dim=-1)

        cur_chi_p, cur_vp = chi_from_coordinates(pep_in, prt, chem_p)
        cur_chi_m, cur_vm = chi_from_coordinates(mhc_in, mrt, chem_m)

        # Backbone dihedrals & ratios for peptide; zero-padded Ramachandran for non-contiguous contact MHC
        bb_p = _backbone_dihedrals_and_ratios(pep_in, chem_p, pm)  # [B, Lp, 10]
        m_ca = mhc_in[:, :, 1]
        m_can = (torch.linalg.vector_norm(mhc_in[:, :, 0] - m_ca, dim=-1) / 1.46 - 1.0).clamp(-1.0, 1.0)
        m_cac = (torch.linalg.vector_norm(mhc_in[:, :, 2] - m_ca, dim=-1) / 1.53 - 1.0).clamp(-1.0, 1.0)
        bb_m = pep_in.new_zeros((B, Nc, 10))
        bb_m[:, :, 1] = 1.0; bb_m[:, :, 3] = 1.0  # cos=1 fallback
        bb_m[:, :, 6] = m_can; bb_m[:, :, 7] = m_cac
        bb_all = torch.cat([bb_p, bb_m], dim=1)  # [B, N, 10]

        xyz_all = torch.cat([pep_in, mhc_in], dim=1)
        cm_all = torch.cat([chem_p, chem_m], dim=1)
        node_mask = torch.cat([pm, mm], dim=1)

        # Local right-handed backbone frames R [B, N, 3, 3]
        R_all, frame_ok = _local_frames(xyz_all, cm_all)

        ca_all = xyz_all[:, :, 1, :]
        has_cb = cm_all[:, :, 4]
        cb_all = torch.where(has_cb[..., None], xyz_all[:, :, 4, :], ca_all)
        d_ca = torch.cdist(ca_all, ca_all).clamp(max=20.0)
        d_cb = torch.cdist(cb_all, cb_all).clamp(max=20.0)
        sc_m = cm_all[:, :, 4:].float()
        sc_cent = (xyz_all[:, :, 4:] * sc_m[..., None]).sum(dim=2) / sc_m.sum(dim=2, keepdim=True).clamp_min(1.0)
        sc_cent = torch.where(sc_m.sum(dim=2, keepdim=True) > 0, sc_cent, ca_all)
        d_sc = torch.cdist(sc_cent, sc_cent).clamp(max=20.0)

        # 3D local-frame directional unit vectors from node i to node j: R_i^T (x_j - ca_i)
        vec_ca = ca_all[:, None, :, :] - ca_all[:, :, None, :]  # [B, N, N, 3]
        vec_cb = cb_all[:, None, :, :] - ca_all[:, :, None, :]
        dir_ca = _unit(torch.einsum("bikl,bijk->bijl", R_all, vec_ca)) * frame_ok[:, :, None, None].float()
        dir_cb = _unit(torch.einsum("bikl,bijk->bijl", R_all, vec_cb)) * frame_ok[:, :, None, None].float()

        eye = torch.eye(N, device=dev, dtype=torch.bool)[None]
        d_non_self = d_sc.masked_fill(eye | (~node_mask[:, None, :]), 99.0)
        clash_proxy = torch.stack([
            (d_non_self < 3.5).float().sum(-1) / 5.0,
            (d_non_self < 5.0).float().sum(-1) / 10.0,
            d_non_self.min(dim=-1).values.clamp(max=12.0) / 12.0,
        ], dim=-1)

        s_all = torch.cat([b["s_pep"].float(), b["s_mhc_c"].float()], dim=1)
        rt_all = torch.cat([prt, mrt], dim=1)
        ch_id = torch.cat([torch.zeros(Lp, dtype=torch.long, device=dev), torch.ones(Nc, dtype=torch.long, device=dev)])[None].expand(B, N)
        pos_id = torch.arange(N, device=dev)[None].expand(B, N)

        node_raw = torch.cat([
            s_all, self.rt_emb(rt_all), self.chain_emb(ch_id), self.pos_emb(pos_id),
            torch.cat([cur_chi_p, cur_chi_m], dim=1).reshape(B, N, 8),
            torch.cat([cur_vp, cur_vm], dim=1).float(),
            torch.cat([b["pep_chi_mean"].float(), b["mhc_chi_mean"].float()], dim=1).reshape(B, N, 8),
            torch.cat([b["pep_chi_conc"].float(), b["mhc_chi_conc"].float()], dim=1),
            torch.cat([b["pep_ca_rmsf"].float(), b["mhc_ca_rmsf"].float()], dim=1)[..., None],
            bb_all, frame_ok.float()[..., None], clash_proxy,
        ], dim=-1)
        x = self.node_in(node_raw)

        p_feat = self.pair_proj(b["pair_pc"].float())
        pair_full = x.new_zeros((B, N, N, 16))
        pair_full[:, :Lp, Lp:, :] = p_feat
        pair_full[:, Lp:, :Lp, :] = p_feat.transpose(1, 2)
        same_chain = (ch_id[:, :, None] == ch_id[:, None, :]).float()[..., None]
        edge_raw = torch.cat([
            _rbf_dist(d_ca, 0.0, 16.0, 16),
            _rbf_dist(d_cb, 0.0, 16.0, 16),
            _rbf_dist(d_sc, 0.0, 16.0, 16),
            dir_ca, dir_cb, pair_full, same_chain,
        ], dim=-1)
        edge_feat = self.edge_in(edge_raw)

        for blk in self.blocks:
            x = blk(x, edge_feat, node_mask)
        return self.ln_out(x), node_mask, rt_all

    def _ar_step(self, ctx, prefix, valid, ci):
        st = self.step_emb.weight[ci].expand(*ctx.shape[:-1], 16)
        inp = torch.cat((ctx, prefix.flatten(-2), valid.to(ctx.dtype), st), dim=-1)
        out = self.ar_head(inp)
        n = self.n_bins
        return out[..., :n], out[..., n:].tanh() * (math.pi / n)

    def _teacher_forced(self, ctx, sc_target, val_target, sched_prob=0.10):
        prefix = torch.zeros_like(sc_target)
        valid = torch.zeros_like(val_target)
        logits_l, offs_l = [], []
        for ci in range(4):
            lg, off = self._ar_step(ctx, prefix, valid, ci)
            logits_l.append(lg); offs_l.append(off)
            ix = lg.argmax(-1)
            ang = self.centers[ix] + off.gather(-1, ix[..., None]).squeeze(-1)
            pred_sc = torch.stack((ang.sin(), ang.cos()), dim=-1).detach()
            use_true = val_target[..., ci]
            if self.training and sched_prob > 0.0:
                use_true = use_true & (torch.rand_like(ang) > sched_prob)
            val_ci = torch.where(use_true[..., None], sc_target[..., ci, :], pred_sc)
            sel = F.one_hot(torch.full_like(ix, ci), 4).bool()
            prefix = torch.where(sel[..., None], val_ci[..., None, :], prefix)
            valid = valid | sel
        return torch.stack(logits_l, dim=-2), torch.stack(offs_l, dim=-2)

    def compute_loss(self, b, pep_weight=1.6, mhc_weight=1.0, residual_weight=0.25, proline_weight=1.0):
        ctx, node_mask, rt_all = self.encode(b)
        B, Lp = b["pep_rt"].shape
        N = ctx.shape[1]
        n = self.n_bins

        true_all = torch.cat([b["target_pep"].float(), b["target_mhc_c"].float()], dim=1)
        obs_all = torch.cat([b["obs_pep"].bool(), b["obs_mhc_c"].bool()], dim=1)
        chi_2b, val_2b, pro_puck, pro_val = _extract_2branch_targets(true_all, obs_all, rt_all)

        branch_logs, branch_res, bins_l = [], [], []
        for br in range(2):
            sc = chi_2b[:, :, br]
            vm = val_2b[:, :, br]
            ang = torch.atan2(sc[..., 0], sc[..., 1])
            ix = torch.floor((ang + math.pi) / (2.0 * math.pi / n)).long().remainder(n)
            bins_l.append(ix)
            logits, offsets = self._teacher_forced(ctx, sc, vm, sched_prob=0.10)
            lp = logits.log_softmax(-1).gather(-1, ix[..., None]).squeeze(-1)
            branch_logs.append((lp * vm).sum(-1))
            obs_off = torch.atan2(torch.sin(ang - self.centers[ix]), torch.cos(ang - self.centers[ix]))
            pred_off = offsets.gather(-1, ix[..., None]).squeeze(-1)
            res = F.smooth_l1_loss(pred_off / (math.pi / n), obs_off / (math.pi / n), reduction="none")
            branch_res.append((res * vm).sum(-1) / vm.sum(-1).clamp_min(1))

        same_val = (val_2b[:, :, 0] == val_2b[:, :, 1]).all(-1)
        distinct = ((bins_l[0] != bins_l[1]) & val_2b[:, :, 0]).any(-1)
        use_alt = same_val & distinct
        lp_2 = torch.stack(branch_logs, dim=-1)
        lp_2 = torch.stack((lp_2[..., 0], lp_2[..., 1].masked_fill(~use_alt, -torch.inf)), dim=-1)
        nchi = val_2b[:, :, 0].sum(-1)
        nll = -torch.logsumexp(lp_2, dim=-1) / nchi.clamp_min(1)
        resp = lp_2.softmax(-1).detach()
        res_loss = (torch.stack(branch_res, dim=-1) * resp).sum(-1)

        # Sample weights: crystal 2.5x + long-peptide 1.25x, plus separate peptide vs MHC balancing
        sw = torch.where(b["is_crystal"], 2.5, b["quality"].clamp(0.5, 1.0))
        pep_lens = b["pep_mask"].sum(-1)
        sw = sw * torch.where(pep_lens >= 11, 1.25, 1.0)
        chain_w = torch.cat([
            torch.full((Lp,), float(pep_weight), device=ctx.device),
            torch.full((N - Lp,), float(mhc_weight), device=ctx.device),
        ])[None].expand(B, N)
        elig = (nchi > 0) & node_mask

        def _agg(val_t, mask_t, cw_t=None):
            w = mask_t.to(val_t.dtype) * sw[:, None]
            if cw_t is not None:
                w = w * cw_t
            return (val_t * w).sum() / w.sum().clamp_min(1e-8)

        l_nll_pep = _agg(nll[:, :Lp], elig[:, :Lp])
        l_nll_mhc = _agg(nll[:, Lp:], elig[:, Lp:])
        l_nll = _agg(nll, elig, chain_w)
        l_res = _agg(res_loss, elig, chain_w)
        pro_lg = self.proline_head(ctx)
        pv = pro_val & node_mask
        l_pro = _agg(F.cross_entropy(pro_lg.reshape(-1, 2), pro_puck.flatten(), reduction="none").reshape(B, N), pv, chain_w)
        loss = l_nll + residual_weight * l_res + proline_weight * l_pro
        return loss, {
            "nll_pep": float(l_nll_pep.detach()),
            "nll_mhc": float(l_nll_mhc.detach()),
            "res": float(l_res.detach()),
            "pro": float(l_pro.detach()),
        }

    @torch.no_grad()
    def predict_beams(self, b, beam_width=4, project_pep_bb=True):
        """Exact autoregressive beam-search (W=4) + S250 project_backbone(128) + build_from_chi."""
        ctx, node_mask, rt_all = self.encode(b)
        B, Lp = b["pep_rt"].shape
        N, D = ctx.shape[1], ctx.shape[2]
        n = self.n_bins
        M = B * N
        ctx_f = ctx.reshape(M, D)
        rt_f = rt_all.reshape(M).clamp(0, 20)
        chem_chi = _tables(ctx.device)["valid"][rt_f] & (~rt_f.eq(PRO)[:, None])

        prefix = ctx.new_zeros((M, 1, 4, 2))
        valid = torch.zeros((M, 1, 4), device=ctx.device, dtype=torch.bool)
        scores = ctx.new_zeros((M, 1))
        chi1_logits_all = None

        for ci in range(4):
            w = prefix.shape[1]
            lg, off = self._ar_step(ctx_f[:, None].expand(-1, w, -1), prefix, valid, ci)
            if ci == 0:
                chi1_logits_all = lg[:, 0].reshape(B, N, n)  # marginal chi1 logits [B, N, 36]
            lp = lg.log_softmax(-1)
            absent = torch.full_like(lp, -torch.inf); absent[..., 0] = 0.0
            lp = torch.where(chem_chi[:, ci, None, None], lp, absent)
            new_sc, idx = (scores[..., None] + lp).flatten(1).topk(min(beam_width, w * n), dim=-1)
            parent = idx // n
            choice = idx % n
            gather = parent[..., None, None].expand(-1, -1, 4, 2)
            next_p = prefix.gather(1, gather)
            next_v = valid.gather(1, parent[..., None].expand(-1, -1, 4))
            sel_off = off.gather(1, parent[..., None].expand(-1, -1, n)).gather(-1, choice[..., None]).squeeze(-1)
            ang = self.centers[choice] + sel_off
            sc = torch.stack((ang.sin(), ang.cos()), dim=-1)
            fb = torch.zeros_like(sc); fb[..., 1] = 1.0
            sc = torch.where(chem_chi[:, ci, None, None], sc, fb)
            next_p[:, :, ci] = sc
            next_v[:, :, ci] = chem_chi[:, ci, None]
            prefix, valid, scores = next_p, next_v, new_sc

        pro_puck = self.proline_head(ctx).argmax(-1)  # [B, N]
        beams = prefix.reshape(B, N, -1, 4, 2)        # [B, N, W, 4, 2]
        beam_lp = scores.reshape(B, N, -1)            # [B, N, W]

        # Project peptide backbone via exact S250 project_backbone(iterations=128) BEFORE sidechain build!
        pep_bb = b["pep_a14_in"].float()
        chem_p = b["chem_pep"].bool()
        if project_pep_bb:
            proj = project_backbone(pep_bb, b["pep_rt"].long(), chem_p, iterations=128, ca_sigma=0.5, frame_sigma=0.75, damping=0.01)
            pep_bb = torch.cat((proj[:, :, :4], torch.zeros_like(proj[:, :, 4:])), dim=2)

        pred_pep = build_from_chi(
            pep_bb, b["pep_rt"].long(), beams[:, :Lp, 0], chem_p,
            proline_pucker=pro_puck[:, :Lp], backbone_mode="preserve",
        )
        pred_mhc_c = build_from_chi(
            b["mhc_c_in"].float(), b["mhc_c_rt"].long(), beams[:, Lp:, 0], b["chem_mhc_c"].bool(),
            proline_pucker=pro_puck[:, Lp:], backbone_mode="preserve",
        )
        return {
            "pred_pep": pred_pep,
            "pred_mhc_c": pred_mhc_c,
            "pep_beams_sc": beams[:, :Lp],            # [B, Lp, W, 4, 2]
            "pep_beam_lp": beam_lp[:, :Lp],           # [B, Lp, W]
            "pep_chi1_logits36": chi1_logits_all[:, :Lp],
            "mhc_chi1_logits36": chi1_logits_all[:, Lp:],
            "pep_pro_pucker": pro_puck[:, :Lp],
            "mhc_pro_pucker": pro_puck[:, Lp:],
        }


_GEOM32_CACHE = {}


def apply_s250_geometry_polish(pred_pep_np, pred_mhc_np, pep_rt_np, pep_len, device="cuda:0"):
    L = int(pep_len)
    seq = "".join(_RESTYPE_1[int(r)] for r in pep_rt_np[:L])
    chem_p = restype_atom14_mask[pep_rt_np[:L]].astype(bool)
    key = str(device)
    if key not in _GEOM32_CACHE:
        _GEOM32_CACHE[key] = GeometryLayer(GeometryConfig(
            iterations=32, damping=0.1, max_atom_step=0.20,
            ca_sigma=0.05, atom_sigma=0.75, plane_sigma=0.05,
            clash_overlap=0.30, clash_sigma=0.05,
            chirality_min_volume=0.50, chirality_weight=100.0,
            torsion_sigma_deg=1.0, omega_sigma=0.10,
        ))
    p_t = torch.from_numpy(pred_pep_np[:L].copy()).to(device=device, dtype=torch.float32)
    m_t = torch.from_numpy(chem_p).to(device=device, dtype=torch.bool)
    p_proj = _GEOM32_CACHE[key](p_t, m_t, seq, return_diagnostics=False)
    out_pep = pred_pep_np.copy()
    out_pep[:L] = p_proj.cpu().numpy()
    return out_pep, pred_mhc_np


@torch.no_grad()
def _eval_val_ar(model, val_rows, device):
    model.eval()
    perm = SC_CONST["perm"]
    by_kind = collections.defaultdict(lambda: {"p_hv": [], "m_sc": [], "p_c1_ok": 0, "p_c1_tot": 0, "m_c1_ok": 0, "m_c1_tot": 0})
    for s in range(0, len(val_rows), 16):
        chunk = val_rows[s:s + 16]
        b = _collate_cache(chunk, device)
        out = model.predict_beams(b, beam_width=4, project_pep_bb=False)
        pp = out["pred_pep"].cpu().numpy()
        pm = out["pred_mhc_c"].cpu().numpy()
        tp = b["target_pep"].cpu().numpy(); op = b["obs_pep"].cpu().numpy().astype(bool)
        tm = b["target_mhc_c"].cpu().numpy(); om = b["obs_mhc_c"].cpu().numpy().astype(bool)
        prt = b["pep_rt"].cpu().numpy(); mrt = b["mhc_c_rt"].cpu().numpy()
        for k, r in enumerate(chunk):
            st = by_kind[r["kind"]]
            L = len(r["peptide"])
            # Symmetry-aware heavy RMSD
            sq = 0.0; n = 0
            for i in range(L):
                oi = op[k, i]
                if not oi.any(): continue
                ri = int(prt[k, i]); p1 = pp[k, i]; p2 = p1[perm[ri]]
                sq += min(float(((p1[oi] - tp[k, i, oi]) ** 2).sum()), float(((p2[oi] - tp[k, i, oi]) ** 2).sum()))
                n += int(oi.sum())
            st["p_hv"].append(math.sqrt(sq / max(1, n)))
            om_sc = om[k, :, 4:]
            st["m_sc"].append(float(np.sqrt(np.square(pm[k, :, 4:][om_sc] - tm[k, :, 4:][om_sc]).sum(-1).mean())))
            _, pok, ptot = chi1_accuracy(pp[k, :L], tp[k, :L], op[k, :L], prt[k, :L])
            _, mok, mtot = chi1_accuracy(pm[k], tm[k], om[k], mrt[k])
            st["p_c1_ok"] += pok; st["p_c1_tot"] += ptot
            st["m_c1_ok"] += mok; st["m_c1_tot"] += mtot
    res = {}
    for k, st in by_kind.items():
        res[k] = {
            "n": len(st["p_hv"]),
            "pep_heavy_mean": round(float(np.mean(st["p_hv"])), 4),
            "pep_heavy_med": round(float(np.median(st["p_hv"])), 4),
            "mhc_sc_mean": round(float(np.mean(st["m_sc"])), 4),
            "pep_chi1": round(st["p_c1_ok"] / max(1, st["p_c1_tot"]), 4),
            "mhc_chi1": round(st["m_c1_ok"] / max(1, st["m_c1_tot"]), 4),
        }
    model.train()
    return res


def cmd_train(a):
    device = torch.device(f"cuda:{a.gpu}")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)

    train_rows_all, cidx = _load_shards(a.cache_dir, "train")
    val_rows, _ = _load_shards(a.cache_dir, "val")
    if a.fold == "all":
        train_rows = train_rows_all
    else:
        held = int(a.fold)
        train_rows = [r for r in train_rows_all if peptide_fold(r["peptide"]) != held]

    crys = [r for r in train_rows if r["kind"] == "crystal"]
    boltz = [r for r in train_rows if r["kind"] != "crystal"]
    print(f"Stage 2 v3 AR [fold={a.fold}] train: crystal={len(crys)}, boltz_fullsc={len(boltz)} | val={len(val_rows)}", flush=True)

    c_bkt = collections.defaultdict(list)
    for r in crys: c_bkt[min(max(len(r["peptide"]), 8), 13)].append(r)
    b_bkt = collections.defaultdict(list)
    for r in boltz: b_bkt[min(max(len(r["peptide"]), 8), 13)].append(r)
    len_w = {8: 0.12, 9: 0.36, 10: 0.18, 11: 0.17, 12: 0.14, 13: 0.03}

    def sample_bkt(bkt, n, rng):
        ks = [k for k in sorted(bkt.keys()) if len(bkt[k]) > 0]
        ps = np.array([len_w.get(k, 0.02) for k in ks], dtype=np.float64); ps /= ps.sum()
        return [bkt[int(L)][rng.integers(len(bkt[int(L)]))] for L in rng.choice(ks, size=n, p=ps)]

    model = JointARSidechainRefiner(n_contact=len(cidx), d_model=256, n_blocks=4, n_heads=8, n_bins=N_BINS, dropout=a.dropout).to(device)
    print(f"JointARSidechainRefiner params: {sum(p.numel() for p in model.parameters()):,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.95))
    ema = {k: (v.detach().float().clone() if torch.is_floating_point(v) else v.detach().clone()) for k, v in model.state_dict().items()}
    a.run_dir.mkdir(parents=True, exist_ok=True)

    best_score = 1e9
    rng = np.random.default_rng(a.seed)
    t0 = time.time()

    for step in range(1, a.steps + 1):
        batch_rows = sample_bkt(c_bkt, 8, rng) + sample_bkt(b_bkt, 8, rng)
        b = _collate_cache(batch_rows, device)

        if step < 200:
            lr = a.lr * step / 200.0
        else:
            prog = (step - 200) / max(1, a.steps - 200)
            lr = a.min_lr + 0.5 * (a.lr - a.min_lr) * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        loss, stats = model.compute_loss(b, pep_weight=1.8, mhc_weight=1.0, residual_weight=0.25, proline_weight=1.0)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite AR loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        with torch.no_grad():
            for k, v in model.state_dict().items():
                if torch.is_floating_point(v):
                    ema[k].mul_(0.995).add_(v.detach().float(), alpha=0.005)
                else:
                    ema[k].copy_(v)

        if step % 250 == 0 or step == a.steps:
            print(json.dumps({"fold": a.fold, "step": step, "lr": round(lr, 7), "loss": round(float(loss.item()), 4), **stats, "elapsed_s": round(time.time() - t0, 1)}), flush=True)

        if step % a.val_every == 0 or step == a.steps:
            backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema, strict=True)
            val = _eval_val_ar(model, val_rows, device)
            model.load_state_dict(backup, strict=True)
            c = val["crystal"]; bv = val.get("boltz", c)
            if a.pep_select:
                score = (
                    c["pep_heavy_mean"] + 0.45 * c["pep_heavy_med"] - 0.90 * c["pep_chi1"]
                    + 0.30 * (bv["pep_heavy_mean"] - 0.80 * bv["pep_chi1"])
                )
            else:
                score = (
                    c["pep_heavy_mean"] + 0.40 * c["pep_heavy_med"] + 0.45 * c["mhc_sc_mean"]
                    - 0.45 * c["pep_chi1"] - 0.30 * c["mhc_chi1"]
                    + 0.25 * (bv["pep_heavy_mean"] + 0.45 * bv["mhc_sc_mean"] - 0.35 * bv["pep_chi1"])
                )
            print(f"VAL_AR [fold={a.fold}] step={step} score={score:.4f} (best={best_score:.4f}) {json.dumps(val)}", flush=True)
            if score < best_score:
                best_score = score
                torch.save({"ema": {k: v.cpu() for k, v in ema.items()}, "step": step, "fold": a.fold, "contact_idx": cidx, "n_bins": N_BINS, "val": val}, a.run_dir / "best_stage2_ar.pt")

    (a.run_dir / "COMPLETE.json").write_text(json.dumps({"fold": a.fold, "steps": a.steps, "best_val_score": best_score, "elapsed_s": round(time.time() - t0, 1)}, indent=2))
    print(f"STAGE2_AR_DONE [fold={a.fold}] best_score={best_score:.4f} elapsed={time.time()-t0:.1f}s", flush=True)


@torch.no_grad()
def cmd_eval(a):
    device = torch.device(f"cuda:{a.gpu}")
    ck = torch.load(a.stage2_ckpt, map_location="cpu", weights_only=False)
    cidx = list(ck["contact_idx"])
    model = JointARSidechainRefiner(n_contact=len(cidx), d_model=256, n_blocks=4, n_heads=8, n_bins=ck.get("n_bins", N_BINS), dropout=0.0).to(device)
    model.load_state_dict(ck["ema"], strict=True)
    model.eval()

    a.outdir.mkdir(parents=True, exist_ok=True)
    test_rows, _ = _load_shards(a.cache_dir, "test")
    ds = LockedTestA2Dataset(a.gpfs_root)
    N = len(ds.records)
    pred_pep_geo = np.zeros((N, 15, 14, 3), dtype=np.float32)
    pred_mhc_geo = np.zeros((N, 180, 14, 3), dtype=np.float32)

    for s in range(0, len(test_rows), 8):
        chunk = test_rows[s:s + 8]
        b = _collate_cache(chunk, device)
        out = model.predict_beams(b, beam_width=4, project_pep_bb=True)
        pp = out["pred_pep"].cpu().numpy()
        pm_c = out["pred_mhc_c"].cpu().numpy()
        for k, r in enumerate(chunk):
            idx = r["idx"]
            full_mhc = r["mhc_a14_in"].numpy().copy()
            full_mhc[cidx] = pm_c[k]
            p_g, m_g = apply_s250_geometry_polish(pp[k], full_mhc, r["pep_rt"].numpy(), len(r["peptide"]), device=device)
            pred_pep_geo[idx] = p_g
            pred_mhc_geo[idx] = m_g

    ret65_path = a.gpfs_root / "code/retained65_pdbs.json"
    retained65 = set(json.loads(ret65_path.read_text())) if ret65_path.exists() else None
    rows_geo, rep_geo = score_predictions(ds, pred_pep_geo, pred_mhc_geo, np.asarray(cidx), retained65)
    (a.outdir / "summary_full.json").write_text(json.dumps(rep_geo, indent=2))
    (a.outdir / "per_complex_full.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows_geo))
    np.savez_compressed(a.outdir / "predictions.npz", pep_atom14=pred_pep_geo, mhc_atom14=pred_mhc_geo)
    print("STAGE2_AR_EVAL_COMPLETE " + json.dumps(rep_geo, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("train")
    p1.add_argument("--cache-dir", type=Path, required=True)
    p1.add_argument("--run-dir", type=Path, required=True)
    p1.add_argument("--fold", choices=["all", "0", "1"], default="all")
    p1.add_argument("--steps", type=int, default=5000)
    p1.add_argument("--val-every", type=int, default=500)
    p1.add_argument("--lr", type=float, default=3e-4)
    p1.add_argument("--min-lr", type=float, default=1e-5)
    p1.add_argument("--dropout", type=float, default=0.12)
    p1.add_argument("--wd", type=float, default=0.02)
    p1.add_argument("--pep-select", action="store_true")
    p1.add_argument("--gpu", type=int, default=0)
    p1.add_argument("--seed", type=int, default=2033)

    p2 = sub.add_parser("eval")
    p2.add_argument("--gpfs-root", type=Path, default=Path.home() / "gpfs/prismmhc_a2_joint")
    p2.add_argument("--cache-dir", type=Path, required=True)
    p2.add_argument("--stage2-ckpt", type=Path, required=True)
    p2.add_argument("--outdir", type=Path, required=True)
    p2.add_argument("--gpu", type=int, default=0)

    a = ap.parse_args()
    if a.cmd == "train":
        cmd_train(a)
    else:
        cmd_eval(a)


if __name__ == "__main__":
    main()
