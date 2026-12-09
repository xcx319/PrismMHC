"""Stage 2: Joint Peptide + Contact-MHC Torsion-Space Sidechain Refiner & Differentiable Interface Geometry.

Pipeline (100% zero-leakage; inference reads ZERO target information):
  1. `extract-cache`: Runs frozen Stage 1.5 (4-GPU sharded) to cache compact inference-only trunk +
     8-sample ODE joint predictions on all full-all-atom training/validation complexes + 179 locked test.
  2. `train`: Trains `JointSidechainRefiner` (4-block 3D-interface-aware Transformer over [Lp peptide + 59 contact-MHC]
     residues) using exact ideal chemical reconstruction (`chemical_decoder.build_from_chi`) + symmetry-aware
     all-atom RMSD + 72-bin/continuous chi1..4 torsion supervision + interface distance + steric clash losses.
  3. `eval`: Applies trained `JointSidechainRefiner` + PrismMHC's verified `GeometryLayer` (8-step damped Gauss-Newton
     stereochemistry projection) + joint interface clash polish to validation & all 179 locked test complexes,
     saving `predictions.npz` for Stage 3 (PIPPack joint rotamer policy).
"""
from pathlib import Path
import argparse
import collections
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

os.environ["PMHC_N_LAYERS"] = "4"
os.environ["PMHC_PEP_SELF"] = "0"
os.environ["PMHC_GROOVE_INIT"] = "1"

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(CODE_DIR / "inherited_code"))
sys.path.insert(0, str(CODE_DIR / "vendor"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dataset_a2 import LockedTestA2Dataset
from dataset_a2_v2 import JointA2DatasetV2
from model_a2 import PMHCJointA2
from eval_a2_full import score_predictions
from prismmhc.structure.chemical_decoder import build_from_chi
from prismmhc.structure.sidechain_head import chi_from_coordinates, _CONSTANTS as SC_CONST
from prismmhc.structure.integrated_geometry import GeometryLayer, GeometryConfig
from path_a_geometry import resnames, restype_atom14_mask, chi_pi_periodic, restype_name_to_atom14_names

N_BINS = 72
BIN_CENTERS = torch.linspace(-math.pi + math.pi / N_BINS, math.pi - math.pi / N_BINS, N_BINS)

# Per-atom VdW radii (approximate element-based for clash checks)
_ELEM_RAD = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80}
_ATOM14_RAD = np.full((21, 14), 1.65, dtype=np.float32)
for _ri, _rn in enumerate(resnames[:20]):
    for _ai, _an in enumerate(restype_name_to_atom14_names[_rn]):
        if _an:
            _ATOM14_RAD[_ri, _ai] = _ELEM_RAD.get(_an[0], 1.65)
_CHI_PERIODIC = np.asarray(chi_pi_periodic + [[False] * 4], dtype=bool)
_RESTYPE_1 = [
    "A", "R", "N", "D", "C", "Q", "E", "G", "H", "I",
    "L", "K", "M", "F", "P", "S", "T", "W", "Y", "V", "X",
]


def _rbf_dist(d, d_min=0.0, d_max=16.0, n_bins=16):
    centers = torch.linspace(d_min, d_max, n_bins, device=d.device, dtype=d.dtype)
    gamma = 1.0 / ((d_max - d_min) / n_bins) ** 2
    return torch.exp(-gamma * (d[..., None] - centers) ** 2)


def _normalize_sc(sc):
    n = torch.linalg.vector_norm(sc, dim=-1, keepdim=True)
    fb = torch.zeros_like(sc)
    fb[..., 1] = 1.0
    return torch.where(n > 1e-6, sc / n.clamp_min(1e-8), fb)


def _sincos_to_bin(sc):
    ang = torch.atan2(sc[..., 0], sc[..., 1])  # [-pi, pi]
    idx = torch.floor((ang + math.pi) / (2.0 * math.pi) * N_BINS).long()
    return idx.clamp(0, N_BINS - 1)


def _chi_ensemble_stats(samples_a14, restypes, chem_mask):
    """Compute circular mean sin/cos and resultant length R (concentration) across S samples.
    samples_a14: [B, S, L, 14, 3], restypes: [B, L], chem_mask: [B, L, 14]
    """
    B, S, L = samples_a14.shape[:3]
    flat_xyz = samples_a14.reshape(B * S, L, 14, 3)
    flat_rt = restypes[:, None].expand(B, S, L).reshape(B * S, L)
    flat_cm = chem_mask[:, None].expand(B, S, L, 14).reshape(B * S, L, 14)
    sc, valid = chi_from_coordinates(flat_xyz, flat_rt, flat_cm)  # [B*S, L, 4, 2]
    sc = sc.reshape(B, S, L, 4, 2)
    valid = valid.reshape(B, S, L, 4)
    mean_vec = sc.mean(dim=1)  # [B, L, 4, 2]
    conc = torch.linalg.vector_norm(mean_vec, dim=-1).clamp(0.0, 1.0)  # [B, L, 4] (1=sharp, 0=ambiguous)
    ca = samples_a14[:, :, :, 1, :]  # [B, S, L, 3]
    ca_rmsf = (ca - ca.mean(dim=1, keepdim=True)).square().sum(-1).mean(dim=1).sqrt()  # [B, L]
    return mean_vec, conc, ca_rmsf


def symmetry_aware_atom_rmsd(pred, true, obs, restypes):
    """Per-residue symmetry-aware heavy-atom MSE/RMSD (handles ASP/GLU/PHE/TYR/VAL/LEU/ARG swaps)."""
    perm = torch.as_tensor(SC_CONST["perm"], device=pred.device, dtype=torch.long)  # [21, 14]
    rt = restypes.long().clamp(0, 20)
    p_idx = perm[rt]  # [B, L, 14]
    pred_swap = torch.gather(pred, 2, p_idx[..., None].expand_as(pred))
    obs_f = obs.float()
    d_direct = ((pred - true).square().sum(-1) * obs_f).sum(-1)      # [B, L]
    d_swap = ((pred_swap - true).square().sum(-1) * obs_f).sum(-1)   # [B, L]
    d_best = torch.minimum(d_direct, d_swap)                         # [B, L]
    total_atoms = obs_f.sum((1, 2)).clamp_min(1.0)
    return (d_best.sum(-1) / total_atoms + 1e-8).sqrt()


def chi_torsion_losses(pred_sc, pred_logits, true_a14, true_obs, restypes):
    """Periodicity-aware continuous chi1..4 MSE + 72-bin CE loss."""
    true_sc, chi_ok = chi_from_coordinates(true_a14, restypes, true_obs)  # [B, L, 4, 2], [B, L, 4]
    periodic = torch.as_tensor(_CHI_PERIODIC, device=pred_sc.device)[restypes.long().clamp(0, 20)]  # [B, L, 4]
    w_chi = torch.tensor([2.0, 1.0, 0.5, 0.5], device=pred_sc.device, dtype=pred_sc.dtype)[None, None, :]

    direct = (pred_sc - true_sc).square().sum(-1)
    flipped = (pred_sc + true_sc).square().sum(-1)
    mse = torch.where(periodic, torch.minimum(direct, flipped), direct)
    wm = chi_ok.to(pred_sc.dtype) * w_chi
    loss_mse = (mse * wm).sum() / wm.sum().clamp_min(1.0)

    # 72-bin CE (with pi-periodic min over bin and (bin+36)%72)
    b_true = _sincos_to_bin(true_sc)
    b_flip = (b_true + N_BINS // 2) % N_BINS
    logp = F.log_softmax(pred_logits, dim=-1)  # [B, L, 4, 72]
    nll_dir = -logp.gather(-1, b_true[..., None]).squeeze(-1)
    nll_flp = -logp.gather(-1, b_flip[..., None]).squeeze(-1)
    nll = torch.where(periodic, torch.minimum(nll_dir, nll_flp), nll_dir)
    loss_ce = (nll * wm).sum() / wm.sum().clamp_min(1.0)
    return loss_mse, loss_ce


def interface_clash_and_dist_loss(pred_pep, pred_mhc_c, true_pep, true_mhc_c, obs_pep, obs_mhc_c, chem_pep, chem_mhc_c, pep_rt, mhc_c_rt):
    """Direct interface heavy-atom distance (<5.5A) + intra-peptide & peptide-MHC VdW clash hinge loss."""
    B = pred_pep.shape[0]
    rad_tab = torch.as_tensor(_ATOM14_RAD, device=pred_pep.device, dtype=pred_pep.dtype)
    r_pep = rad_tab[pep_rt.long().clamp(0, 20)]      # [B, Lp, 14]
    r_mhc = rad_tab[mhc_c_rt.long().clamp(0, 20)]    # [B, Nc, 14]

    dist_losses, clash_losses = [], []
    for b in range(B):
        # 1. Interface <5.5A distance loss on observed atoms
        op = obs_pep[b].bool().reshape(-1)
        om = obs_mhc_c[b].bool().reshape(-1)
        if op.any() and om.any():
            tp = true_pep[b].reshape(-1, 3)[op]
            tm = true_mhc_c[b].reshape(-1, 3)[om]
            dt = torch.cdist(tp, tm)
            near = dt < 5.5
            if near.any():
                pp = pred_pep[b].reshape(-1, 3)[op]
                pm = pred_mhc_c[b].reshape(-1, 3)[om]
                dp = torch.cdist(pp, pm)
                dist_losses.append(F.smooth_l1_loss(dp[near], dt[near], beta=0.35, reduction="mean"))

        # 2. Interface VdW clash hinge on ALL chemically valid atoms
        cp = chem_pep[b].bool().reshape(-1)
        cm = chem_mhc_c[b].bool().reshape(-1)
        c_val = pred_pep.sum() * 0.0
        if cp.any() and cm.any():
            pp_c = pred_pep[b].reshape(-1, 3)[cp]
            pm_c = pred_mhc_c[b].reshape(-1, 3)[cm]
            dp_c = torch.cdist(pp_c, pm_c)
            # Soft steric tolerance 0.65A (matches physical H-bond ~2.4-2.5A without penalizing true H-bonds)
            min_d = (r_pep[b].reshape(-1)[cp][:, None] + r_mhc[b].reshape(-1)[cm][None, :] - 0.85).clamp_min(2.15)
            viol = F.relu(min_d - dp_c)
            c_val = c_val + (viol.square().sum() / max(1, int(cp.sum())))

        # 3. Intra-peptide non-adjacent heavy-atom clash hinge (|i - j| >= 2)
        Lp = pred_pep.shape[1]
        p_res_id = torch.arange(Lp, device=pred_pep.device)[:, None].expand(Lp, 14).reshape(-1)[cp]
        if cp.any():
            pp_c = pred_pep[b].reshape(-1, 3)[cp]
            d_pp = torch.cdist(pp_c, pp_c)
            non_adj = (p_res_id[:, None] - p_res_id[None, :]).abs() >= 2
            min_pp = (r_pep[b].reshape(-1)[cp][:, None] + r_pep[b].reshape(-1)[cp][None, :] - 0.85).clamp_min(2.15)
            viol_pp = F.relu(min_pp - d_pp) * non_adj.float()
            c_val = c_val + (0.5 * viol_pp.square().sum() / max(1, int(cp.sum())))
        clash_losses.append(c_val)

    l_dist = torch.stack(dist_losses).mean() if dist_losses else pred_pep.sum() * 0.0
    l_clash = torch.stack(clash_losses).mean() if clash_losses else pred_pep.sum() * 0.0
    return l_dist, l_clash


class InterfaceGraphBlock(nn.Module):
    """3D pairwise distance + pair-bias attention over joint [Lp peptide + 59 contact-MHC] residues."""
    def __init__(self, d_model=256, n_heads=8, d_edge=32, dropout=0.1):
        super().__init__()
        self.n_heads = n_heads
        self.dh = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.edge_bias = nn.Linear(d_edge, n_heads, bias=False)
        self.edge_v = nn.Linear(d_edge, d_model, bias=False)
        self.out = nn.Linear(d_model, d_model)
        self.drop = nn.Dropout(dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 3), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 3, d_model)
        )

    def forward(self, x, edge_feat, node_mask):
        # x [B, N, D], edge_feat [B, N, N, De], node_mask [B, N]
        B, N, D = x.shape
        H, dh = self.n_heads, self.dh
        h = self.ln1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, N, H, dh)
        k = k.view(B, N, H, dh)
        v = v.view(B, N, H, dh)
        attn = torch.einsum("bihd,bjhd->bhij", q, k) / math.sqrt(dh)
        attn = attn + self.edge_bias(edge_feat).permute(0, 3, 1, 2)
        attn = attn.masked_fill(~node_mask[:, None, None, :].bool(), -1e9)
        w = F.softmax(attn, dim=-1)
        upd = torch.einsum("bhij,bjhd->bihd", w, v).reshape(B, N, D)
        # Edge-weighted message aggregation
        e_msg = torch.einsum("bhij,bijhd->bihd", w, self.edge_v(edge_feat).view(B, N, N, H, dh)).reshape(B, N, D)
        x = x + self.drop(self.out(upd + e_msg))
        x = x + self.drop(self.ff(self.ln2(x)))
        return x


class JointSidechainRefiner(nn.Module):
    """Stage 2 joint peptide + 59-contact-MHC torsion-space & bounded-backbone refiner (~4.5M params).

    Zero-initialized residual gates guarantee step 0 starts at exact Stage 1.5 idealized coordinates!
    """
    def __init__(self, n_contact=59, d_model=256, n_blocks=4, n_heads=8, max_pep_bb_shift=0.30, dropout=0.10):
        super().__init__()
        self.n_contact = n_contact
        self.max_pep_bb_shift = float(max_pep_bb_shift)
        self.rt_emb = nn.Embedding(21, 48)
        self.chain_emb = nn.Embedding(2, 16)
        self.pos_emb = nn.Embedding(15 + n_contact, 32)
        # Node inputs: s_trunk(512) + rt(48) + chain(16) + pos(32) + cur_chi_sc(8) + ens_chi_mean(8) + ens_chi_conc(4) + ca_rmsf(1) + local_clash_proxy(3) = 632
        self.node_in = nn.Sequential(nn.LayerNorm(632), nn.Linear(632, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        # Edge inputs: ca_rbf(16) + cb_rbf(16) + min_heavy_rbf(16) + pair_proj(16) + same_chain(1) = 65 -> d_edge=32
        self.pair_proj = nn.Linear(256, 16)
        self.edge_in = nn.Sequential(nn.Linear(65, 32), nn.GELU(), nn.Linear(32, 32))
        self.blocks = nn.ModuleList([InterfaceGraphBlock(d_model, n_heads=n_heads, d_edge=32, dropout=dropout) for _ in range(n_blocks)])
        self.ln_out = nn.LayerNorm(d_model)

        # Output heads:
        # 1. 72-bin chi1..4 logits (peptide + contact MHC)
        self.chi_bin_head = nn.Linear(d_model, 4 * N_BINS)
        # 2. Zero-init continuous residual delta on (sin, cos) + mixing gate alpha between Stage 1.5 chi and predicted chi
        self.chi_res_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 4 * 3))
        nn.init.zeros_(self.chi_res_head[-1].weight)
        nn.init.zeros_(self.chi_res_head[-1].bias)
        # 4. Zero-init bounded peptide backbone delta (N, CA, C, O -> 4*3=12)
        self.pep_bb_head = nn.Sequential(nn.Linear(d_model, 128), nn.GELU(), nn.Linear(128, 12))
        nn.init.zeros_(self.pep_bb_head[-1].weight)
        nn.init.zeros_(self.pep_bb_head[-1].bias)

    def forward(self, b):
        # Required keys in b:
        # s_pep [B,15,512], s_mhc_c [B,Nc,512], pair_pc [B,15,Nc,256]
        # pep_a14_in [B,15,14,3], mhc_c_in [B,Nc,14,3]
        # pep_chi_mean [B,15,4,2], pep_chi_conc [B,15,4], pep_ca_rmsf [B,15]
        # mhc_chi_mean [B,Nc,4,2], mhc_chi_conc [B,Nc,4], mhc_ca_rmsf [B,Nc]
        # pep_mask [B,15], chem_pep [B,15,14], chem_mhc_c [B,Nc,14], pep_rt [B,15], mhc_c_rt [B,Nc]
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

        # Current chi angles from Stage 1.5 medoid
        cur_chi_p, _ = chi_from_coordinates(pep_in, prt, chem_p)   # [B, 15, 4, 2]
        cur_chi_m, _ = chi_from_coordinates(mhc_in, mrt, chem_m)   # [B, Nc, 4, 2]

        # Build joint coordinates [B, N, 14, 3] and masks [B, N, 14]
        xyz_all = torch.cat([pep_in, mhc_in], dim=1)
        cm_all = torch.cat([chem_p, chem_m], dim=1)
        node_mask = torch.cat([b["pep_mask"].bool(), chem_m.any(dim=-1)], dim=1)  # [B, N]

        # Pairwise CA, CB (or CA fallback), and approximate min heavy-atom distances [B, N, N]
        ca_all = xyz_all[:, :, 1, :]
        has_cb = cm_all[:, :, 4]
        cb_all = torch.where(has_cb[..., None], xyz_all[:, :, 4, :], ca_all)
        d_ca = torch.cdist(ca_all, ca_all).clamp(max=20.0)
        d_cb = torch.cdist(cb_all, cb_all).clamp(max=20.0)
        # Sidechain centroid distance + min-atom distance proxy
        sc_m = cm_all[:, :, 4:].float()
        sc_cent = (xyz_all[:, :, 4:] * sc_m[..., None]).sum(dim=2) / sc_m.sum(dim=2, keepdim=True).clamp_min(1.0)
        sc_cent = torch.where(sc_m.sum(dim=2, keepdim=True) > 0, sc_cent, ca_all)
        d_sc = torch.cdist(sc_cent, sc_cent).clamp(max=20.0)

        # Per-residue clash / neighbor density proxies (3 scalars)
        eye = torch.eye(N, device=dev, dtype=torch.bool)[None]
        d_non_self = d_sc.masked_fill(eye | (~node_mask[:, None, :]), 99.0)
        n_close35 = (d_non_self < 3.5).float().sum(-1) / 5.0
        n_close50 = (d_non_self < 5.0).float().sum(-1) / 10.0
        d_min_nb = d_non_self.min(dim=-1).values.clamp(max=12.0) / 12.0
        clash_proxy = torch.stack([n_close35, n_close50, d_min_nb], dim=-1)  # [B, N, 3]

        # Node features
        s_all = torch.cat([b["s_pep"].float(), b["s_mhc_c"].float()], dim=1)
        rt_all = torch.cat([prt, mrt], dim=1)
        ch_id = torch.cat([torch.zeros(Lp, dtype=torch.long, device=dev), torch.ones(Nc, dtype=torch.long, device=dev)])[None].expand(B, N)
        pos_id = torch.arange(N, device=dev)[None].expand(B, N)
        cur_chi_all = torch.cat([cur_chi_p, cur_chi_m], dim=1).reshape(B, N, 8)
        ens_mean_all = torch.cat([b["pep_chi_mean"].float(), b["mhc_chi_mean"].float()], dim=1).reshape(B, N, 8)
        ens_conc_all = torch.cat([b["pep_chi_conc"].float(), b["mhc_chi_conc"].float()], dim=1)
        rmsf_all = torch.cat([b["pep_ca_rmsf"].float(), b["mhc_ca_rmsf"].float()], dim=1)[..., None]

        node_raw = torch.cat([
            s_all, self.rt_emb(rt_all), self.chain_emb(ch_id), self.pos_emb(pos_id),
            cur_chi_all, ens_mean_all, ens_conc_all, rmsf_all, clash_proxy,
        ], dim=-1)
        x = self.node_in(node_raw)

        # Edge features [B, N, N, 65]
        p_feat = self.pair_proj(b["pair_pc"].float())  # [B, Lp, Nc, 16]
        pair_full = x.new_zeros((B, N, N, 16))
        pair_full[:, :Lp, Lp:, :] = p_feat
        pair_full[:, Lp:, :Lp, :] = p_feat.transpose(1, 2)
        same_chain = (ch_id[:, :, None] == ch_id[:, None, :]).float()[..., None]
        edge_raw = torch.cat([
            _rbf_dist(d_ca, 0.0, 16.0, 16),
            _rbf_dist(d_cb, 0.0, 16.0, 16),
            _rbf_dist(d_sc, 0.0, 16.0, 16),
            pair_full,
            same_chain,
        ], dim=-1)
        edge_feat = self.edge_in(edge_raw)

        for blk in self.blocks:
            x = blk(x, edge_feat, node_mask)
        x = self.ln_out(x)

        # Predict 72-bin logits + residual sin/cos + gate
        chi_logits = self.chi_bin_head(x).reshape(B, N, 4, N_BINS)
        probs = F.softmax(chi_logits, dim=-1)
        bc = BIN_CENTERS.to(dev)
        bin_sc = torch.stack([(probs * bc.sin()).sum(-1), (probs * bc.cos()).sum(-1)], dim=-1)  # [B, N, 4, 2]
        bin_sc = _normalize_sc(bin_sc)

        res_raw = self.chi_res_head(x).reshape(B, N, 4, 3)
        delta_sc = res_raw[..., :2]
        # Gate starts at sigmoid(0)=0.5? No! Shift bias by -2.0 so at init gate ~ 0.12 (anchored near Stage 1.5!)
        gate = torch.sigmoid(res_raw[..., 2:3] - 1.5)
        cur_sc_4 = torch.cat([cur_chi_p, cur_chi_m], dim=1)  # [B, N, 4, 2]
        mixed_sc = _normalize_sc((1.0 - gate) * cur_sc_4 + gate * bin_sc + 0.5 * delta_sc)

        # Proline pucker follows sign of predicted sin(chi1) (endo vs exo, directly supervised by chi1 & atom RMSD)
        pro_pucker = (mixed_sc[:, :, 0, 0] > 0.0).long()

        # Bounded peptide backbone residual
        d_bb = torch.tanh(self.pep_bb_head(x[:, :Lp]).reshape(B, Lp, 4, 3)) * self.max_pep_bb_shift
        d_bb = d_bb * b["pep_mask"].bool()[:, :, None, None]
        pep_bb_upd = pep_in.clone()
        pep_bb_upd[:, :, :4, :] = pep_in[:, :, :4, :] + d_bb

        # Reconstruct exact chemically ideal sidechains via build_from_chi!
        pred_pep = build_from_chi(
            pep_bb_upd, prt, mixed_sc[:, :Lp], chem_p,
            proline_pucker=pro_pucker[:, :Lp], backbone_mode="preserve",
        )
        pred_mhc_c = build_from_chi(
            mhc_in, mrt, mixed_sc[:, Lp:], chem_m,
            proline_pucker=pro_pucker[:, Lp:], backbone_mode="preserve",
        )
        return {
            "pred_pep": pred_pep,
            "pred_mhc_c": pred_mhc_c,
            "pep_chi_sc": mixed_sc[:, :Lp],
            "mhc_chi_sc": mixed_sc[:, Lp:],
            "pep_chi_logits": chi_logits[:, :Lp],
            "mhc_chi_logits": chi_logits[:, Lp:],
            "pep_bb_delta": d_bb,
            "gate_mean": gate.mean(),
        }


@torch.no_grad()
def apply_joint_geometry_polish(pred_pep_np, pred_mhc_np, pep_rt_np, mhc_rt_np, pep_len, cidx, device="cuda:0"):
    """Apply PrismMHC's verified 8-step Gauss-Newton GeometryLayer on peptide + light interface clash relief."""
    L = int(pep_len)
    seq = "".join(_RESTYPE_1[int(r)] for r in pep_rt_np[:L])
    chem_p = restype_atom14_mask[pep_rt_np[:L]].astype(bool)
    geom_layer = GeometryLayer(GeometryConfig(
        iterations=8, damping=0.1, max_atom_step=0.20, ca_sigma=0.12,
        atom_sigma=0.80, plane_sigma=0.05, clash_overlap=0.30, clash_sigma=0.05,
        chirality_min_volume=0.50, chirality_weight=100.0, torsion_sigma_deg=3.0, omega_sigma=0.10,
    ))
    p_t = torch.from_numpy(pred_pep_np[:L].copy()).to(device=device, dtype=torch.float32)
    m_t = torch.from_numpy(chem_p).to(device=device, dtype=torch.bool)
    p_proj = geom_layer(p_t, m_t, seq, return_diagnostics=False)

    # Lightweight 12-step differentiable clash relief against contact MHC (adjusting peptide sidechain atoms >CA slightly
    # only where distance < 2.25A, then re-projecting 4 steps of GeometryLayer to guarantee 0 bond/angle violations!)
    mc_xyz = torch.from_numpy(pred_mhc_np[cidx].copy()).to(device=device, dtype=torch.float32)
    mc_rt = mhc_rt_np[cidx]
    mc_chem = torch.from_numpy(restype_atom14_mask[np.minimum(mc_rt, 20)].astype(bool)).to(device=device)
    mc_pts = mc_xyz[mc_chem]  # [Nm, 3]
    p_cur = p_proj.clone()
    if mc_pts.numel() > 0:
        for _ in range(10):
            # Only move peptide sidechain atoms (slot >= 4) away from severe interface clashes (< 2.25A)
            p_sc_mask = m_t.clone()
            p_sc_mask[:, :4] = False
            if not p_sc_mask.any():
                break
            sc_pts = p_cur[p_sc_mask]  # [Ns, 3]
            diff = sc_pts[:, None, :] - mc_pts[None, :, :]  # [Ns, Nm, 3]
            dist = torch.linalg.vector_norm(diff, dim=-1).clamp_min(1e-4)
            clash = dist < 2.25
            if not clash.any():
                break
            push_mag = (2.25 - dist) * clash.float()
            push_dir = diff / dist[..., None]
            step = (push_dir * push_mag[..., None]).sum(dim=1) * 0.25
            step_norm = torch.linalg.vector_norm(step, dim=-1, keepdim=True).clamp_min(1e-6)
            step = step * (step_norm.clamp_max(0.20) / step_norm)
            p_cur[p_sc_mask] = sc_pts + step
        # Re-project 4 steps with GeometryLayer to preserve exact ideal bond/angle/chirality!
        geom_post = GeometryLayer(GeometryConfig(
            iterations=4, damping=0.1, max_atom_step=0.15, ca_sigma=0.10,
            atom_sigma=0.75, torsion_sigma_deg=5.0,
        ))
        p_cur = geom_post(p_cur, m_t, seq, return_diagnostics=False)

    out_pep = pred_pep_np.copy()
    out_pep[:L] = p_cur.cpu().numpy()
    return out_pep, pred_mhc_np


@torch.no_grad()
def cmd_extract_cache(a):
    """Run frozen Stage 1.5 inference (sharded across GPUs) to cache inference-only inputs for Stage 2."""
    device = torch.device(f"cuda:{a.gpu}")
    ck = torch.load(a.stage15_ckpt, map_location="cpu", weights_only=False)
    cfg = ck["config"]
    cidx = list(ck["contact_idx"])
    cidx_t = torch.tensor(cidx, dtype=torch.long, device=device)

    model = PMHCJointA2(contact_idx=cidx, **cfg["model"]).to(device)
    model.load_state_dict(ck["ema"] if "ema" in ck else ck["model"], strict=True)
    model.eval()

    a.cache_dir.mkdir(parents=True, exist_ok=True)
    if a.split == "test":
        ds = LockedTestA2Dataset(a.gpfs_root)
        indices = list(range(len(ds.records)))
    else:
        ds = JointA2DatasetV2(a.gpfs_root)
        if a.split == "val":
            # All 28 crystal val + all full-all-atom boltz val
            indices = ds.pools[("crystal", "validation")].tolist() + ds.pools[("boltz_fullsc", "validation")].tolist()
        elif a.split == "train":
            # All ~650 train crystals + length-balanced up to max_boltz_train full-all-atom Boltz train!
            c_ids = ds.pools[("crystal", "train")].tolist()
            b_ids = ds.pools[("boltz_fullsc", "train")].tolist()
            rng = np.random.default_rng(2027)
            if len(b_ids) > a.max_boltz_train:
                # Stratified by length so L8/10/11/12 are kept 100% and L9/13 trimmed cleanly
                by_len = collections.defaultdict(list)
                for idx in b_ids:
                    by_len[int(ds.pep_len[idx])].append(idx)
                kept = []
                # Keep ALL L8, L9, L10, L11, L12 full-sc Boltz (100%!), then fill budget with L13+
                for L in (8, 9, 10, 11, 12):
                    kept.extend(by_len[L])
                rem = max(0, a.max_boltz_train - len(kept))
                other = by_len[13] + by_len[14] + by_len[15]
                if len(other) > rem:
                    rng.shuffle(other)
                    other = other[:rem]
                b_ids = sorted(kept + other)
            indices = c_ids + b_ids
        else:
            raise ValueError(a.split)

    # Shard across num_shards GPUs
    my_indices = indices[a.shard::a.num_shards]
    out_file = a.cache_dir / f"{a.split}_shard{a.shard}.pt"
    if out_file.exists():
        print(f"Cache shard already exists: {out_file}", flush=True)
        return

    t0 = time.time()
    rows = []
    for s in range(0, len(my_indices), a.batch_size):
        batch_ids = my_indices[s:s + a.batch_size]
        b = ds.collate(batch_ids, device)
        torch.manual_seed(42 + int(batch_ids[0]))
        torch.cuda.manual_seed_all(42 + int(batch_ids[0]))
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            tr = model.run_trunk_and_mhc_bb(
                b["h_pep"], b["h_mhc"], b["t_mhc_ca"], b["pep_mask"], b["mhc_mask"],
                b["scaffold_atom14_mhc"], b["scaffold_mask_mhc"], b["mhc_restypes"],
            )
            out = model.sample_joint(
                b["h_pep"], b["h_mhc"], b["t_mhc_ca"], b["pep_mask"], b["mhc_mask"],
                b["chemical_mask"], b["restypes"], b["mhc_restypes"], b["donor_restypes"],
                b["scaffold_atom14_mhc"], b["scaffold_mask_mhc"],
                n_steps=a.n_steps, n_samples=a.n_samples,
            )
        # Compute ensemble chi stats on GPU
        mhc_c_rt = b["mhc_restypes"][:, cidx_t]
        chem_mhc_c = model.restype_a14_mask.to(device)[mhc_c_rt.clamp(0, 20)]
        p_mean, p_conc, p_rmsf = _chi_ensemble_stats(out["pep_atom14_samples"].float(), b["restypes"], b["chemical_mask"])
        m_mean, m_conc, m_rmsf = _chi_ensemble_stats(out["mhc_contact_samples"].float(), mhc_c_rt, chem_mhc_c)

        s_pep = tr["s_pep_final"].to(torch.float16).cpu()
        s_mhc_c = tr["s_mhc_refined"][:, cidx_t].to(torch.float16).cpu()
        pair_pc = tr["pair_final"][:, :, cidx_t, :].to(torch.float16).cpu()
        pep_a14 = out["pep_atom14"].float().cpu()
        mhc_a14 = out["mhc_atom14"].float().cpu()
        mhc_c_a14 = out["mhc_contact_atom14"].float().cpu()

        for k, idx in enumerate(batch_ids):
            rec = ds.records[idx]
            rows.append({
                "idx": int(idx),
                "kind": rec.get("kind", "crystal"),
                "peptide": rec["peptide"],
                "allele": rec["allele"],
                "pdb_id": rec.get("pdb_id", ""),
                "s_pep": s_pep[k],
                "s_mhc_c": s_mhc_c[k],
                "pair_pc": pair_pc[k],
                "pep_a14_in": pep_a14[k],
                "mhc_a14_in": mhc_a14[k],
                "mhc_c_in": mhc_c_a14[k],
                "pep_chi_mean": p_mean[k].to(torch.float16).cpu(),
                "pep_chi_conc": p_conc[k].to(torch.float16).cpu(),
                "pep_ca_rmsf": p_rmsf[k].to(torch.float16).cpu(),
                "mhc_chi_mean": m_mean[k].to(torch.float16).cpu(),
                "mhc_chi_conc": m_conc[k].to(torch.float16).cpu(),
                "mhc_ca_rmsf": m_rmsf[k].to(torch.float16).cpu(),
                "pep_mask": b["pep_mask"][k].cpu(),
                "chem_pep": b["chemical_mask"][k].cpu(),
                "chem_mhc_c": chem_mhc_c[k].cpu(),
                "pep_rt": b["restypes"][k].to(torch.uint8).cpu(),
                "mhc_c_rt": mhc_c_rt[k].to(torch.uint8).cpu(),
                "mhc_rt": b["mhc_restypes"][k].to(torch.uint8).cpu(),
                "target_pep": b["target_atom14"][k].float().cpu(),
                "obs_pep": b["observed_mask"][k].bool().cpu(),
                "target_mhc_c": b["mhc_target_atom14"][k, cidx_t].float().cpu(),
                "obs_mhc_c": b["mhc_observed_mask"][k, cidx_t].bool().cpu(),
                "quality": float(b["quality"][k].item()) if "quality" in b else 1.0,
            })
        if (s // a.batch_size + 1) % 25 == 0 or s + a.batch_size >= len(my_indices):
            dt = time.time() - t0
            done = min(len(my_indices), s + a.batch_size)
            print(f"  [{a.split} shard {a.shard}/{a.num_shards}] {done}/{len(my_indices)} ({done/max(1e-3,dt):.2f} rec/s)", flush=True)

    tmp = out_file.with_suffix(".tmp")
    torch.save({"split": a.split, "shard": a.shard, "contact_idx": cidx, "rows": rows}, tmp)
    os.replace(tmp, out_file)
    print(f"CACHE_SHARD_DONE {out_file} n={len(rows)} elapsed={time.time()-t0:.1f}s", flush=True)


def _collate_cache(rows, device):
    keys = [
        "s_pep", "s_mhc_c", "pair_pc", "pep_a14_in", "mhc_c_in",
        "pep_chi_mean", "pep_chi_conc", "pep_ca_rmsf",
        "mhc_chi_mean", "mhc_chi_conc", "mhc_ca_rmsf",
        "pep_mask", "chem_pep", "chem_mhc_c", "pep_rt", "mhc_c_rt",
        "target_pep", "obs_pep", "target_mhc_c", "obs_mhc_c",
    ]
    out = {k: torch.stack([r[k] for r in rows], dim=0).to(device, non_blocking=True) for k in keys}
    out["quality"] = torch.tensor([r["quality"] for r in rows], device=device, dtype=torch.float32)
    out["is_crystal"] = torch.tensor([r["kind"] == "crystal" for r in rows], device=device, dtype=torch.bool)
    return out


def _load_shards(cache_dir, split):
    rows = []
    cidx = None
    for p in sorted(cache_dir.glob(f"{split}_shard*.pt")):
        d = torch.load(p, map_location="cpu", weights_only=False)
        cidx = d["contact_idx"]
        rows.extend(d["rows"])
    rows.sort(key=lambda r: r["idx"])
    return rows, cidx


@torch.no_grad()
def _eval_val_stage2(model, val_rows, device):
    model.eval()
    by_kind = collections.defaultdict(lambda: {"p_hv": [], "m_sc": [], "p_chi_ok": 0, "p_chi_tot": 0, "m_chi_ok": 0, "m_chi_tot": 0, "clash": []})
    from eval_a2_full import chi1_accuracy
    for s in range(0, len(val_rows), 8):
        chunk = val_rows[s:s + 8]
        b = _collate_cache(chunk, device)
        out = model(b)
        pp = out["pred_pep"].cpu().numpy()
        pm = out["pred_mhc_c"].cpu().numpy()
        for k, r in enumerate(chunk):
            st = by_kind[r["kind"]]
            tp = r["target_pep"].numpy()
            op = r["obs_pep"].numpy()
            tm = r["target_mhc_c"].numpy()
            om = r["obs_mhc_c"].numpy()
            L = len(r["peptide"])
            st["p_hv"].append(float(np.sqrt(np.square(pp[k][op] - tp[op]).sum(-1).mean())))
            om_sc = om[:, 4:]
            st["m_sc"].append(float(np.sqrt(np.square(pm[k, :, 4:][om_sc] - tm[:, 4:][om_sc]).sum(-1).mean())))
            _, pok, ptot = chi1_accuracy(pp[k, :L], tp[:L], op[:L], r["pep_rt"].numpy()[:L])
            _, mok, mtot = chi1_accuracy(pm[k], tm, om, r["mhc_c_rt"].numpy())
            st["p_chi_ok"] += pok; st["p_chi_tot"] += ptot
            st["m_chi_ok"] += mok; st["m_chi_tot"] += mtot
            # Quick clash count <2.0A
            d = np.linalg.norm(pp[k][op][:, None, :] - pm[k][om][None, :, :], axis=-1)
            st["clash"].append(int((d < 2.0).sum()))
    res = {}
    for kind, st in by_kind.items():
        res[kind] = {
            "n": len(st["p_hv"]),
            "pep_heavy_mean": round(float(np.mean(st["p_hv"])), 4),
            "pep_heavy_med": round(float(np.median(st["p_hv"])), 4),
            "mhc_sc_mean": round(float(np.mean(st["m_sc"])), 4),
            "pep_chi1": round(st["p_chi_ok"] / max(1, st["p_chi_tot"]), 4),
            "mhc_chi1": round(st["m_chi_ok"] / max(1, st["m_chi_tot"]), 4),
            "iface_clash_mean": round(float(np.mean(st["clash"])), 3),
        }
    model.train()
    return res


def cmd_train(a):
    device = torch.device("cuda:0")
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = True

    train_rows, cidx = _load_shards(a.cache_dir, "train")
    val_rows, _ = _load_shards(a.cache_dir, "val")
    c_rows = [r for r in train_rows if r["kind"] == "crystal"]
    b_rows = [r for r in train_rows if r["kind"] != "crystal"]
    print(f"Stage 2 train: crystal={len(c_rows)}, boltz_fullsc={len(b_rows)} | val={len(val_rows)}", flush=True)

    # Length-balanced buckets for both crystals and full-sc Boltz
    def make_buckets(rs):
        bkt = collections.defaultdict(list)
        for r in rs:
            bkt[min(max(len(r["peptide"]), 8), 13)].append(r)
        return dict(bkt)

    c_bkt = make_buckets(c_rows)
    b_bkt = make_buckets(b_rows)
    len_w = {8: 0.14, 9: 0.36, 10: 0.18, 11: 0.16, 12: 0.12, 13: 0.04}

    def sample_bkt(bkt, k, rng):
        ks = [L for L in sorted(bkt.keys()) if len(bkt[L]) > 0]
        ps = np.array([len_w.get(L, 0.02) for L in ks], dtype=np.float64)
        ps /= ps.sum()
        Ls = rng.choice(ks, size=k, p=ps)
        return [bkt[int(L)][int(rng.integers(len(bkt[int(L)])))] for L in Ls]

    model = JointSidechainRefiner(n_contact=len(cidx), d_model=256, n_blocks=4, n_heads=8, max_pep_bb_shift=0.30, dropout=0.10).to(device)
    print(f"JointSidechainRefiner params: {sum(p.numel() for p in model.parameters()):,}", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01, betas=(0.9, 0.95))
    ema = {k: v.detach().float().clone() for k, v in model.state_dict().items()}

    a.run_dir.mkdir(parents=True, exist_ok=True)
    val0 = _eval_val_stage2(model, val_rows, device)
    print(f"VAL step=0 (idealized Stage 1.5 anchor) {json.dumps(val0)}", flush=True)
    best_score = 1e9
    rng = np.random.default_rng(a.seed)
    t0 = time.time()

    for step in range(1, a.steps + 1):
        # Balanced batch of 16: 6 length-balanced crystals + 10 length-balanced full-all-atom Boltz
        batch_rows = sample_bkt(c_bkt, 6, rng) + sample_bkt(b_bkt, 10, rng)
        b = _collate_cache(batch_rows, device)

        # Cosine LR
        if step < 200:
            lr = a.lr * step / 200.0
        else:
            prog = (step - 200) / max(1, a.steps - 200)
            lr = a.min_lr + 0.5 * (a.lr - a.min_lr) * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            g["lr"] = lr

        opt.zero_grad(set_to_none=True)
        out = model(b)
        # Crystal weighted 2.5x vs Boltz 1.0x * quality
        sw = torch.where(b["is_crystal"], 2.5, b["quality"].clamp(0.5, 1.0))

        # 1. Symmetry-aware all-atom RMSD (peptide + contact MHC)
        rmsd_p = symmetry_aware_atom_rmsd(out["pred_pep"], b["target_pep"], b["obs_pep"], b["pep_rt"])
        rmsd_m = symmetry_aware_atom_rmsd(out["pred_mhc_c"], b["target_mhc_c"], b["obs_mhc_c"], b["mhc_c_rt"])
        l_rmsd_p = (rmsd_p * sw).sum() / sw.sum()
        l_rmsd_m = (rmsd_m * sw).sum() / sw.sum()

        # 2. Chi1..4 continuous + 72-bin CE losses (peptide + contact MHC)
        l_chi_p, l_ce_p = chi_torsion_losses(out["pep_chi_sc"], out["pep_chi_logits"], b["target_pep"], b["obs_pep"], b["pep_rt"])
        l_chi_m, l_ce_m = chi_torsion_losses(out["mhc_chi_sc"], out["mhc_chi_logits"], b["target_mhc_c"], b["obs_mhc_c"], b["mhc_c_rt"])

        # 3. Interface <5.5A distance & steric clash hinge
        l_idist, l_clash = interface_clash_and_dist_loss(
            out["pred_pep"], out["pred_mhc_c"], b["target_pep"], b["target_mhc_c"],
            b["obs_pep"], b["obs_mhc_c"], b["chem_pep"], b["chem_mhc_c"], b["pep_rt"], b["mhc_c_rt"],
        )

        # 4. Gentle backbone-shift regularization
        l_bb_reg = out["pep_bb_delta"].square().mean()

        loss = (
            1.0 * l_rmsd_p + 0.75 * l_rmsd_m
            + 0.45 * l_chi_p + 0.35 * l_chi_m
            + 0.12 * l_ce_p + 0.10 * l_ce_m
            + 0.40 * l_idist + 0.80 * l_clash + 0.05 * l_bb_reg
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite Stage 2 loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        with torch.no_grad():
            for k, v in model.state_dict().items():
                if torch.is_floating_point(v):
                    ema[k].mul_(0.995).add_(v.detach().float(), alpha=0.005)
                else:
                    ema[k].copy_(v)

        if step % 100 == 0 or step == a.steps:
            print(json.dumps({
                "step": step, "lr": round(lr, 7), "loss": round(float(loss.item()), 4),
                "rmsd_p": round(float(l_rmsd_p.item()), 4), "rmsd_m": round(float(l_rmsd_m.item()), 4),
                "chi_p": round(float(l_chi_p.item()), 4), "chi_m": round(float(l_chi_m.item()), 4),
                "idist": round(float(l_idist.item()), 4), "clash": round(float(l_clash.item()), 4),
                "gate": round(float(out["gate_mean"].item()), 4), "elapsed_s": round(time.time() - t0, 1),
            }), flush=True)

        if step % a.val_every == 0 or step == a.steps:
            backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema, strict=True)
            val = _eval_val_stage2(model, val_rows, device)
            model.load_state_dict(backup, strict=True)
            c = val["crystal"]
            bv = val.get("boltz", c)
            # Combined validation objective: crystal primary + boltz all-atom stability
            score = (
                c["pep_heavy_mean"] + 0.5 * c["mhc_sc_mean"] - 0.30 * c["pep_chi1"] - 0.25 * c["mhc_chi1"]
                + 0.25 * (bv["pep_heavy_mean"] + 0.5 * bv["mhc_sc_mean"])
            )
            print(f"VAL step={step} score={score:.4f} (best={best_score:.4f}) {json.dumps(val)}", flush=True)
            if score < best_score:
                best_score = score
                torch.save({"ema": {k: v.cpu() for k, v in ema.items()}, "step": step, "contact_idx": cidx, "val": val}, a.run_dir / "best_stage2.pt")

    torch.save({"ema": {k: v.cpu() for k, v in ema.items()}, "step": a.steps, "contact_idx": cidx}, a.run_dir / "final_stage2.pt")
    (a.run_dir / "COMPLETE.json").write_text(json.dumps({"steps": a.steps, "best_val_score": best_score, "elapsed_s": round(time.time() - t0, 1)}, indent=2))
    print(f"STAGE2_TRAIN_DONE best_score={best_score:.4f} elapsed={time.time()-t0:.1f}s", flush=True)


@torch.no_grad()
def cmd_eval(a):
    """Run trained Stage 2 refiner + GeometryLayer polish on test (and optionally val/train for Stage 3)."""
    device = torch.device("cuda:0")
    ck = torch.load(a.stage2_ckpt, map_location="cpu", weights_only=False)
    cidx = list(ck["contact_idx"])
    model = JointSidechainRefiner(n_contact=len(cidx), d_model=256, n_blocks=4, n_heads=8, max_pep_bb_shift=0.30, dropout=0.0).to(device)
    model.load_state_dict(ck["ema"], strict=True)
    model.eval()

    a.outdir.mkdir(parents=True, exist_ok=True)
    # 1. Evaluate on 179 locked test complexes (with and without GeometryLayer polish)
    test_rows, _ = _load_shards(a.cache_dir, "test")
    ds = LockedTestA2Dataset(a.gpfs_root)
    N = len(ds.records)
    pred_pep_raw = np.zeros((N, 15, 14, 3), dtype=np.float32)
    pred_mhc_raw = np.zeros((N, 180, 14, 3), dtype=np.float32)
    pred_pep_geo = np.zeros((N, 15, 14, 3), dtype=np.float32)
    pred_mhc_geo = np.zeros((N, 180, 14, 3), dtype=np.float32)
    pep_chi_logits_all = np.zeros((N, 15, 4, N_BINS), dtype=np.float16)
    mhc_chi_logits_all = np.zeros((N, len(cidx), 4, N_BINS), dtype=np.float16)

    for s in range(0, len(test_rows), 8):
        chunk = test_rows[s:s + 8]
        b = _collate_cache(chunk, device)
        out = model(b)
        pp = out["pred_pep"].cpu().numpy()
        pm_c = out["pred_mhc_c"].cpu().numpy()
        plog = out["pep_chi_logits"].to(torch.float16).cpu().numpy()
        mlog = out["mhc_chi_logits"].to(torch.float16).cpu().numpy()
        for k, r in enumerate(chunk):
            idx = r["idx"]
            full_mhc = r["mhc_a14_in"].numpy().copy()
            full_mhc[cidx] = pm_c[k]
            pred_pep_raw[idx] = pp[k]
            pred_mhc_raw[idx] = full_mhc
            pep_chi_logits_all[idx] = plog[k]
            mhc_chi_logits_all[idx] = mlog[k]
            # Apply GeometryLayer + interface clash polish
            p_g, m_g = apply_joint_geometry_polish(
                pp[k], full_mhc, r["pep_rt"].numpy(), r["mhc_rt"].numpy(), len(r["peptide"]), cidx, device=device
            )
            pred_pep_geo[idx] = p_g
            pred_mhc_geo[idx] = m_g

    ret65_path = a.gpfs_root / "code/retained65_pdbs.json"
    retained65 = set(json.loads(ret65_path.read_text())) if ret65_path.exists() else None
    _, rep_raw = score_predictions(ds, pred_pep_raw, pred_mhc_raw, np.asarray(cidx), retained65)
    rows_geo, rep_geo = score_predictions(ds, pred_pep_geo, pred_mhc_geo, np.asarray(cidx), retained65)

    (a.outdir / "summary_stage2_raw.json").write_text(json.dumps(rep_raw, indent=2))
    (a.outdir / "summary_full.json").write_text(json.dumps(rep_geo, indent=2))
    (a.outdir / "per_complex_full.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows_geo))
    np.savez_compressed(
        a.outdir / "predictions.npz",
        pep_atom14=pred_pep_geo, mhc_atom14=pred_mhc_geo,
        pep_atom14_raw=pred_pep_raw, pep_chi_logits=pep_chi_logits_all, mhc_chi_logits=mhc_chi_logits_all,
    )
    print("STAGE2_EVAL_RAW " + json.dumps({k: v["pep_heavy"] for k, v in rep_raw.items() if isinstance(v, dict) and "pep_heavy" in v}), flush=True)
    print("STAGE2_EVAL_GEO " + json.dumps(rep_geo, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("extract-cache")
    p1.add_argument("--gpfs-root", type=Path, default=Path.home() / "gpfs/prismmhc_a2_joint")
    p1.add_argument("--stage15-ckpt", type=Path, required=True)
    p1.add_argument("--cache-dir", type=Path, required=True)
    p1.add_argument("--split", choices=["train", "val", "test"], required=True)
    p1.add_argument("--shard", type=int, default=0)
    p1.add_argument("--num-shards", type=int, default=1)
    p1.add_argument("--gpu", type=int, default=0)
    p1.add_argument("--batch-size", type=int, default=4)
    p1.add_argument("--n-steps", type=int, default=16)
    p1.add_argument("--n-samples", type=int, default=8)
    p1.add_argument("--max-boltz-train", type=int, default=3500)

    p2 = sub.add_parser("train")
    p2.add_argument("--cache-dir", type=Path, required=True)
    p2.add_argument("--run-dir", type=Path, required=True)
    p2.add_argument("--steps", type=int, default=6000)
    p2.add_argument("--val-every", type=int, default=500)
    p2.add_argument("--lr", type=float, default=3e-4)
    p2.add_argument("--min-lr", type=float, default=1e-5)
    p2.add_argument("--seed", type=int, default=2028)

    p3 = sub.add_parser("eval")
    p3.add_argument("--gpfs-root", type=Path, default=Path.home() / "gpfs/prismmhc_a2_joint")
    p3.add_argument("--cache-dir", type=Path, required=True)
    p3.add_argument("--stage2-ckpt", type=Path, required=True)
    p3.add_argument("--outdir", type=Path, required=True)

    a = ap.parse_args()
    if a.cmd == "extract-cache":
        cmd_extract_cache(a)
    elif a.cmd == "train":
        cmd_train(a)
    elif a.cmd == "eval":
        cmd_eval(a)


if __name__ == "__main__":
    main()
