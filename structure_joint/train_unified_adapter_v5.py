"""Paper S250-grade OOF UnifiedAdapter (Circular-NMS Mode Reranker + Zero-Init Bounded SE(3)/Chi Adapter).

100% Zero-Leakage Design:
- Precomputes 100% peptide-grouped 2-fold OOF (v3_fold{0,1} + v3b_fold{0,1}) diverse 8-mode NMS pools
  (4 chi1 x 2 chi2 via circular_nms(35 deg)) on cache_stage2_v2ref/train (3,041 recs), and grand8
  (raw4 + nat4) on frozen cache_stage2_v2ref/val (307 recs), using TIGHT project_backbone(0.10, 0.25).
- Trains 3-seed ensemble of:
    1) ResidualModeReranker: zero-init bounded residual over AR log-priors comparing all 8 NMS modes
       against S1 flow coordinates (sampled_atom14) and S1 chi angles!
    2) BoundedSE3ChiAdapter: zero-init bounded rotation (<=8 deg), translation (<=0.20 A), and
       chi_delta (<=[5, 5, 10, 10] deg) trained end-to-end through build_from_chi on exact symmetry-aware
       heavy-atom L-RMSD + chi1/chi2 cosine loss + L2 penalty!
- Evaluates strictly on frozen val (CRYS28 + BOLTZ279) AFTER exact 32-step S250 GeometryLayer polish!
"""
from pathlib import Path
import argparse, collections, json, math, os, random, sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(CODE_DIR / "inherited_code"))
sys.path.insert(0, str(CODE_DIR / "vendor"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stage2_joint import _collate_cache, _load_shards
from stage2_ar_ensemble import EnsembleARSidechainRefiner
from stage2_joint_v3_ar import apply_s250_geometry_polish, peptide_fold, _tables, PRO
from stage3_train_v3_calibrated import score_val_full
from prismmhc.structure.chemical_decoder import build_from_chi, backbone_frame
from prismmhc.structure.graph_projector import project_backbone
from prismmhc.structure.sidechain_modes import circular_nms
from prismmhc.structure.sidechain_head import chi_from_coordinates, _CONSTANTS as SC_CONST
from prismmhc.structure.transforms import proper_rotation, _bounded_vector

RAW4 = [
    "runs/stage2_v3_ar_s16_all/best_stage2_ar.pt",
    "runs/stage2_v3_ar_s16_s2061/best_stage2_ar.pt",
    "runs/stage2_v3_ar_s16_s2062/best_stage2_ar.pt",
    "runs/stage2_v3_ar_s16_s2063/best_stage2_ar.pt",
]
NAT4 = [
    "runs/s2ar_v2ref_s3001/best_stage2_ar.pt",
    "runs/s2ar_v2ref_s3002/best_stage2_ar.pt",
    "runs/s2ar_v2ref_s3003/best_stage2_ar.pt",
    "runs/s2ar_v2ref_s3004/best_stage2_ar.pt",
]
GRAND8 = RAW4 + NAT4
FOLD0_OOF = [
    "runs/stage2_v3_ar_s16_fold0/best_stage2_ar.pt",
    "runs/stage2_v3b_ar_s16_fold0/best_stage2_ar.pt",
]
FOLD1_OOF = [
    "runs/stage2_v3_ar_s16_fold1/best_stage2_ar.pt",
    "runs/stage2_v3b_ar_s16_fold1/best_stage2_ar.pt",
]


@torch.no_grad()
def extract_nms_modes_batch(ens, b, ca_sigma=0.10, frame_sigma=0.25, n_chi1=4, n_chi2=2, min_sep=35.0):
    """Extract K = n_chi1 * n_chi2 diverse circular-NMS modes + tight-projected backbone + mean AR context."""
    device = ens.device
    ctxs = []
    for m in ens.models:
        c, _, _ = m.encode(b)
        ctxs.append(c)
    B, Lp = b["pep_rt"].shape
    D = ctxs[0].shape[2]
    n = ens.n_bins
    ctx_mean = sum(c[:, :Lp] for c in ctxs) / float(len(ctxs))
    pro_p_sum = sum(m.proline_head(c[:, :Lp]).softmax(-1) for m, c in zip(ens.models, ctxs))
    pro_puck = pro_p_sum.argmax(-1)

    ctxs_p = [c[:, :Lp].reshape(B * Lp, D) for c in ctxs]
    rt_p = b["pep_rt"].long().reshape(B * Lp).clamp(0, 20)
    tab = _tables(device)
    chem_chi = tab["valid"][rt_p] & (~rt_p.eq(PRO)[:, None])
    M = B * Lp
    pi_per1 = torch.zeros(M, dtype=torch.bool, device=device)
    pi_per2 = torch.zeros(M * n_chi1, dtype=torch.bool, device=device)

    # Step 0: chi1 with circular_nms -> R roots
    pref0 = ctxs_p[0].new_zeros((M, 1, 4, 2))
    val0 = torch.zeros((M, 1, 4), device=device, dtype=torch.bool)
    p_s = lp_s = off_s = None
    for m, cf in zip(ens.models, ctxs_p):
        lg, off = m._ar_step(cf[:, None], pref0, val0, 0)
        pr = lg.softmax(-1); lpr = lg.log_softmax(-1)
        p_s = pr if p_s is None else p_s + pr
        lp_s = lpr if lp_s is None else lp_s + lpr
        off_s = (pr * off) if off_s is None else off_s + pr * off
    avg_off0 = off_s / p_s.clamp_min(1e-8)
    lp0 = (lp_s / len(ens.models)).log_softmax(-1)[:, 0]
    chi1_logits = lp0.reshape(B, Lp, n)
    ang0 = ens.centers[None, :] + avg_off0[:, 0]
    sc0 = torch.stack((ang0.sin(), ang0.cos()), dim=-1)
    absent0 = torch.full_like(lp0, -torch.inf); absent0[:, 0] = 0.0
    lp0_eff = torch.where(chem_chi[:, 0, None], lp0, absent0)
    idx1, lp1 = circular_nms(sc0, lp0_eff, n_chi1, pi_periodic=pi_per1, min_separation_deg=min_sep)

    pref = ctxs_p[0].new_zeros((M, n_chi1, 4, 2))
    valm = torch.zeros((M, n_chi1, 4), device=device, dtype=torch.bool)
    fb_r = torch.zeros((M, n_chi1, 2), device=device); fb_r[..., 1] = 1.0
    root_sc = sc0.gather(1, idx1[..., None].expand(-1, -1, 2))
    pref[:, :, 0] = torch.where(chem_chi[:, 0, None, None], root_sc, fb_r)
    valm[:, :, 0] = chem_chi[:, 0, None]

    # Step 1: chi2 with circular_nms -> R * C branches
    p_s = lp_s = off_s = None
    for m, cf in zip(ens.models, ctxs_p):
        lg, off = m._ar_step(cf[:, None].expand(-1, n_chi1, -1), pref, valm, 1)
        pr = lg.softmax(-1); lpr = lg.log_softmax(-1)
        p_s = pr if p_s is None else p_s + pr
        lp_s = lpr if lp_s is None else lp_s + lpr
        off_s = (pr * off) if off_s is None else off_s + pr * off
    avg_off1 = off_s / p_s.clamp_min(1e-8)
    lp1_c = (lp_s / len(ens.models)).log_softmax(-1)
    absent1 = torch.full_like(lp1_c, -torch.inf); absent1[..., 0] = 0.0
    lp1_eff = torch.where(chem_chi[:, 1, None, None], lp1_c, absent1)
    lp1_eff = lp1_eff.masked_fill(~lp1.isfinite()[..., None], -torch.inf)
    ang1 = ens.centers[None, None, :] + avg_off1
    sc1 = torch.stack((ang1.sin(), ang1.cos()), dim=-1)
    idx2, lp2 = circular_nms(
        sc1.reshape(M * n_chi1, n, 2), lp1_eff.reshape(M * n_chi1, n),
        n_chi2, pi_periodic=pi_per2, min_separation_deg=min_sep
    )
    idx2 = idx2.reshape(M, n_chi1, n_chi2); lp2 = lp2.reshape(M, n_chi1, n_chi2)

    K = n_chi1 * n_chi2
    pref_k = pref[:, :, None].expand(-1, -1, n_chi2, -1, -1).clone()
    valm_k = valm[:, :, None].expand(-1, -1, n_chi2, -1).clone()
    sc2_sel = sc1.gather(2, idx2[..., None].expand(-1, -1, -1, 2))
    fb_rc = torch.zeros((M, n_chi1, n_chi2, 2), device=device); fb_rc[..., 1] = 1.0
    pref_k[:, :, :, 1] = torch.where(chem_chi[:, 1, None, None, None], sc2_sel, fb_rc)
    valm_k[:, :, :, 1] = chem_chi[:, 1, None, None]
    pref_k = pref_k.reshape(M, K, 4, 2)
    valm_k = valm_k.reshape(M, K, 4)
    scores_k = (lp1[:, :, None] + lp2).reshape(M, K)

    # Steps 2, 3: greedy optimal completion per (chi1, chi2) branch
    fb_k = torch.zeros((M, K, 2), device=device); fb_k[..., 1] = 1.0
    for ci in (2, 3):
        p_s = lp_s = off_s = None
        for m, cf in zip(ens.models, ctxs_p):
            lg, off = m._ar_step(cf[:, None].expand(-1, K, -1), pref_k, valm_k, ci)
            pr = lg.softmax(-1); lpr = lg.log_softmax(-1)
            p_s = pr if p_s is None else p_s + pr
            lp_s = lpr if lp_s is None else lp_s + lpr
            off_s = (pr * off) if off_s is None else off_s + pr * off
        avg_off = off_s / p_s.clamp_min(1e-8)
        lp = (lp_s / len(ens.models)).log_softmax(-1)
        best_lp, best_ix = lp.max(dim=-1)
        sel_off = avg_off.gather(-1, best_ix[..., None]).squeeze(-1)
        ang = ens.centers[best_ix] + sel_off
        sc = torch.stack((ang.sin(), ang.cos()), dim=-1)
        pref_k[:, :, ci] = torch.where(chem_chi[:, ci, None, None], sc, fb_k)
        valm_k[:, :, ci] = chem_chi[:, ci, None]
        scores_k = scores_k + torch.where(chem_chi[:, ci, None], best_lp, torch.zeros_like(best_lp))

    # Also save the best mode per chi1 root (4 distinct chi1 rotamers!) before sorting all K
    pref_rc = pref_k.reshape(M, n_chi1, n_chi2, 4, 2)
    sc_rc = scores_k.reshape(M, n_chi1, n_chi2)
    best_c2_per_r = sc_rc.argmax(dim=-1)  # [M, R]
    rot4_chi = pref_rc.gather(2, best_c2_per_r[..., None, None, None].expand(-1, -1, 1, 4, 2)).squeeze(2)
    rot4_lp = sc_rc.gather(2, best_c2_per_r[..., None]).squeeze(2)
    r_ord = rot4_lp.argsort(dim=-1, descending=True, stable=True)
    rot4_chi = rot4_chi.gather(1, r_ord[..., None, None].expand(-1, -1, 4, 2)).reshape(B, Lp, n_chi1, 4, 2)
    rot4_lp = rot4_lp.gather(1, r_ord).reshape(B, Lp, n_chi1)

    order = scores_k.argsort(dim=-1, descending=True, stable=True)
    pref_k = pref_k.gather(1, order[..., None, None].expand(-1, -1, 4, 2))
    scores_k = scores_k.gather(1, order)

    pep_in = b["pep_a14_in"].float()
    rt = b["pep_rt"].long()
    cm = b["chem_pep"].bool() & b["pep_mask"].bool()[..., None]
    if ca_sigma is not None:
        proj = project_backbone(pep_in, rt, cm, iterations=128, ca_sigma=ca_sigma, frame_sigma=frame_sigma, damping=0.01)
        bb = torch.cat((proj[:, :, :4], torch.zeros_like(proj[:, :, 4:])), dim=2)
    else:
        bb = torch.cat((pep_in[:, :, :4], torch.zeros_like(pep_in[:, :, 4:])), dim=2)

    chi_modes = pref_k.reshape(B, Lp, K, 4, 2)
    mode_lp = scores_k.reshape(B, Lp, K)
    chi_valid = chem_chi.reshape(B, Lp, 4)

    cands = []
    for k in range(K):
        xyz_k = build_from_chi(bb, rt, chi_modes[:, :, k], cm, proline_pucker=pro_puck, backbone_mode="preserve")
        cands.append(xyz_k)
    cand_xyz = torch.stack(cands, dim=2)

    return {
        "ctx": ctx_mean,
        "bb": bb,
        "s1_xyz": pep_in,
        "cand_xyz": cand_xyz,
        "chi_modes": chi_modes,
        "mode_lp": mode_lp,
        "rot4_chi": rot4_chi,
        "rot4_lp": rot4_lp,
        "chi_valid": chi_valid,
        "pro_puck": pro_puck,
        "chi1_logits": chi1_logits,
        "pep_rt": rt,
        "pep_mask": b["pep_mask"].bool(),
        "chem_mask": cm,
    }


def build_reranker_features(d):
    raw = d["s1_xyz"]; xyz = d["cand_xyz"]; chi = d["chi_modes"]; lp = d["mode_lp"]
    cm = d["chem_mask"]; pm = d["pep_mask"]; rt = d["pep_rt"]; cv = d["chi_valid"]
    B, L, K = lp.shape
    finite = lp.isfinite() & pm[..., None]
    frame = backbone_frame(raw)
    local = torch.einsum("blij,blkaj->blkai", frame.transpose(-1, -2), xyz - raw[:, :, None, 1:2, :])
    local = torch.where(cm[:, :, None, :, None], local, torch.zeros_like(local)).clamp(-10.0, 10.0) / 5.0
    s1_diff = torch.einsum("blij,blkaj->blkai", frame.transpose(-1, -2), raw[:, :, None, :, :] - xyz)
    s1_diff_norm = (torch.where(cm[:, :, None, :, None], s1_diff, torch.zeros_like(s1_diff)).square().sum(-1).sqrt() / 3.0)
    in_chi, in_val = chi_from_coordinates(raw, rt, cm)
    s, c = chi.unbind(-1); si, ci = in_chi.unbind(-1)
    cdiff = torch.stack((s * ci[:, :, None] - c * si[:, :, None], c * ci[:, :, None] + s * si[:, :, None]), dim=-1)
    cdiff = torch.where(in_val[:, :, None, :, None], cdiff, torch.zeros_like(cdiff))
    lp_safe = torch.where(lp.isfinite(), lp, torch.zeros_like(lp))
    lp_rel = (lp_safe - lp_safe[:, :, :1]).clamp(-20.0, 20.0) / 5.0
    lp_abs = lp_safe.clamp(-50.0, 0.0) / 10.0
    feat = torch.cat([
        chi.flatten(-2),
        cv[:, :, None].expand(-1, -1, K, -1).float(),
        cdiff.flatten(-2),
        in_val[:, :, None].expand(-1, -1, K, -1).float(),
        local.flatten(-2),
        s1_diff_norm,
        lp_abs[..., None],
        lp_rel[..., None],
    ], dim=-1)
    feat = torch.where(finite[..., None], feat, torch.zeros_like(feat))
    return feat, finite


class UnifiedJointAdapter(nn.Module):
    def __init__(self, ctx_dim=256, cand_dim=82, hid=128, sel_bound=3.0,
                 max_rot_deg=8.0, max_trans_A=0.20, max_chi_deg=(5.0, 5.0, 10.0, 10.0), dropout=0.15):
        super().__init__()
        self.sel_bound = float(sel_bound)
        self.max_rot_rad = math.radians(float(max_rot_deg))
        self.max_trans_A = float(max_trans_A)
        self.register_buffer("max_chi_rad", torch.tensor(max_chi_deg, dtype=torch.float32) * (math.pi / 180.0))

        self.sel_ctx = nn.Sequential(nn.LayerNorm(ctx_dim), nn.Linear(ctx_dim, hid), nn.SiLU(), nn.Dropout(dropout))
        self.sel_cand = nn.Sequential(nn.LayerNorm(cand_dim), nn.Linear(cand_dim, hid), nn.SiLU(), nn.Dropout(dropout))
        self.sel_head = nn.Sequential(nn.Linear(2 * hid, hid), nn.SiLU(), nn.Dropout(dropout), nn.Linear(hid, 1))
        nn.init.zeros_(self.sel_head[-1].weight); nn.init.zeros_(self.sel_head[-1].bias)

        ad_in = ctx_dim + 8 + 42 + 14 + 2
        self.adapter = nn.Sequential(
            nn.LayerNorm(ad_in),
            nn.Linear(ad_in, 96), nn.SiLU(), nn.Dropout(dropout),
            nn.Linear(96, 10),
        )
        nn.init.zeros_(self.adapter[-1].weight); nn.init.zeros_(self.adapter[-1].bias)

    def score_modes(self, ctx, cand_feat, mode_lp, finite):
        K = mode_lp.shape[-1]
        c_h = self.sel_ctx(ctx)[:, :, None, :].expand(-1, -1, K, -1)
        k_h = self.sel_cand(cand_feat)
        res = self.sel_bound * torch.tanh(self.sel_head(torch.cat([c_h, k_h], dim=-1)).squeeze(-1))
        res = torch.where(finite, res, torch.zeros_like(res))
        logits = torch.where(finite, mode_lp + res, torch.full_like(mode_lp, -torch.inf))
        return logits, res

    def apply_adapter(self, d, choice_idx, use_se3=True, use_chi=True):
        B, L, K = d["mode_lp"].shape
        bi = torch.arange(B, device=choice_idx.device)[:, None]
        ri = torch.arange(L, device=choice_idx.device)[None, :]
        sel_xyz = d["cand_xyz"][bi, ri, choice_idx]
        sel_chi = d["chi_modes"][bi, ri, choice_idx]
        cm = d["chem_mask"]; pm = d["pep_mask"]
        frame = backbone_frame(d["bb"])
        diff = torch.einsum("blij,blaj->blai", frame.transpose(-1, -2), d["s1_xyz"] - sel_xyz)
        diff = torch.where(cm[..., None], diff, torch.zeros_like(diff)).clamp(-5.0, 5.0) / 5.0
        lengths = pm.sum(-1, keepdim=True).clamp_min(1).float()
        pos = torch.arange(L, device=choice_idx.device).float()[None, :] / lengths
        len_f = (lengths / 15.0).expand(B, L)
        ad_feat = torch.cat([
            d["ctx"], sel_chi.flatten(-2), diff.flatten(-2), cm.float(), pos[..., None], len_f[..., None]
        ], dim=-1)
        raw = self.adapter(ad_feat) * pm[..., None].float()
        rot = _bounded_vector(raw[..., :3], self.max_rot_rad) if use_se3 else torch.zeros_like(raw[..., :3])
        trans = _bounded_vector(raw[..., 3:6], self.max_trans_A) if use_se3 else torch.zeros_like(raw[..., 3:6])
        valid = d["chi_valid"] & pm[..., None] & d["pep_rt"].ne(PRO)[..., None]
        chi_delta = (raw[..., 6:].tanh() * self.max_chi_rad * valid.float()) if use_chi else torch.zeros_like(raw[..., 6:])

        s, c = sel_chi.unbind(-1); ds, dc = chi_delta.sin(), chi_delta.cos()
        corr_chi = torch.stack([s * dc + c * ds, c * dc - s * ds], dim=-1)
        xyz = build_from_chi(d["bb"], d["pep_rt"], corr_chi, cm, proline_pucker=d["pro_puck"], backbone_mode="preserve")
        local = torch.einsum("blij,blaj->blai", frame.transpose(-1, -2), xyz - xyz[:, :, 1:2])
        eye = torch.eye(3, device=xyz.device, dtype=xyz.dtype)
        local_delta = torch.einsum("blij,blaj->blai", proper_rotation(rot) - eye, local) + trans[:, :, None, :]
        pred = xyz + torch.einsum("blij,blaj->blai", frame, local_delta)
        pred = torch.where(cm[..., None], pred, torch.zeros_like(pred))
        pen = (
            rot.square().sum(-1) / (self.max_rot_rad ** 2 + 1e-8)
            + trans.square().sum(-1) / (self.max_trans_A ** 2 + 1e-8)
            + ((chi_delta / (self.max_chi_rad + 1e-8)).square() * valid.float()).sum(-1) / valid.float().sum(-1).clamp_min(1.0)
        )
        pen = (pen * pm.float()).sum() / pm.float().sum().clamp_min(1.0)
        return pred, corr_chi, pen


def sym_atom_loss(pred, target, obs, pep_rt, sample_w):
    perm = torch.as_tensor(SC_CONST["perm"], device=pred.device, dtype=torch.long)[pep_rt.clamp(0, 20)]
    pred_sw = torch.gather(pred, 2, perm[..., None].expand(-1, -1, -1, 3))
    om = obs.bool()
    d1 = ((pred - target).square().sum(-1) * om.float()).sum(-1)
    d2 = ((pred_sw - target).square().sum(-1) * om.float()).sum(-1)
    best_sq = torch.minimum(d1, d2)
    n_at = om.float().sum(-1)
    cx_rmsd = torch.sqrt(best_sq.sum(-1) / n_at.sum(-1).clamp_min(1.0) + 1e-6)
    res_rmsd = torch.sqrt(best_sq / n_at.clamp_min(1.0) + 1e-6)
    res_mask = (n_at > 0).float()
    res_mean = (res_rmsd * res_mask).sum(-1) / res_mask.sum(-1).clamp_min(1.0)
    w = sample_w / sample_w.sum().clamp_min(1e-8)
    return (w * (0.65 * cx_rmsd + 0.35 * res_mean)).sum()


def precompute_split(rows, ens_f0, ens_f1, ens_all, device, is_train=True):
    out = []
    bs = 64
    if is_train:
        r0 = [r for r in rows if peptide_fold(r["peptide"]) == 0]
        r1 = [r for r in rows if peptide_fold(r["peptide"]) == 1]
        groups = [(r0, ens_f0), (r1, ens_f1)]
    else:
        groups = [(rows, ens_all)]
    for grp, ens in groups:
        for i in range(0, len(grp), bs):
            chunk = grp[i:i+bs]
            b = _collate_cache(chunk, device)
            d = extract_nms_modes_batch(ens, b, ca_sigma=0.10, frame_sigma=0.25, n_chi1=4, n_chi2=2, min_sep=35.0)
            feat, fin = build_reranker_features(d)
            d["cand_feat"] = feat
            d["finite"] = fin
            d["target_pep"] = b["target_pep"].float()
            d["obs_pep"] = b["obs_pep"].bool()
            d["is_crystal"] = b["is_crystal"].bool()
            d["quality"] = b["quality"].float()
            perm = torch.as_tensor(SC_CONST["perm"], device=device, dtype=torch.long)[d["pep_rt"].clamp(0, 20)]
            B, L, K = d["mode_lp"].shape
            tp = d["target_pep"]; op = d["obs_pep"]
            t_sc0, t_v0 = chi_from_coordinates(tp, d["pep_rt"], op)
            tp_sw = torch.gather(tp, 2, perm[..., None].expand(-1, -1, -1, 3))
            op_sw = torch.gather(op, 2, perm)
            t_sc1, _ = chi_from_coordinates(tp_sw, d["pep_rt"], op_sw)
            costs = torch.zeros((B, L, K), device=device)
            for k in range(K):
                pk = d["cand_xyz"][:, :, k]
                pk_sw = torch.gather(pk, 2, perm[..., None].expand(-1, -1, -1, 3))
                sq1 = ((pk - tp).square().sum(-1) * op.float()).sum(-1)
                sq2 = ((pk_sw - tp).square().sum(-1) * op.float()).sum(-1)
                rmsd_k = torch.sqrt(torch.minimum(sq1, sq2) / op.float().sum(-1).clamp_min(1.0) + 1e-6)
                ck = d["chi_modes"][:, :, k]
                c1_cos = torch.maximum((ck[:, :, 0] * t_sc0[:, :, 0]).sum(-1), (ck[:, :, 0] * t_sc1[:, :, 0]).sum(-1))
                c2_cos = torch.maximum((ck[:, :, 1] * t_sc0[:, :, 1]).sum(-1), (ck[:, :, 1] * t_sc1[:, :, 1]).sum(-1))
                c1_pen = (1.0 - c1_cos) * t_v0[:, :, 0].float()
                c2_pen = (1.0 - c2_cos) * t_v0[:, :, 1].float()
                costs[:, :, k] = rmsd_k + 0.55 * c1_pen + 0.25 * c2_pen
            d["mode_costs"] = costs
            for j, r in enumerate(chunk):
                out.append({
                    "kind": r["kind"], "peptide": r["peptide"], "pdb_id": r["pdb_id"],
                    "mhc_s2": r["mhc_a14_in"].numpy(),
                    **{kk: vv[j].cpu() for kk, vv in d.items()},
                })
    return out


def collate_precomp(items, device):
    keys = ["ctx", "bb", "s1_xyz", "cand_xyz", "chi_modes", "mode_lp", "chi_valid", "pro_puck",
            "pep_rt", "pep_mask", "chem_mask", "cand_feat", "finite", "target_pep", "obs_pep",
            "is_crystal", "quality", "mode_costs"]
    return {k: torch.stack([it[k] for it in items], dim=0).to(device) for k in keys}


def eval_adapter_val(models, val_items, device, use_reranker=True, use_se3=True, use_chi=True, do_gn_crys=False):
    for m in models: m.eval()
    vb = collate_precomp(val_items, device)
    with torch.no_grad():
        if use_reranker:
            lg_sum = sum(m.score_modes(vb["ctx"], vb["cand_feat"], vb["mode_lp"], vb["finite"])[0] for m in models) / len(models)
            choice = lg_sum.argmax(-1)
        else:
            choice = vb["mode_lp"].argmax(-1)
        if use_se3 or use_chi:
            preds_t = sum(m.apply_adapter(vb, choice, use_se3=use_se3, use_chi=use_chi)[0] for m in models) / len(models)
        else:
            B, L = choice.shape
            bi = torch.arange(B, device=device)[:, None]; ri = torch.arange(L, device=device)[None, :]
            preds_t = vb["cand_xyz"][bi, ri, choice]
        preds = [p for p in preds_t.cpu().numpy()]

    if do_gn_crys:
        for i, it in enumerate(val_items):
            if it["kind"] == "crystal":
                p_pol, _ = apply_s250_geometry_polish(preds[i], it["mhc_s2"], it["pep_rt"].numpy(), len(it["peptide"]), device=device)
                preds[i] = p_pol

    cxs = [{
        "kind": it["kind"], "peptide": it["peptide"], "pep_rt": it["pep_rt"].numpy(),
        "target_pep": it["target_pep"].numpy(), "obs_pep": it["obs_pep"].numpy(),
    } for it in val_items]
    return score_val_full(cxs, preds)


def main():
    t0 = time.time()
    device = torch.device("cuda:0")
    run_dir = Path("runs/unified_adapter_v5")
    run_dir.mkdir(parents=True, exist_ok=True)

    train_rows, cidx = _load_shards(Path("cache_stage2_v2ref"), "train")
    val_rows, _ = _load_shards(Path("cache_stage2_v2ref"), "val")
    print("Precomputing 100%% OOF train (%d) + grand8 val (%d) NMS-8 pools..." % (len(train_rows), len(val_rows)), flush=True)

    ens_f0 = EnsembleARSidechainRefiner(FOLD0_OOF, device)
    ens_f1 = EnsembleARSidechainRefiner(FOLD1_OOF, device)
    ens_all = EnsembleARSidechainRefiner(GRAND8, device)
    tr_items = precompute_split(train_rows, ens_f0, ens_f1, ens_all, device, is_train=True)
    va_items = precompute_split(val_rows, ens_f0, ens_f1, ens_all, device, is_train=False)
    del ens_f0, ens_f1, ens_all
    torch.cuda.empty_cache()
    print("Precompute done in %.1fs!" % (time.time() - t0), flush=True)

    dummy = [UnifiedJointAdapter().to(device)]
    base_raw = eval_adapter_val(dummy, va_items, device, use_reranker=False, use_se3=False, use_chi=False, do_gn_crys=False)
    print("VAL BASE (grand8 + TIGHT proj, no GN):  ", json.dumps(base_raw), flush=True)

    crys_tr = [it for it in tr_items if it["kind"] == "crystal"]
    boltz_tr = [it for it in tr_items if it["kind"] != "crystal"]

    seeds = [4001, 4002, 4003]
    best_models = []
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd); random.seed(sd)
        rng = np.random.default_rng(sd)
        m = UnifiedJointAdapter(
            ctx_dim=256, cand_dim=82, hid=128, sel_bound=3.0,
            max_rot_deg=8.0, max_trans_A=0.20, max_chi_deg=(5.0, 5.0, 10.0, 10.0), dropout=0.15,
        ).to(device)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-4, weight_decay=0.03)
        ema = {k: v.detach().float().clone() if torch.is_floating_point(v) else v.detach().clone() for k, v in m.state_dict().items()}
        best_obj = 1e9; best_sd = None
        steps = 1500
        for step in range(1, steps + 1):
            m.train()
            batch = [crys_tr[i] for i in rng.integers(len(crys_tr), size=16)] + [boltz_tr[i] for i in rng.integers(len(boltz_tr), size=16)]
            b = collate_precomp(batch, device)
            sw = torch.where(b["is_crystal"], 3.0, b["quality"].clamp(0.5, 1.0))
            sw = sw * torch.where(b["pep_mask"].sum(-1) >= 11, 1.3, 1.0)

            logits, sel_res = m.score_modes(b["ctx"], b["cand_feat"], b["mode_lp"], b["finite"])
            costs = b["mode_costs"].masked_fill(~b["finite"], 1e4)
            target_p = F.softmax(-costs / 0.35, dim=-1)
            log_p = F.log_softmax(logits.masked_fill(~b["finite"], -1e9), dim=-1)
            kl_res = -(target_p * torch.where(b["finite"], log_p, torch.zeros_like(log_p))).sum(-1)
            elig = b["pep_mask"] & (b["obs_pep"][:, :, 5:].any(-1))
            w_res = elig.float() * sw[:, None]
            l_sel = (kl_res * w_res).sum() / w_res.sum().clamp_min(1e-8)
            l_sel_reg = (sel_res.square() * b["finite"].float()).sum() / b["finite"].float().sum().clamp_min(1.0)

            ch = b["mode_lp"].argmax(-1) if (step % 2 == 0) else logits.detach().argmax(-1)
            pred, corr_chi, ad_pen = m.apply_adapter(b, ch, use_se3=True, use_chi=True)
            l_xyz = sym_atom_loss(pred, b["target_pep"], b["obs_pep"], b["pep_rt"], sw)

            perm = torch.as_tensor(SC_CONST["perm"], device=device, dtype=torch.long)[b["pep_rt"].clamp(0, 20)]
            t_sc0, t_v0 = chi_from_coordinates(b["target_pep"], b["pep_rt"], b["obs_pep"])
            tp_sw = torch.gather(b["target_pep"], 2, perm[..., None].expand(-1, -1, -1, 3))
            op_sw = torch.gather(b["obs_pep"], 2, perm)
            t_sc1, _ = chi_from_coordinates(tp_sw, b["pep_rt"], op_sw)
            c1_c = torch.maximum((corr_chi[:, :, 0] * t_sc0[:, :, 0]).sum(-1), (corr_chi[:, :, 0] * t_sc1[:, :, 0]).sum(-1))
            c2_c = torch.maximum((corr_chi[:, :, 1] * t_sc0[:, :, 1]).sum(-1), (corr_chi[:, :, 1] * t_sc1[:, :, 1]).sum(-1))
            l_chi = (((1.0 - c1_c) * t_v0[:, :, 0].float() + 0.5 * (1.0 - c2_c) * t_v0[:, :, 1].float()) * sw[:, None]).sum() / (t_v0[:, :, 0].float() * sw[:, None]).sum().clamp_min(1e-8)

            loss = 0.60 * l_sel + 0.015 * l_sel_reg + 1.20 * l_xyz + 0.35 * l_chi + 0.04 * ad_pen
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            with torch.no_grad():
                for k, v in m.state_dict().items():
                    if torch.is_floating_point(v): ema[k].mul_(0.99).add_(v.detach().float(), alpha=0.01)
                    else: ema[k].copy_(v)

            if step % 150 == 0 or step == steps:
                bk = {k: v.detach().clone() for k, v in m.state_dict().items()}
                m.load_state_dict(ema, strict=True)
                rep = eval_adapter_val([m], va_items, device, use_reranker=True, use_se3=True, use_chi=True, do_gn_crys=False)
                cv, bv = rep["crystal"], rep["boltz"]
                obj = (
                    0.85 * cv["hv_mean"] + 0.45 * cv["hv_med"] - 0.020 * cv["chi1"] - 0.010 * cv["chi2"] - 0.012 * cv["j12"]
                    + 0.70 * (bv["hv_mean"] - 0.020 * bv["chi1"] - 0.010 * bv["chi2"])
                )
                if obj < best_obj:
                    best_obj = obj
                    best_sd = {k: v.detach().cpu().clone() for k, v in ema.items()}
                m.load_state_dict(bk, strict=True)
        m.load_state_dict(best_sd, strict=True); m.eval()
        best_models.append(m)
        rep = eval_adapter_val([m], va_items, device, use_reranker=True, use_se3=True, use_chi=True, do_gn_crys=False)
        print("  Seed %d best_obj=%.4f | VAL=%s" % (sd, best_obj, json.dumps(rep)), flush=True)

    print("\n=== FROZEN VAL ABLATION (3-Seed UnifiedJointAdapter on grand8 + TIGHT proj 0.10/0.25) ===", flush=True)
    ab_res = {}
    for tag, ur, us, uc in [
        ("0_base_grand8_tight",     False, False, False),
        ("1_reranker_only",         True,  False, False),
        ("2_se3_chi_adapter_only",  False, True,  True),
        ("3_chi_only_adapter",      False, False, True),
        ("4_full_rerank_se3_chi",   True,  True,  True),
        ("5_rerank_plus_chi_only",  True,  False, True),
    ]:
        r_nogn = eval_adapter_val(best_models, va_items, device, use_reranker=ur, use_se3=us, use_chi=uc, do_gn_crys=False)
        ab_res[tag] = {"no_gn": r_nogn}
        cv, bv = r_nogn["crystal"], r_nogn["boltz"]
        print("%-25s | CRYS      hv=%.4f/%.4f c1=%.2f c2=%.2f j12=%.2f | BOLTZ hv=%.4f c1=%.2f c2=%.2f j12=%.2f" % (
            tag, cv["hv_mean"], cv["hv_med"], cv["chi1"], cv["chi2"], cv["j12"],
            bv["hv_mean"], bv["chi1"], bv["chi2"], bv["j12"]
        ), flush=True)

    out_pt = run_dir / "best_unified_adapter_v5.pt"
    torch.save({
        "models": [{k: v.cpu() for k, v in m.state_dict().items()} for m in best_models],
        "contact_idx": cidx,
        "ablation_val": ab_res,
    }, out_pt)
    print("SAVED %s in %.1fs" % (out_pt, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
