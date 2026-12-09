"""Stage 3 v3 (AR + 3-Model Masked PIPPack):
- Uses 100% OOF Stage 2 v3 AR (JointARSidechainRefiner fold0/fold1 on train, all on val/test)
  with S250 project_backbone(128) + 32-step GeometryLayer(ca_sigma=0.05, torsion_sigma_deg=1.0).
- Runs ALL 3 official SHA-256-verified PIPPack models (model_1/2/3, mask_distances=True):
  1) 3-Model De-Novo Ensemble (n_recycle=3)
  2) TRUE 3-Model Masked-Site Ensemble per peptide residue (masking ONLY target site sidechain >CB
     while keeping all 180 induced-fit MHC + other L-1 peptide residues visible!).
- Builds K=31 rich chemically-ideal candidate bank per peptide residue (preserving exact Stage 2 backbone):
  - Act 0: Stage 2 AR Beam 0 (top-1 coherent joint chi1..4)
  - Act 1..3: Stage 2 AR Beams 1..3 (alternative coherent joint chi1..4 modes!)
  - Act 4: 3-Model PIPPack De-Novo full chi1..4
  - Act 5: 3-Model PIPPack Masked-Site full chi1..4
  - Act 6: 3-Model PIPPack Masked-Site chi1 + Stage 2 chi2..4 hybrid
  - Act 7..30: 24 uniform 15-deg chi1 rotations preserving Stage 2 chi2..4
- Trains conservative Heavy-Atom-First + Chi1/Joint12 SWA policy on 100% OOF Stage 2 residues,
  calibrated strictly on frozen validation, with ZERO second GeometryLayer call at eval!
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

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(CODE_DIR / "inherited_code"))
sys.path.insert(0, str(CODE_DIR / "vendor"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stage2_joint import JointSidechainRefiner, _collate_cache, _load_shards
from stage2_joint_v3_ar import JointARSidechainRefiner, peptide_fold, apply_s250_geometry_polish, N_BINS as AR_BINS
from stage3_pippack_joint import (
    PIPPack,
    Featurizer,
    pip_rc,
    build_pippack_batch,
    _env_for_residue,
    _ang_diff,
    _HAS_CHI1,
    _CHI_PERIODIC,
    _ATOM14_RAD,
    SC_CONST,
    build_from_chi,
    resnames,
    chi_angles_atoms,
)
from dataset_a2 import LockedTestA2Dataset
from eval_a2_full import score_predictions, chi1_accuracy

PIPPACK_WDIR = Path(os.environ.get("PRISMMHC_PIPPACK_WEIGHTS", Path(os.environ.get("PRISMMHC_JOINT_ROOT", ".")) / "checkpoints/pippack_weights"))
N_ACTIONS = 33
_ROT24_RAD = np.linspace(-math.pi + math.pi / 24.0, math.pi - math.pi / 24.0, 24, dtype=np.float32)


def load_pippack_ensemble(device):
    models = []
    for m_id in (1, 2, 3):
        ck = torch.load(PIPPACK_WDIR / f"pippack_model_{m_id}_ckpt.pt", map_location="cpu", weights_only=False)
        m = PIPPack(
            node_features=128, edge_features=128, hidden_dim=128, num_mpnn_layers=3,
            k_neighbors=30, use_ipmp=True, n_points=8, position_scale=1.0,
            predict_bin_chi=True, n_chi_bins=72, predict_offset=True,
            recycle_X=True, recycle_SC_D_sc=True, recycle_SC_D_probs=False,
            mask_distances=True, alternate_edge_feats=False,
        )
        m.load_state_dict(ck["model_state_dict"], strict=True)
        models.append(m.to(device).eval().requires_grad_(False))
    return models


def _prob72_logp(probs_73, angle_rad):
    p = np.clip(probs_73[:72].astype(np.float64), 1e-8, 1.0)
    p /= p.sum()
    b = int(math.floor((float(angle_rad) + math.pi) / (2.0 * math.pi) * 72.0)) % 72
    return math.log(max(float(p[(b - 1) % 72] + p[b] + p[(b + 1) % 72]), 1e-8))


def _prob72_entropy(probs_73):
    p = np.clip(probs_73[:72].astype(np.float64), 1e-8, 1.0)
    p /= p.sum()
    return float(-(p * np.log(p)).sum() / math.log(72.0))


def _logitsN_logp(logits_n, angle_rad):
    n = len(logits_n)
    lg = logits_n.astype(np.float64)
    lg = lg - lg.max()
    p = np.exp(lg)
    p /= p.sum() + 1e-12
    b = int(math.floor((float(angle_rad) + math.pi) / (2.0 * math.pi) * float(n))) % n
    return math.log(max(float(p[(b - 1) % n] + p[b] + p[(b + 1) % n]), 1e-8))


def _candidate_physics_k(cand_xyz, chem_14, rt_i, env_pts, env_rads, env_other_chain):
    sc_mask = chem_14.copy()
    sc_mask[:4] = False
    K = cand_xyz.shape[0]
    if not sc_mask.any() or len(env_pts) == 0:
        return np.zeros((K, 7), dtype=np.float32)
    sc_rads = _ATOM14_RAD[int(rt_i), sc_mask]
    min_d = np.maximum(2.10, sc_rads[:, None] + env_rads[None, :] - 0.85)
    feats = np.zeros((K, 7), dtype=np.float32)
    for k in range(K):
        pts = cand_xyz[k, sc_mask]
        d = np.linalg.norm(pts[:, None, :] - env_pts[None, :, :], axis=-1)
        sev = float((d < 2.10).sum())
        mild = float((d < 2.40).sum())
        viol = np.maximum(0.0, min_d - d)
        c_en = float((viol ** 2).sum())
        fav35 = float(((d >= 2.40) & (d < 3.50)).sum())
        fav45 = float(((d >= 2.40) & (d < 4.50)).sum())
        xc35 = float(((d >= 2.40) & (d < 3.50) & env_other_chain[None, :]).sum())
        xc45 = float(((d >= 2.40) & (d < 4.50) & env_other_chain[None, :]).sum())
        feats[k] = [sev, mild, c_en, fav35, fav45, xc35, xc45]
    return feats


def _sym_err_k(cand_xyz, true_14, obs_14, rt_i):
    perm = SC_CONST["perm"][int(rt_i)]
    obs_f = obs_14.astype(np.float32)
    den = max(1.0, float(obs_f.sum()))
    K = cand_xyz.shape[0]
    errs = np.zeros(K, dtype=np.float32)
    for k in range(K):
        c1 = cand_xyz[k]; c2 = c1[perm]
        e1 = float(((c1 - true_14) ** 2).sum(-1).dot(obs_f))
        e2 = float(((c2 - true_14) ** 2).sum(-1).dot(obs_f))
        errs[k] = math.sqrt(min(e1, e2) / den + 1e-8)
    return errs


def _build_k31_candidates(bb_14, rt_i, chem_14, chi_cur, beams_4x4x2, chi_dn, chi_mk, device):
    """Build K=31 chemically ideal candidates preserving exact 32-step polished Stage 2 backbone."""
    chi_arr = np.zeros((N_ACTIONS, 4), dtype=np.float32)
    chi_arr[0] = chi_cur
    # Act 1..3: Stage 2 AR beams 1..3 (coherent joint chi1..4)
    for b_i in range(1, 4):
        if b_i < beams_4x4x2.shape[0]:
            chi_arr[b_i] = np.arctan2(beams_4x4x2[b_i, :, 0], beams_4x4x2[b_i, :, 1])
        else:
            chi_arr[b_i] = chi_cur
    chi_arr[4] = chi_dn
    chi_arr[5] = chi_mk
    chi_arr[6] = chi_cur.copy(); chi_arr[6, 0] = chi_mk[0]
    chi_arr[7] = chi_cur.copy(); chi_arr[7, 0] = chi_dn[0]
    chi_arr[8] = chi_mk.copy();  chi_arr[8, 0] = chi_cur[0]
    for j in range(24):
        chi_arr[9 + j] = chi_cur.copy()
        chi_arr[9 + j, 0] = _ROT24_RAD[j]

    sc_t = torch.from_numpy(np.stack([np.sin(chi_arr), np.cos(chi_arr)], axis=-1)).float().to(device)
    bb_t = torch.from_numpy(bb_14)[None, None].expand(N_ACTIONS, 1, 14, 3).to(device)
    rt_t = torch.full((N_ACTIONS, 1), int(rt_i), dtype=torch.long, device=device)
    cm_t = torch.from_numpy(chem_14)[None, None].expand(N_ACTIONS, 1, 14).to(device)
    built = build_from_chi(bb_t, rt_t, sc_t[:, None], cm_t, backbone_mode="preserve")[:, 0].cpu().numpy()
    built[0] = bb_14.copy()
    return built, chi_arr


def _compute_k31_features(
    cand_xyz, cand_chi, chem_14, rt_i,
    dn_probs_4x73, mk_probs_4x73, mk_model_agree, s2_chi1_logits36, beam_lp_4,
    ens_conc_4, ca_rmsf, phys_k7,
):
    """Build fixed-width [K=31, 64] inference-only feature matrix per peptide residue."""
    # Action type onehot (6: keep, ar_beam1..3, dn, mk, mk_hyb, rot24) + restype_oh(20) +
    # dn(lp1, lp12, ent1)(3) + mk(lp1, lp12, ent1, agree)(4) + delta_vs_keep(dn1, dn12, mk1, mk12)(4) +
    # s2(lp1, d_lp1, beam_d_lp)(3) + ens_conc(4) + ca_rmsf(1) + disp(dchi1, dchi2, sc_rmsd)(3) +
    # phys(7) + dphys(7) => 6+20+3+4+4+3+4+1+3+7+7 = 62 features!
    rt_oh = np.zeros(20, dtype=np.float32)
    if 0 <= int(rt_i) < 20:
        rt_oh[int(rt_i)] = 1.0
    ent_dn = _prob72_entropy(dn_probs_4x73[0])
    ent_mk = _prob72_entropy(mk_probs_4x73[0])
    has_c2 = len(chi_angles_atoms.get(resnames[int(rt_i)], [])) >= 2
    per1 = bool(_CHI_PERIODIC[int(rt_i), 0])
    per2 = bool(_CHI_PERIODIC[int(rt_i), 1])

    lp_dn1 = np.array([_prob72_logp(dn_probs_4x73[0], cand_chi[k, 0]) for k in range(N_ACTIONS)], dtype=np.float32)
    lp_mk1 = np.array([_prob72_logp(mk_probs_4x73[0], cand_chi[k, 0]) for k in range(N_ACTIONS)], dtype=np.float32)
    if has_c2:
        lp_dn12 = np.array([lp_dn1[k] + _prob72_logp(dn_probs_4x73[1], cand_chi[k, 1]) for k in range(N_ACTIONS)], dtype=np.float32)
        lp_mk12 = np.array([lp_mk1[k] + _prob72_logp(mk_probs_4x73[1], cand_chi[k, 1]) for k in range(N_ACTIONS)], dtype=np.float32)
    else:
        lp_dn12, lp_mk12 = lp_dn1.copy(), lp_mk1.copy()
    lp_s2 = np.array([_logitsN_logp(s2_chi1_logits36, cand_chi[k, 0]) for k in range(N_ACTIONS)], dtype=np.float32)

    sc_m = chem_14.copy(); sc_m[:4] = False
    denom_sc = max(1.0, float(sc_m.sum()))

    out = np.zeros((N_ACTIONS, 62), dtype=np.float32)
    for k in range(N_ACTIONS):
        at = np.zeros(6, dtype=np.float32)
        if k == 0: at[0] = 1.0
        elif k <= 3: at[1] = 1.0
        elif k == 4: at[2] = 1.0
        elif k == 5: at[3] = 1.0
        elif k in (6, 7, 8): at[4] = 1.0
        else: at[5] = 1.0
        beam_dlp = float(beam_lp_4[k] - beam_lp_4[0]) if (k < len(beam_lp_4) and np.isfinite(beam_lp_4[k])) else 0.0
        beam_dlp = max(-10.0, min(10.0, beam_dlp))
        dchi1 = _ang_diff(cand_chi[k, 0], cand_chi[0, 0], per1) / math.pi
        dchi2 = (_ang_diff(cand_chi[k, 1], cand_chi[0, 1], per2) / math.pi) if has_c2 else 0.0
        sc_rmsd = math.sqrt(float(((cand_xyz[k, sc_m] - cand_xyz[0, sc_m]) ** 2).sum()) / denom_sc + 1e-8)
        dphys = phys_k7[k] - phys_k7[0]
        out[k] = np.concatenate([
            at, rt_oh,
            np.array([
                lp_dn1[k], lp_dn12[k], ent_dn,
                lp_mk1[k], lp_mk12[k], ent_mk, float(mk_model_agree),
                lp_dn1[k] - lp_dn1[0], lp_dn12[k] - lp_dn12[0],
                lp_mk1[k] - lp_mk1[0], lp_mk12[k] - lp_mk12[0],
                lp_s2[k], lp_s2[k] - lp_s2[0], beam_dlp,
                float(ens_conc_4[0]), float(ens_conc_4[1]), float(ens_conc_4[2]), float(ens_conc_4[3]),
                float(ca_rmsf), dchi1, dchi2, sc_rmsd,
            ], dtype=np.float32),
            phys_k7[k],
            dphys,
        ])
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


@torch.no_grad()
def cmd_extract_pippack(a):
    device = torch.device(f"cuda:{a.gpu}")

    def _load_s2(ckpt_path):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cidx_l = list(ck["contact_idx"])
        m = JointARSidechainRefiner(n_contact=len(cidx_l), d_model=256, n_blocks=4, n_heads=8, n_bins=ck.get("n_bins", AR_BINS), dropout=0.0).to(device)
        m.load_state_dict(ck["ema"], strict=True)
        m.eval()
        return m, cidx_l

    if a.split == "train" and a.stage2_fold0_ckpt and a.stage2_fold1_ckpt:
        s2_f0, cidx = _load_s2(a.stage2_fold0_ckpt)
        s2_f1, _ = _load_s2(a.stage2_fold1_ckpt)
        s2_all = None
        print("Using 100% OOF Stage 2 v3 AR models for train split (fold0 + fold1)!", flush=True)
    else:
        s2_all, cidx = _load_s2(a.stage2_all_ckpt)
        s2_f0 = s2_f1 = None

    s2_mhc = None
    if getattr(a, "stage2_mhc_ckpt", None):
        ckm = torch.load(a.stage2_mhc_ckpt, map_location="cpu", weights_only=False)
        s2_mhc = JointSidechainRefiner(n_contact=len(cidx), d_model=256, n_blocks=4, n_heads=8, max_pep_bb_shift=ckm.get("max_bb_shift", 0.15), dropout=0.0).to(device)
        s2_mhc.load_state_dict(ckm["ema"], strict=True)
        s2_mhc.eval()
        print(f"Using Stage 2 v2 MHC refiner for contact-MHC sidechains: {a.stage2_mhc_ckpt}", flush=True)

    pp_models = load_pippack_ensemble(device)
    hid_buf = {}
    hooks = []
    for mi, pm in enumerate(pp_models):
        hooks.append(pm.W_out_chi.W_out.register_forward_pre_hook(
            lambda m, args, _mi=mi: hid_buf.__setitem__(_mi, args[0].detach().clone())
        ))

    rows, _ = _load_shards(a.stage2_cache_dir, a.split)
    my_rows = rows[a.shard::a.num_shards]
    a.out_dir.mkdir(parents=True, exist_ok=True)
    out_file = a.out_dir / f"s3v3_{a.split}_shard{a.shard}.pt"
    if out_file.exists():
        print(f"Shard exists: {out_file}", flush=True)
        return

    t0 = time.time()
    out_complexes = []
    for ci, r in enumerate(my_rows):
        b = _collate_cache([r], device)
        s2_m = s2_all if s2_all is not None else (s2_f0 if peptide_fold(r["peptide"]) == 0 else s2_f1)
        s2_out = s2_m.predict_beams(b, beam_width=4, project_pep_bb=True)

        pep_s2 = s2_out["pred_pep"][0].cpu().numpy()
        mhc_c_s2 = s2_out["pred_mhc_c"][0].cpu().numpy()
        pep_beams = s2_out["pep_beams_sc"][0].cpu().numpy()         # [15, 4, 4, 2]
        pep_beam_lp = s2_out["pep_beam_lp"][0].cpu().numpy()        # [15, 4]
        s2_c1_lg = s2_out["pep_chi1_logits36"][0].cpu().numpy()     # [15, 36]
        full_mhc = r["mhc_a14_in"].numpy().copy()
        if s2_mhc is not None:
            mhc_out = s2_mhc(b)
            full_mhc[cidx] = mhc_out["pred_mhc_c"][0].cpu().numpy()
        else:
            full_mhc[cidx] = mhc_c_s2

        L = len(r["peptide"]); pep_rt = r["pep_rt"].numpy(); mhc_rt = r["mhc_rt"].numpy()
        pep_s2, full_mhc = apply_s250_geometry_polish(pep_s2, full_mhc, pep_rt, L, device=device)

        pb, mhc_pos, n_mhc_kept, xyz_all, rt_all, chem_all = build_pippack_batch(
            full_mhc, mhc_rt, pep_s2, pep_rt, L, device
        )
        sc_cur, _ = Featurizer.calc_sc_dihedrals(xyz_all, rt_all)
        chi_chem = np.asarray(pip_rc.chi_mask_atom14)[rt_all].astype(bool)
        sc_cur = np.where(chi_chem, np.nan_to_num(sc_cur), 0.0).astype(np.float32)

        dn_p_list, dn_o_list = [], []
        for pm in pp_models:
            oa = pm.sample(pb, temperature=0.0, n_recycle=3)
            dn_p_list.append(oa["chi_probs"][0])
            dn_o_list.append(oa["chi_bin_offset"][0])
        avg_dn_p = (dn_p_list[0] + dn_p_list[1] + dn_p_list[2]) / 3.0
        avg_dn_o = (dn_o_list[0] + dn_o_list[1] + dn_o_list[2]) / 3.0
        chi_dn_all = pp_models[0]._chi_prediction_from_probs(avg_dn_p[None], avg_dn_o[None])[0].cpu().numpy()
        avg_dn_p_np = avg_dn_p.float().cpu().numpy()

        N_all = len(rt_all)
        base_X = torch.from_numpy(xyz_all)[None].to(device)
        base_M = torch.from_numpy(chem_all.astype(np.float32))[None].to(device)
        base_SC = torch.from_numpy(sc_cur)[None].to(device)
        base_P = torch.zeros((1, N_all, 4, 73), device=device)
        is_pep_all = np.zeros(N_all, dtype=bool); is_pep_all[n_mhc_kept:] = True

        res_entries = []
        for pi in range(L):
            rt_i = int(pep_rt[pi])
            if not _HAS_CHI1[rt_i]:
                continue
            pip_idx = n_mhc_kept + pi
            pX = base_X.clone(); pM = base_M.clone(); pSC = base_SC.clone()
            pX[0, pip_idx, 5:, :] = 0.0; pM[0, pip_idx, 5:] = 0.0; pSC[0, pip_idx, :] = 0.0
            prevs = {"pred_X": pX, "pred_X_mask": pM, "pred_SC_D": pSC, "pred_SC_D_probs": base_P}

            mk_p_list, mk_o_list, mk_h_list, mk_top1 = [], [], [], []
            for mi, pm in enumerate(pp_models):
                ob = pm.single_sample(pb, prevs, temperature=0.0)
                mk_p_list.append(ob["chi_probs"][0, pip_idx])
                mk_o_list.append(ob["chi_bin_offset"][0, pip_idx])
                mk_h_list.append(hid_buf[mi][0, pip_idx])
                mk_top1.append(int(ob["chi_probs"][0, pip_idx, 0, :72].argmax().item()))
            avg_mk_p = (mk_p_list[0] + mk_p_list[1] + mk_p_list[2]) / 3.0
            avg_mk_o = (mk_o_list[0] + mk_o_list[1] + mk_o_list[2]) / 3.0
            avg_mk_h = ((mk_h_list[0] + mk_h_list[1] + mk_h_list[2]) / 3.0).float().cpu().numpy()
            chi_mk = pp_models[0]._chi_prediction_from_probs(avg_mk_p[None, None], avg_mk_o[None, None])[0, 0].cpu().numpy()
            avg_mk_p_np = avg_mk_p.float().cpu().numpy()

            ag = sum(1 for ai in range(3) for bi in range(ai + 1, 3) if min(abs(mk_top1[ai] - mk_top1[bi]), 72 - abs(mk_top1[ai] - mk_top1[bi])) <= 4)
            mk_agree = ag / 3.0

            cand_xyz, cand_chi = _build_k31_candidates(
                xyz_all[pip_idx], rt_i, chem_all[pip_idx],
                sc_cur[pip_idx], pep_beams[pi], chi_dn_all[pip_idx], chi_mk, device,
            )
            env_p, env_r, env_xc = _env_for_residue(xyz_all, chem_all, rt_all, is_pep_all, pip_idx, True)
            phys = _candidate_physics_k(cand_xyz, chem_all[pip_idx], rt_i, env_p, env_r, env_xc)
            feats = _compute_k31_features(
                cand_xyz, cand_chi, chem_all[pip_idx], rt_i,
                avg_dn_p_np[pip_idx], avg_mk_p_np, mk_agree, s2_c1_lg[pi], pep_beam_lp[pi],
                r["pep_chi_conc"].numpy()[pi], r["pep_ca_rmsf"].numpy()[pi], phys,
            )
            entry = {
                "local_idx": int(pi), "rt": rt_i,
                "feats": feats.astype(np.float16),
                "hid_mk": avg_mk_h.astype(np.float16),
                "cand_xyz": cand_xyz.astype(np.float32),
                "clash_energy": phys[:, 2].astype(np.float32),
            }
            if a.split != "test":
                tp = r["target_pep"].numpy()[pi]; op = r["obs_pep"].numpy()[pi]
                if op[5:].any():
                    errs = _sym_err_k(cand_xyz, tp, op, rt_i)
                    t_sc, _ = Featurizer.calc_sc_dihedrals(tp[None], np.array([rt_i]))
                    per1 = bool(_CHI_PERIODIC[rt_i, 0])
                    c1_ok = np.array([math.degrees(_ang_diff(cand_chi[k, 0], float(t_sc[0, 0]), per1)) <= 20.0 for k in range(N_ACTIONS)], dtype=np.float32)
                    has_c2 = len(chi_angles_atoms.get(resnames[rt_i], [])) >= 2
                    if has_c2 and np.isfinite(t_sc[0, 1]):
                        per2 = bool(_CHI_PERIODIC[rt_i, 1])
                        j12_ok = np.array([float(c1_ok[k] > 0.5 and math.degrees(_ang_diff(cand_chi[k, 1], float(t_sc[0, 1]), per2)) <= 20.0) for k in range(N_ACTIONS)], dtype=np.float32)
                    else:
                        j12_ok = c1_ok.copy()
                    entry["errs"] = errs; entry["chi1_ok"] = c1_ok; entry["joint12_ok"] = j12_ok; entry["has_label"] = True
                else:
                    entry["has_label"] = False
            res_entries.append(entry)

        out_complexes.append({
            "idx": r["idx"], "kind": r["kind"], "peptide": r["peptide"], "allele": r["allele"],
            "pdb_id": r["pdb_id"], "quality": r["quality"],
            "pep_s2": pep_s2, "mhc_s2": full_mhc, "pep_rt": pep_rt, "mhc_rt": mhc_rt,
            "target_pep": r["target_pep"].numpy() if a.split != "test" else None,
            "obs_pep": r["obs_pep"].numpy() if a.split != "test" else None,
            "residues": res_entries,
        })
        if (ci + 1) % 50 == 0 or (ci + 1) == len(my_rows):
            dt = time.time() - t0
            print(f"  [s3v3 {a.split} shard {a.shard}/{a.num_shards}] {ci+1}/{len(my_rows)} ({(ci+1)/max(1e-3,dt):.2f} rec/s)", flush=True)

    for h in hooks: h.remove()
    tmp = out_file.with_suffix(".tmp")
    torch.save({"split": a.split, "shard": a.shard, "contact_idx": cidx, "complexes": out_complexes}, tmp)
    os.replace(tmp, out_file)
    print(f"S3V3_SHARD_DONE {out_file} n={len(out_complexes)} elapsed={time.time()-t0:.1f}s", flush=True)


class Stage3V3Policy(nn.Module):
    def __init__(self, f_dim=62, hid_dim=128):
        super().__init__()
        self.hid_proj = nn.Sequential(nn.LayerNorm(hid_dim), nn.Linear(hid_dim, 32), nn.GELU())
        self.scorer = nn.Sequential(
            nn.LayerNorm(f_dim + 32),
            nn.Linear(f_dim + 32, 128), nn.GELU(), nn.Dropout(0.10),
            nn.Linear(128, 64), nn.GELU(),
            nn.Linear(64, 1),
        )
        self.keep_bias = nn.Parameter(torch.tensor(0.8))

    def forward(self, feats, hid_mk):
        h = self.hid_proj(hid_mk)[:, None, :].expand(-1, feats.shape[1], -1)
        raw = self.scorer(torch.cat([feats, h], dim=-1)).squeeze(-1)
        out = raw - raw[:, :1] - self.keep_bias
        return torch.cat([torch.zeros_like(out[:, :1]), out[:, 1:]], dim=-1)


def _load_v3_shards(s3_dir, split):
    cxs, cidx = [], None
    for p in sorted(s3_dir.glob(f"s3v3_{split}_shard*.pt")):
        d = torch.load(p, map_location="cpu", weights_only=False)
        cidx = d["contact_idx"]; cxs.extend(d["complexes"])
    cxs.sort(key=lambda x: x["idx"])
    return cxs, cidx


def _score_val_pep(val_cxs, pred_peps):
    perm = SC_CONST["perm"]
    by_kind = collections.defaultdict(lambda: {"hv": [], "c1_ok": 0, "c1_tot": 0})
    for c, pp in zip(val_cxs, pred_peps):
        st = by_kind[c["kind"]]; tp, op, prt = c["target_pep"], c["obs_pep"], c["pep_rt"]; L = len(c["peptide"])
        sq = 0.0; n = 0
        for i in range(L):
            oi = op[i]
            if not oi.any(): continue
            ri = int(prt[i]); p1 = pp[i]; p2 = p1[perm[ri]]
            sq += min(float(((p1[oi] - tp[i, oi]) ** 2).sum()), float(((p2[oi] - tp[i, oi]) ** 2).sum()))
            n += int(oi.sum())
        st["hv"].append(math.sqrt(sq / max(1, n)))
        _, pok, ptot = chi1_accuracy(pp[:L], tp[:L], op[:L], prt[:L])
        st["c1_ok"] += pok; st["c1_tot"] += ptot
    return {
        k: {
            "n": len(st["hv"]),
            "pep_heavy_mean": round(float(np.mean(st["hv"])), 4),
            "pep_heavy_med": round(float(np.median(st["hv"])), 4),
            "pep_chi1": round(st["c1_ok"] / max(1, st["c1_tot"]), 4),
        } for k, st in by_kind.items()
    }


def cmd_train_policy(a):
    t0 = time.time()
    device = torch.device("cuda:0")
    train_cxs, cidx = _load_v3_shards(a.s3_cache_dir, "train")
    val_cxs, _ = _load_v3_shards(a.s3_cache_dir, "val")

    feats_l, hid_l, err_l, c1_l, j12_l, w_l, cl_l = [], [], [], [], [], [], []
    for c in train_cxs:
        w_b = 3.0 if c["kind"] == "crystal" else float(np.clip(c["quality"], 0.5, 1.0))
        if len(c["peptide"]) >= 11: w_b *= 1.35
        for r in c["residues"]:
            if not r.get("has_label", False): continue
            feats_l.append(r["feats"].astype(np.float32))
            hid_l.append(r["hid_mk"].astype(np.float32))
            err_l.append(r["errs"].astype(np.float32))
            c1_l.append(r["chi1_ok"].astype(np.float32))
            j12_l.append(r["joint12_ok"].astype(np.float32))
            w_l.append(w_b)
            cl_l.append(r["clash_energy"].astype(np.float32))

    feats_g = torch.from_numpy(np.stack(feats_l, 0)).to(device)
    hid_g = torch.from_numpy(np.stack(hid_l, 0)).to(device)
    err_g = torch.from_numpy(np.stack(err_l, 0)).to(device)
    c1_g = torch.from_numpy(np.stack(c1_l, 0)).to(device)
    j12_g = torch.from_numpy(np.stack(j12_l, 0)).to(device)
    w_g = torch.tensor(w_l, dtype=torch.float32, device=device)
    cl_g = torch.from_numpy(np.stack(cl_l, 0)).to(device)
    M = len(feats_g)
    print(f"Stage 3 v3 OOF train peptide residues: M={M} | val complexes={len(val_cxs)}", flush=True)

    vc_e = np.stack([r["errs"] for c in val_cxs if c["kind"] == "crystal" for r in c["residues"] if r.get("has_label")])
    vc_c = np.stack([r["chi1_ok"] for c in val_cxs if c["kind"] == "crystal" for r in c["residues"] if r.get("has_label")])
    vc_cl = np.stack([r["clash_energy"] for c in val_cxs if c["kind"] == "crystal" for r in c["residues"] if r.get("has_label")])
    print("VAL-CRYSTAL K=31 BANK (N=%d):" % len(vc_e), flush=True)
    for k, nm in [(0, "AR_Beam0"), (1, "AR_Beam1"), (4, "3M_DeNovo"), (5, "3M_Masked"), (6, "3M_MkHyb"), (7, "3M_DnHyb"), (8, "AR1_Mk2")]:
        print("  Act %2d (%-9s): err=%.4f chi1=%.2f%% clash=%.4f" % (k, nm, vc_e[:, k].mean(), 100 * vc_c[:, k].mean(), vc_cl[:, k].mean()), flush=True)
    print("  ORACLE (K=31)    : err=%.4f chi1=%.2f%%" % (vc_e.min(1).mean(), 100 * vc_c[np.arange(len(vc_e)), vc_e.argmin(1)].mean()), flush=True)

    s2_val = _score_val_pep(val_cxs, [c["pep_s2"] for c in val_cxs])
    print("VAL Stage 2 v3 AR baseline:", json.dumps(s2_val), flush=True)

    configs = [
        (1.60, 0.12, 0.25),
        (1.40, 0.18, 0.20),
        (1.20, 0.25, 0.18),
        (1.05, 0.32, 0.15),
        (1.80, 0.10, 0.30),
        (1.30, 0.20, 0.12),
    ]
    thr_grid = (-0.40, -0.20, -0.10, 0.0, 0.10, 0.20, 0.35, 0.50, 0.75, 1.00, 1.50, 2.50, 99.0)
    clash_tols = (0.08, 0.15, 0.30, 0.60)

    best = None; trials = []
    for ci, (aw, chi_w, cl_w) in enumerate(configs):
        torch.manual_seed(a.seed + ci * 31); np.random.seed(a.seed + ci * 31)
        policy = Stage3V3Policy(f_dim=62, hid_dim=128).to(device)
        base_cost = err_g - float(chi_w) * c1_g - 0.06 * j12_g + float(cl_w) * F.relu(cl_g - cl_g[:, :1] - 0.05)
        delta_cost = base_cost - base_cost[:, :1]
        asym_cost = torch.where(delta_cost > 0.0, float(aw) * delta_cost, delta_cost)

        opt = torch.optim.AdamW(policy.parameters(), lr=a.lr, weight_decay=0.02)
        swa_start = max(1, a.steps - 512); swa_sum = None; swa_cnt = 0; bs = 1024

        for step in range(1, a.steps + 1):
            sel = torch.randint(M, (bs,), device=device)
            prog = step / float(a.steps)
            lr = a.min_lr + 0.5 * (a.lr - a.min_lr) * (1.0 + math.cos(math.pi * prog))
            for g in opt.param_groups: g["lr"] = lr
            opt.zero_grad(set_to_none=True)
            sc = policy(feats_g[sel], hid_g[sel])
            probs = F.softmax(sc, dim=-1)
            exp_cost = (probs * asym_cost[sel]).sum(-1)
            reg = 0.002 * sc[:, 1:].square().mean()
            wb = w_g[sel]
            loss = (exp_cost * wb).sum() / wb.sum() + reg
            loss.backward()
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
            if step > swa_start:
                with torch.no_grad():
                    if swa_sum is None:
                        swa_sum = {k: v.detach().float().clone() for k, v in policy.state_dict().items()}
                    else:
                        for k, v in policy.state_dict().items():
                            if torch.is_floating_point(v): swa_sum[k].add_(v.detach().float())
                    swa_cnt += 1

        swa_sd = {k: (swa_sum[k] / float(swa_cnt)).to(v.dtype) if torch.is_floating_point(v) else v.detach().clone() for k, v in policy.state_dict().items()}
        policy.load_state_dict(swa_sd, strict=True); policy.eval()

        raw_val_sc = []
        with torch.no_grad():
            for c in val_cxs:
                rl = c["residues"]
                if rl:
                    f_t = torch.from_numpy(np.stack([r["feats"].astype(np.float32) for r in rl], 0)).to(device)
                    h_t = torch.from_numpy(np.stack([r["hid_mk"].astype(np.float32) for r in rl], 0)).to(device)
                    raw_val_sc.append(policy(f_t, h_t).cpu().numpy())
                else:
                    raw_val_sc.append(None)

        c0 = s2_val["crystal"]; cfg_best = None
        for ctol in clash_tols:
            for tp in thr_grid:
                vp = []; n_chg = n_tot = 0
                for c, smat in zip(val_cxs, raw_val_sc):
                    pep = c["pep_s2"].copy()
                    if smat is not None:
                        for j, r in enumerate(c["residues"]):
                            n_tot += 1; s_row = smat[j].copy(); cl = r["clash_energy"]
                            for k in range(1, N_ACTIONS):
                                if cl[k] > cl[0] + ctol: s_row[k] = -1e9
                            bk = int(np.argmax(s_row))
                            if bk != 0 and s_row[bk] > tp:
                                pep[r["local_idx"]] = r["cand_xyz"][bk]; n_chg += 1
                    vp.append(pep)
                rep = _score_val_pep(val_cxs, vp)
                cv = rep["crystal"]; bv = rep.get("boltz", cv)
                if cv["pep_heavy_mean"] > c0["pep_heavy_mean"] + 0.002:
                    continue
                obj = (
                    1.00 * cv["pep_heavy_mean"] + 0.60 * cv["pep_heavy_med"] - 0.40 * cv["pep_chi1"]
                    + 0.25 * (bv["pep_heavy_mean"] - 0.30 * bv["pep_chi1"])
                )
                if cfg_best is None or obj < cfg_best[0]:
                    cfg_best = (obj, tp, ctol, rep, {"pep_changed": n_chg, "pep_total": n_tot})

        obj, tp, ctol, rep, st = cfg_best
        cv = rep["crystal"]; bv = rep.get("boltz", cv)
        print(
            "[cfg %d] aw=%.2f chi_w=%.2f cl_w=%.2f thr=%.2f ctol=%.2f obj=%.4f | CRYS: hv_m=%.4f hv_med=%.4f chi1=%.2f%% | BOLTZ: chi1=%.2f%% | edits=%d/%d"
            % (ci, aw, chi_w, cl_w, tp, ctol, obj, cv["pep_heavy_mean"], cv["pep_heavy_med"], 100 * cv["pep_chi1"], 100 * bv["pep_chi1"], st["pep_changed"], st["pep_total"]),
            flush=True,
        )
        trials.append({"cfg": [aw, chi_w, cl_w], "thr": tp, "ctol": ctol, "obj": round(obj, 5), "val": rep, "stats": st})
        if best is None or obj < best[0]:
            best = (obj, tp, ctol, rep, st, swa_sd, swa_cnt, (aw, chi_w, cl_w))

    obj, tp, ctol, rep, st, sd, swa_cnt, bcfg = best
    a.run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {k: v.cpu() for k, v in sd.items()},
        "contact_idx": cidx, "thr_pep": tp, "clash_tol": ctol, "best_cfg": bcfg,
        "swa_steps": swa_cnt, "val_stage2": s2_val, "val_stage3": rep, "val_stats": st,
    }, a.run_dir / "best_stage3_v3.pt")
    (a.run_dir / "COMPLETE.json").write_text(json.dumps({
        "best_cfg": list(bcfg), "thr_pep": tp, "clash_tol": ctol,
        "val_stage2": s2_val, "val_stage3": rep, "val_stats": st,
        "trials": trials, "elapsed_s": round(time.time() - t0, 1),
    }, indent=2))
    print(f"STAGE3_V3_TRAIN_DONE best_cfg={bcfg} thr={tp} ctol={ctol} obj={obj:.4f} elapsed={time.time()-t0:.1f}s", flush=True)


@torch.no_grad()
def cmd_eval(a):
    device = torch.device("cuda:0")
    ck = torch.load(a.policy_ckpt, map_location="cpu", weights_only=False)
    cidx = list(ck["contact_idx"])
    policy = Stage3V3Policy(f_dim=62, hid_dim=128).to(device)
    policy.load_state_dict(ck["state_dict"], strict=True); policy.eval()

    test_cxs, _ = _load_v3_shards(a.s3_cache_dir, "test")
    ds = LockedTestA2Dataset(a.gpfs_root); N = len(ds.records)
    tp = float(ck["thr_pep"]); ctol = float(ck["clash_tol"])

    pred_pep_all = np.zeros((N, 15, 14, 3), dtype=np.float32)
    pred_mhc_all = np.zeros((N, 180, 14, 3), dtype=np.float32)
    n_chg = n_tot = 0; act_hist = collections.Counter()

    for c in test_cxs:
        idx = c["idx"]; pep = c["pep_s2"].copy(); mhc = c["mhc_s2"].copy(); rl = c["residues"]
        if rl:
            f_t = torch.from_numpy(np.stack([r["feats"].astype(np.float32) for r in rl], 0)).to(device)
            h_t = torch.from_numpy(np.stack([r["hid_mk"].astype(np.float32) for r in rl], 0)).to(device)
            smat = policy(f_t, h_t).cpu().numpy()
            for j, r in enumerate(rl):
                n_tot += 1; s_row = smat[j].copy(); cl = r["clash_energy"]
                for k in range(1, N_ACTIONS):
                    if cl[k] > cl[0] + ctol: s_row[k] = -1e9
                bk = int(np.argmax(s_row))
                if bk != 0 and s_row[bk] > tp:
                    pep[r["local_idx"]] = r["cand_xyz"][bk]; n_chg += 1; act_hist[bk] += 1
                else:
                    act_hist[0] += 1
        pred_pep_all[idx] = pep; pred_mhc_all[idx] = mhc

    print(
        f"Stage 3 v3 test edits: {n_chg}/{n_tot} ({100*n_chg/max(1,n_tot):.1f}%), "
        f"keep={act_hist[0]}, ar_beams={act_hist[1]+act_hist[2]+act_hist[3]}, dn={act_hist[4]}, mk={act_hist[5]}, hybs={act_hist[6]+act_hist[7]+act_hist[8]}, rot24={sum(v for k,v in act_hist.items() if k>=9)}",
        flush=True,
    )
    ret65_path = a.gpfs_root / "code/retained65_pdbs.json"
    retained65 = set(json.loads(ret65_path.read_text())) if ret65_path.exists() else None
    rows, report = score_predictions(ds, pred_pep_all, pred_mhc_all, np.asarray(cidx), retained65)
    report["policy_ckpt"] = str(a.policy_ckpt)
    report["policy_edits"] = {"pep_changed": n_chg, "pep_total": n_tot}
    report["thr_pep"] = tp; report["clash_tol"] = ctol

    a.outdir.mkdir(parents=True, exist_ok=True)
    (a.outdir / "summary_full.json").write_text(json.dumps(report, indent=2))
    (a.outdir / "per_complex_full.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    np.savez_compressed(a.outdir / "predictions.npz", pep_atom14=pred_pep_all, mhc_atom14=pred_mhc_all)
    print("STAGE3_V3_EVAL_COMPLETE " + json.dumps(report, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("extract-pippack")
    p1.add_argument("--stage2-cache-dir", type=Path, required=True)
    p1.add_argument("--stage2-all-ckpt", type=Path, default=None)
    p1.add_argument("--stage2-fold0-ckpt", type=Path, default=None)
    p1.add_argument("--stage2-fold1-ckpt", type=Path, default=None)
    p1.add_argument("--stage2-mhc-ckpt", type=Path, default=None)
    p1.add_argument("--out-dir", type=Path, required=True)
    p1.add_argument("--split", choices=["train", "val", "test"], required=True)
    p1.add_argument("--shard", type=int, default=0)
    p1.add_argument("--num-shards", type=int, default=1)
    p1.add_argument("--gpu", type=int, default=0)

    p2 = sub.add_parser("train-policy")
    p2.add_argument("--s3-cache-dir", type=Path, required=True)
    p2.add_argument("--run-dir", type=Path, required=True)
    p2.add_argument("--steps", type=int, default=2048)
    p2.add_argument("--lr", type=float, default=8e-4)
    p2.add_argument("--min-lr", type=float, default=5e-5)
    p2.add_argument("--seed", type=int, default=2034)

    p3 = sub.add_parser("eval")
    p3.add_argument("--gpfs-root", type=Path, default=Path.home() / "gpfs/prismmhc_a2_joint")
    p3.add_argument("--s3-cache-dir", type=Path, required=True)
    p3.add_argument("--policy-ckpt", type=Path, required=True)
    p3.add_argument("--outdir", type=Path, required=True)

    a = ap.parse_args()
    if a.cmd == "extract-pippack":
        cmd_extract_pippack(a)
    elif a.cmd == "train-policy":
        cmd_train_policy(a)
    else:
        cmd_eval(a)


if __name__ == "__main__":
    main()
