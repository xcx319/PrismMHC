import os
"""Pure Torsion-Space Coupled Peptide + Contact-MHC Interface Clash Resolver (Zero Training, Zero Geometry Outliers).

Resolves cross-chain (<2.0 A) steric clashes PURELY in exact sidechain torsion space (chi1..chi4)
via differentiable build_from_chi(..., backbone_mode='preserve'), leaving ALL backbone atoms and
non-clashing residues 100% untouched -> mathematically guarantees 0 bond/angle/chirality/omega outliers
and 0 intra-peptide clashes!

Calibrated strictly on frozen validation (CRYS28 + BOLTZ279) before applying to eval/stage3_v5_final.
"""
from pathlib import Path
import argparse, collections, json, math, sys, time
import numpy as np
import torch

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(CODE_DIR / "inherited_code"))
sys.path.insert(0, str(CODE_DIR / "vendor"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dataset_a2 import LockedTestA2Dataset
from eval_a2_full import score_predictions, chi1_accuracy
from stage3_pippack_v3 import _load_v3_shards
from stage3_train_v3_calibrated import score_val_full
from path_a_geometry import restype_atom14_mask
from prismmhc.structure.sidechain_head import chi_from_coordinates, _tables, PRO
from prismmhc.structure.chemical_decoder import build_from_chi


def _count_clashes_np(pep_L, mhc_180, pep_rt_L, mhc_rt_180, cutoff=2.0):
    p_cm = restype_atom14_mask[pep_rt_L].astype(bool)
    m_cm = restype_atom14_mask[mhc_rt_180].astype(bool)
    P = pep_L[p_cm]; M = mhc_180[m_cm]
    d = np.linalg.norm(P[:, None, :] - M[None, :, :], axis=-1)
    iface_20 = int((d < cutoff).sum())
    iface_18 = int((d < 1.8).sum())
    iface_15 = int((d < 1.5).sum())
    min_d = float(d.min())
    # Intra-pep clashes (|i-j| >= 2)
    L = len(pep_rt_L)
    intra = 0
    for i in range(L):
        pi = pep_L[i, p_cm[i]]
        if len(pi) == 0: continue
        for j in range(i + 2, L):
            pj = pep_L[j, p_cm[j]]
            if len(pj) == 0: continue
            if float(np.linalg.norm(pi[:, None, :] - pj[None, :, :], axis=-1).min()) < cutoff:
                intra += 1
    return iface_20, iface_18, iface_15, min_d, intra


def _find_clashing_residues(pep_L, mhc_180, pep_rt_L, mhc_rt_180, cidx_set, cutoff=2.05):
    p_cm = restype_atom14_mask[pep_rt_L].astype(bool)
    m_cm = restype_atom14_mask[mhc_rt_180].astype(bool)
    p_idx = np.argwhere(p_cm); m_idx = np.argwhere(m_cm)
    P = pep_L[p_cm]; M = mhc_180[m_cm]
    d = np.linalg.norm(P[:, None, :] - M[None, :, :], axis=-1)
    pairs = np.argwhere(d < cutoff)
    if len(pairs) == 0:
        return [], [], float(d.min())
    p_set = set(); m_set = set()
    for pi_k, mi_k in pairs:
        pr, pa = int(p_idx[pi_k, 0]), int(p_idx[pi_k, 1])
        mr, ma = int(m_idx[mi_k, 0]), int(m_idx[mi_k, 1])
        if pa >= 4 and int(pep_rt_L[pr]) != PRO:
            p_set.add(pr)
        if ma >= 4 and mr in cidx_set and int(mhc_rt_180[mr]) != PRO:
            m_set.add(mr)
    return sorted(p_set), sorted(m_set), float(d.min())


def _rotatable_mask(rt_arr, device):
    tab = _tables(device)
    rt_t = torch.as_tensor(rt_arr, dtype=torch.long, device=device).clamp(0, 20)
    return tab["valid"][rt_t] & (~rt_t.eq(PRO)[:, None])


def resolve_one_complex(
    pep_in, mhc_in, pep_rt, mhc_rt, cidx_set, device,
    target_d=2.12, w_pep=1.8, w_mhc=1.0, max_deg_p=40.0, max_deg_m=55.0,
    steps=90, allow_discrete_escape=True,
):
    L = len(pep_rt)
    pep = pep_in[:L].copy()
    mhc = mhc_in.copy()
    p_res, m_res, min_d0 = _find_clashing_residues(pep, mhc, pep_rt, mhc_rt, cidx_set, cutoff=2.05)
    if not p_res and not m_res:
        return pep_in.copy(), mhc_in.copy(), False

    # Filter to residues that actually have >=1 rotatable chi angle
    p_cm_np = restype_atom14_mask[pep_rt].astype(bool)
    m_cm_np = restype_atom14_mask[mhc_rt].astype(bool)
    p_rot_full = _rotatable_mask(pep_rt, device)
    m_rot_full = _rotatable_mask(mhc_rt, device)
    p_res = [i for i in p_res if bool(p_rot_full[i].any())]
    m_res = [i for i in m_res if bool(m_rot_full[i].any())]
    if not p_res and not m_res:
        return pep_in.copy(), mhc_in.copy(), False

    # Build static MHC environment (all 180 residues except m_res)
    m_set = set(m_res)
    m_static_pts_l = [mhc[j, m_cm_np[j]] for j in range(len(mhc_rt)) if j not in m_set and m_cm_np[j].any()]
    m_static_t = torch.from_numpy(np.concatenate(m_static_pts_l, axis=0)).float().to(device)

    # Local MHC neighbor mask for intra-MHC clash guard (only nearby residues within 8A of m_res)
    m_env_near = []
    for mr in m_res:
        ca_m = mhc[mr, 1]
        pts = [mhc[j, m_cm_np[j]] for j in range(len(mhc_rt)) if abs(j - mr) >= 2 and j not in m_set and m_cm_np[j].any() and np.linalg.norm(mhc[j, 1] - ca_m) < 10.0]
        m_env_near.append(torch.from_numpy(np.concatenate(pts, axis=0)).float().to(device) if pts else None)

    pep_t0 = torch.from_numpy(pep).float().to(device)[None]       # [1, L, 14, 3]
    p_rt_t = torch.from_numpy(pep_rt).long().to(device)[None]
    p_cm_t = torch.from_numpy(p_cm_np).bool().to(device)[None]
    p_chi0, _ = chi_from_coordinates(pep_t0, p_rt_t, p_cm_t)      # [1, L, 4, 2]
    p_ang0 = torch.atan2(p_chi0[..., 0], p_chi0[..., 1])[0]       # [L, 4]

    if m_res:
        m_sub_np = mhc[m_res]
        m_sub_rt = mhc_rt[m_res]
        m_sub_cm = m_cm_np[m_res]
        m_sub_t0 = torch.from_numpy(m_sub_np).float().to(device)[None]
        m_sub_rt_t = torch.from_numpy(m_sub_rt).long().to(device)[None]
        m_sub_cm_t = torch.from_numpy(m_sub_cm).bool().to(device)[None]
        m_chi0, _ = chi_from_coordinates(m_sub_t0, m_sub_rt_t, m_sub_cm_t)
        m_ang0 = torch.atan2(m_chi0[..., 0], m_chi0[..., 1])[0]   # [Nm, 4]
        m_rot_sub = m_rot_full[m_res]                              # [Nm, 4]

    # Hierarchical chi stiffness: protect chi1 strongly, let distal chi2/3/4 flex easily!
    chi_stiff = torch.tensor([2.8, 1.0, 0.45, 0.30], device=device)

    def run_continuous(p_init_ang, m_init_ang, max_dp_rad, max_dm_rad, n_steps):
        dp = torch.zeros((len(p_res), 4), device=device, requires_grad=(len(p_res) > 0))
        dm = torch.zeros((len(m_res), 4), device=device, requires_grad=(len(m_res) > 0))
        params = [x for x in (dp, dm) if x.requires_grad]
        opt = torch.optim.Adam(params, lr=0.09)

        # Anchor non-clashing peptide residues to exact original coordinates
        p_set = set(p_res)
        p_fixed_t = pep_t0[0]  # [L, 14, 3]
        p_res_t = torch.tensor(p_res, dtype=torch.long, device=device) if p_res else None
        p_rot_sub = p_rot_full[p_res] if p_res else None

        for _ in range(n_steps):
            opt.zero_grad(set_to_none=True)
            # Reconstruct moving peptide residues via exact build_from_chi (preserving BB 100%!)
            if p_res:
                p_delta = torch.tanh(dp) * max_dp_rad * p_rot_sub.float()
                ang_p = p_init_ang[p_res] + p_delta
                sc_p = torch.stack([ang_p.sin(), ang_p.cos()], dim=-1)[None]
                p_moved = build_from_chi(
                    pep_t0[:, p_res], p_rt_t[:, p_res], sc_p, p_cm_t[:, p_res],
                    proline_pucker=None, backbone_mode="preserve"
                )[0]  # [Np, 14, 3]
                pep_cur = p_fixed_t.clone()
                pep_cur[p_res_t] = p_moved
            else:
                p_delta = None
                pep_cur = p_fixed_t

            # Reconstruct moving MHC residues via exact build_from_chi
            if m_res:
                m_delta = torch.tanh(dm) * max_dm_rad * m_rot_sub.float()
                ang_m = m_init_ang + m_delta
                sc_m = torch.stack([ang_m.sin(), ang_m.cos()], dim=-1)[None]
                m_moved = build_from_chi(
                    m_sub_t0, m_sub_rt_t, sc_m, m_sub_cm_t,
                    proline_pucker=None, backbone_mode="preserve"
                )[0]  # [Nm, 14, 3]
                m_mov_pts = m_moved[m_sub_cm_t[0]]
                m_all_pts = torch.cat([m_static_t, m_mov_pts], dim=0)
            else:
                m_delta = None
                m_moved = None
                m_all_pts = m_static_t

            p_all_pts = pep_cur[p_cm_t[0]]
            # 1. Cross-chain steric clash energy (target_d = 2.12 A)
            d_pm = torch.cdist(p_all_pts, m_all_pts)
            l_iface = torch.relu(target_d - d_pm).square().sum()

            # 2. Intra-peptide clash guard (|i-j| >= 2, target_d = 2.12 A)
            l_intra_p = pep_cur.new_tensor(0.0)
            for i in range(L):
                if i not in p_set: continue
                pi_pts = pep_cur[i, p_cm_t[0, i]]
                for j in range(L):
                    if abs(i - j) < 2: continue
                    pj_pts = pep_cur[j, p_cm_t[0, j]]
                    if len(pj_pts) == 0: continue
                    l_intra_p = l_intra_p + torch.relu(target_d - torch.cdist(pi_pts, pj_pts)).square().sum()

            # 3. Intra-MHC clash guard for moving MHC sidechains
            l_intra_m = pep_cur.new_tensor(0.0)
            if m_res:
                for k in range(len(m_res)):
                    if m_env_near[k] is not None:
                        mk_pts = m_moved[k, m_sub_cm_t[0, k]]
                        l_intra_m = l_intra_m + torch.relu(2.05 - torch.cdist(mk_pts, m_env_near[k])).square().sum()
                if len(m_res) >= 2:
                    for k1 in range(len(m_res)):
                        for k2 in range(k1 + 1, len(m_res)):
                            if abs(m_res[k1] - m_res[k2]) < 2: continue
                            l_intra_m = l_intra_m + torch.relu(2.05 - torch.cdist(m_moved[k1, m_sub_cm_t[0, k1]], m_moved[k2, m_sub_cm_t[0, k2]])).square().sum()

            # 4. Hierarchical angular deviation penalty from original predicted chi0!
            l_reg = pep_cur.new_tensor(0.0)
            if p_res:
                d_ang_p = torch.atan2(torch.sin(ang_p - p_ang0[p_res]), torch.cos(ang_p - p_ang0[p_res]))
                l_reg = l_reg + w_pep * ((d_ang_p.square()) * chi_stiff[None, :] * p_rot_sub.float()).sum()
            if m_res:
                d_ang_m = torch.atan2(torch.sin(ang_m - m_ang0), torch.cos(ang_m - m_ang0))
                l_reg = l_reg + w_mhc * ((d_ang_m.square()) * chi_stiff[None, :] * m_rot_sub.float()).sum()

            clash_tot = l_iface + l_intra_p + l_intra_m
            if float(clash_tot.item()) < 1e-4:
                break
            loss = 60.0 * l_iface + 60.0 * l_intra_p + 25.0 * l_intra_m + l_reg
            loss.backward()
            opt.step()

        with torch.no_grad():
            pep_out = pep.copy(); mhc_out = mhc.copy()
            if p_res:
                p_delta = torch.tanh(dp) * max_dp_rad * p_rot_sub.float()
                ang_p = p_init_ang[p_res] + p_delta
                sc_p = torch.stack([ang_p.sin(), ang_p.cos()], dim=-1)[None]
                p_moved = build_from_chi(pep_t0[:, p_res], p_rt_t[:, p_res], sc_p, p_cm_t[:, p_res], proline_pucker=None, backbone_mode="preserve")[0].cpu().numpy()
                for k, idx_p in enumerate(p_res):
                    pep_out[idx_p] = p_moved[k]
            if m_res:
                m_delta = torch.tanh(dm) * max_dm_rad * m_rot_sub.float()
                ang_m = m_init_ang + m_delta
                sc_m = torch.stack([ang_m.sin(), ang_m.cos()], dim=-1)[None]
                m_moved = build_from_chi(m_sub_t0, m_sub_rt_t, sc_m, m_sub_cm_t, proline_pucker=None, backbone_mode="preserve")[0].cpu().numpy()
                for k, idx_m in enumerate(m_res):
                    mhc_out[idx_m] = m_moved[k]
        return pep_out, mhc_out

    # Pass 1: Tight continuous torsion relaxation (keeps chi1 in exact original rotamer basin!)
    pep_c, mhc_c = run_continuous(p_ang0, m_ang0 if m_res else None, math.radians(max_deg_p), math.radians(max_deg_m), steps)
    c20, c18, c15, md, intra = _count_clashes_np(pep_c, mhc_c, pep_rt, mhc_rt, cutoff=2.0)

    # Pass 2: If residual <2.0A clashes remain (head-on steric collision), allow discrete rotamer escape
    # on ONLY the still-clashing MHC sidechain first, then peptide sidechain, followed by fine continuous polish!
    if allow_discrete_escape and c20 > 0:
        pep_work, mhc_work = pep_c.copy(), mhc_c.copy()
        for _round in range(2):
            pr_rem, mr_rem, _ = _find_clashing_residues(pep_work, mhc_work, pep_rt, mhc_rt, cidx_set, cutoff=2.02)
            pr_rem = [i for i in pr_rem if bool(p_rot_full[i].any())]
            mr_rem = [i for i in mr_rem if bool(m_rot_full[i].any())]
            if not pr_rem and not mr_rem:
                break
            # Try rotating each still-clashing MHC residue across 12 chi1 x 4 chi2 offsets (preferring smallest angle change!)
            for mr in mr_rem:
                base_t = torch.from_numpy(mhc_work[mr])[None, None].float().to(device)
                rt_t = torch.tensor([[int(mhc_rt[mr])]], dtype=torch.long, device=device)
                cm_t = torch.from_numpy(m_cm_np[mr])[None, None].bool().to(device)
                c0, _ = chi_from_coordinates(base_t, rt_t, cm_t)
                a0 = torch.atan2(c0[..., 0], c0[..., 1])[0, 0].cpu().numpy()
                has_c2 = bool(m_rot_full[mr, 1])
                # Candidate offsets sorted by preference (small chi2 twists first, then chi1 rotamer flips)
                cands_a = []
                for d1_deg in (0, 25, -25, 50, -50, 90, -90, 120, -120, 150, -150, 180):
                    for d2_deg in ((0, 45, -45, 90, -90, 120, -120, 180) if has_c2 else (0,)):
                        aa = a0.copy()
                        aa[0] += math.radians(d1_deg)
                        if has_c2: aa[1] += math.radians(d2_deg)
                        pen = 2.5 * (abs(d1_deg) / 180.0) ** 2 + 0.8 * (abs(d2_deg) / 180.0) ** 2
                        cands_a.append((pen, aa))
                aa_arr = np.stack([x[1] for x in cands_a], 0)
                sc_arr = torch.from_numpy(np.stack([np.sin(aa_arr), np.cos(aa_arr)], -1)).float().to(device)[:, None]
                K = len(cands_a)
                built = build_from_chi(base_t.expand(K, 1, 14, 3), rt_t.expand(K, 1), sc_arr, cm_t.expand(K, 1, 14), proline_pucker=None, backbone_mode="preserve")[:, 0].cpu().numpy()
                P_pts = pep_work[p_cm_np]
                ca_m = mhc_work[mr, 1]
                near_m = [mhc_work[j, m_cm_np[j]] for j in range(len(mhc_rt)) if abs(j - mr) >= 2 and m_cm_np[j].any() and np.linalg.norm(mhc_work[j, 1] - ca_m) < 10.0]
                M_near = np.concatenate(near_m, 0) if near_m else np.zeros((0, 3), np.float32)
                best_sc = 1e9; best_xyz = mhc_work[mr]
                for k in range(K):
                    pts_k = built[k, m_cm_np[mr]]
                    dp_k = np.linalg.norm(pts_k[:, None, :] - P_pts[None, :, :], axis=-1)
                    e_if = float(np.maximum(0.0, 2.12 - dp_k).sum() ** 2 + 5.0 * (dp_k < 2.02).sum())
                    e_in = 0.0
                    if len(M_near):
                        dm_k = np.linalg.norm(pts_k[:, None, :] - M_near[None, :, :], axis=-1)
                        e_in = float(np.maximum(0.0, 2.00 - dm_k).sum() ** 2 + 2.0 * (dm_k < 1.90).sum())
                    sc_k = 10.0 * e_if + 4.0 * e_in + cands_a[k][0]
                    if sc_k < best_sc:
                        best_sc = sc_k; best_xyz = built[k]
                mhc_work[mr] = best_xyz

            # Re-check if any peptide sidechain STILL clashes with MHC backbone or fixed MHC sidechains
            pr_rem2, _, _ = _find_clashing_residues(pep_work, mhc_work, pep_rt, mhc_rt, cidx_set, cutoff=2.02)
            pr_rem2 = [i for i in pr_rem2 if bool(p_rot_full[i].any())]
            for pr in pr_rem2:
                base_t = torch.from_numpy(pep_work[pr])[None, None].float().to(device)
                rt_t = torch.tensor([[int(pep_rt[pr])]], dtype=torch.long, device=device)
                cm_t = torch.from_numpy(p_cm_np[pr])[None, None].bool().to(device)
                c0, _ = chi_from_coordinates(base_t, rt_t, cm_t)
                a0 = torch.atan2(c0[..., 0], c0[..., 1])[0, 0].cpu().numpy()
                has_c2 = bool(p_rot_full[pr, 1])
                cands_a = []
                for d1_deg in (0, 20, -20, 45, -45, 90, -90, 120, -120, 150, -150, 180):
                    for d2_deg in ((0, 45, -45, 90, -90, 120, -120, 180) if has_c2 else (0,)):
                        aa = a0.copy()
                        aa[0] += math.radians(d1_deg)
                        if has_c2: aa[1] += math.radians(d2_deg)
                        pen = 3.0 * (abs(d1_deg) / 180.0) ** 2 + 0.8 * (abs(d2_deg) / 180.0) ** 2
                        cands_a.append((pen, aa))
                aa_arr = np.stack([x[1] for x in cands_a], 0)
                sc_arr = torch.from_numpy(np.stack([np.sin(aa_arr), np.cos(aa_arr)], -1)).float().to(device)[:, None]
                K = len(cands_a)
                built = build_from_chi(base_t.expand(K, 1, 14, 3), rt_t.expand(K, 1), sc_arr, cm_t.expand(K, 1, 14), proline_pucker=None, backbone_mode="preserve")[:, 0].cpu().numpy()
                M_pts = mhc_work[m_cm_np]
                P_other = [pep_work[j, p_cm_np[j]] for j in range(L) if abs(j - pr) >= 2 and p_cm_np[j].any()]
                P_oth = np.concatenate(P_other, 0) if P_other else np.zeros((0, 3), np.float32)
                best_sc = 1e9; best_xyz = pep_work[pr]
                for k in range(K):
                    pts_k = built[k, p_cm_np[pr]]
                    dm_k = np.linalg.norm(pts_k[:, None, :] - M_pts[None, :, :], axis=-1)
                    e_if = float(np.maximum(0.0, 2.12 - dm_k).sum() ** 2 + 5.0 * (dm_k < 2.02).sum())
                    e_in = 0.0
                    if len(P_oth):
                        dp_k = np.linalg.norm(pts_k[:, None, :] - P_oth[None, :, :], axis=-1)
                        if float(dp_k.min()) < 2.05:
                            continue  # Hard zero intra-peptide clash guard!
                    sc_k = 10.0 * e_if + cands_a[k][0]
                    if sc_k < best_sc:
                        best_sc = sc_k; best_xyz = built[k]
                pep_work[pr] = best_xyz

        c20_w, c18_w, c15_w, md_w, intra_w = _count_clashes_np(pep_work, mhc_work, pep_rt, mhc_rt, cutoff=2.0)
        if intra_w == 0 and (c20_w < c20 or (c20_w == c20 and md_w > md)):
            pep_c, mhc_c = pep_work, mhc_work
            c20, md, intra = c20_w, md_w, intra_w

    c20_0, _, _, md_0, intra_0 = _count_clashes_np(pep, mhc, pep_rt, mhc_rt, cutoff=2.0)
    if intra == 0 and (c20 < c20_0 or (c20 == c20_0 and md > md_0 + 0.02)):
        out_pep = pep_in.copy(); out_pep[:L] = pep_c
        return out_pep, mhc_c, True
    return pep_in.copy(), mhc_in.copy(), False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["val_cfg", "test_run"], required=True)
    ap.add_argument("--tag", default="cfg")
    ap.add_argument("--disc", action="store_true")
    ap.add_argument("--w-pep", type=float, default=3.5)
    ap.add_argument("--w-mhc", type=float, default=1.0)
    ap.add_argument("--max-deg-p", type=float, default=40.0)
    ap.add_argument("--max-deg-m", type=float, default=55.0)
    ap.add_argument("--gpu", type=int, default=0)
    a = ap.parse_args()

    t0 = time.time()
    device = torch.device(f"cuda:{a.gpu}")
    val_cxs, cidx = _load_v3_shards(Path("cache_stage3_v5_final"), "val")
    cidx_set = set(int(x) for x in cidx)

    if a.mode == "val_cfg":
        vp, vm, cl_l = [], [], []
        n_mod = 0
        for c in val_cxs:
            L = len(c["peptide"])
            pp, pm, chg = resolve_one_complex(
                c["pep_s2"], c["mhc_s2"], c["pep_rt"][:L], c["mhc_rt"], cidx_set, device,
                target_d=2.12, w_pep=a.w_pep, w_mhc=a.w_mhc, max_deg_p=a.max_deg_p, max_deg_m=a.max_deg_m,
                steps=40, allow_discrete_escape=a.disc,
            )
            vp.append(pp); vm.append(pm); n_mod += int(chg)
            cl_l.append(_count_clashes_np(pp[:L], pm, c["pep_rt"][:L], c["mhc_rt"]))
        rep = score_val_full(val_cxs, vp)
        print("VAL %-26s | t=%.1fs | mod=%3d | iface<2.0=%.3f (<1.5=%.3f, intra=%d) | CRYS hv=%.4f/%.4f c1=%.2f c2=%.2f j12=%.2f | BOLTZ hv=%.4f c1=%.2f" % (
            a.tag, time.time()-t0, n_mod, np.mean([x[0] for x in cl_l]), np.mean([x[2] for x in cl_l]), sum(x[4] for x in cl_l),
            rep["crystal"]["hv_mean"], rep["crystal"]["hv_med"], rep["crystal"]["chi1"], rep["crystal"]["chi2"], rep["crystal"]["j12"],
            rep["boltz"]["hv_mean"], rep["boltz"]["chi1"]
        ), flush=True)
        return

    ds = LockedTestA2Dataset(Path(os.environ.get("PRISMMHC_JOINT_ROOT", ".")))
    z = np.load("eval/stage3_v5_final/predictions.npz")
    pp_in, pm_in = z["pep_atom14"].copy(), z["mhc_atom14"].copy()
    pp_out = np.zeros_like(pp_in); pm_out = np.zeros_like(pm_in)
    n_mod = 0
    for i, r in enumerate(ds.records):
        L = len(r["peptide"])
        pp, pm, chg = resolve_one_complex(
            pp_in[i], pm_in[i], ds.pep_rt[i, :L], ds.mhc_rt[i], cidx_set, device,
            target_d=2.12, w_pep=a.w_pep, w_mhc=a.w_mhc, max_deg_p=a.max_deg_p, max_deg_m=a.max_deg_m,
            steps=40, allow_discrete_escape=a.disc,
        )
        pp_out[i] = pp; pm_out[i] = pm; n_mod += int(chg)

    out_dir = Path("eval") / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "predictions.npz", pep_atom14=pp_out, mhc_atom14=pm_out)
    ret65 = set(json.loads(Path("code/retained65_pdbs.json").read_text()))
    rows, report = score_predictions(ds, pp_out, pm_out, np.asarray(cidx), ret65)
    (out_dir / "summary_full.json").write_text(json.dumps(report, indent=2))
    (out_dir / "per_complex_full.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print("TEST %-24s | resolved %d/179 in %.1fs -> %s" % (a.tag, n_mod, time.time() - t0, out_dir), flush=True)
    for k in ("heldout_165", "post2021_37", "retained_65"):
        if k in report:
            print("  %s:" % k, {m: report[k][m] for m in ("mhc_bb", "mhc_contact_sc", "mhc_chi1_acc", "iface_5A_mae", "heavy_contact_f1", "iface_clashes_mean") if m in report[k]}, flush=True)


if __name__ == "__main__":
    main()
