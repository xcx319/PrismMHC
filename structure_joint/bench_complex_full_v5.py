"""Comprehensive head-to-head pMHC-I complex structure benchmark for NMI Fig. 4 & Ext. Data Fig. 3.

Evaluates Donor, PrismMHC-Joint-A2 (Stage 1 / 1.5 / 2 / v2 / v5 Final), AlphaFold3 (all 179),
MHC-Fine, tFold-pMHC, PANDORA, and AF2-finetune on identical crystal masks:
  - CAPRI-peptide DockQ v2 (fnat@4A, iRMSD@8A_CB, L-RMSD, High/Med/Acc/Inc tiers)
  - Standard protein-protein DockQ & Superposition-free Interface lDDT (iLDDT@15A)
  - MHC groove induced-fit suite (full-180 BB, beta-floor aligned alpha1/alpha2 helix BB,
    59 contact-MHC SC RMSD, DynamicBind Delta-Pocket RMSD & below-diagonal win rate,
    static vs flipped |Delta chi1|>60deg recovery, canonical gating hotspot breakdown)
  - Cartesian bond-length shrinkage (CA-CB, CB-CG Delta-d) & intrapeptide/inter-chain clashes
  - Automated top induced-fit 3D showcase selector for PyMOL Fig. 4e
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import collections
import csv
import json
import math
import os
import sys
import time
import numpy as np
from scipy.stats import wilcoxon

ROOT = Path(os.environ.get("PRISMMHC_JOINT_ROOT", "."))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dataset_a2 import LockedTestA2Dataset
from path_a_geometry import restype_name_to_atom14_names, restype_order, restype_atom14_mask, resnames, chi_angles_atoms, chi_pi_periodic
from historical_feasibility_preflight import parse_pdb, AA3
from audited_geometry import register
from prismmhc.structure.sidechain_head import _CONSTANTS as SC_CONST

PERM = np.asarray(SC_CONST["perm"], dtype=np.int64)  # [21, 14]
OUT_DIR = ROOT / "eval/nmi_complex_bench_v5"

# 0-based IMGT canonical G-domain indices (1-based: 1..180)
BETA_FLOOR_IDX = np.array(
    list(range(4, 12)) + list(range(21, 29)) + list(range(94, 103)) + list(range(110, 119)),
    dtype=np.int64,
)
ALPHA1_HELIX_IDX = np.arange(49, 85, dtype=np.int64)   # 1-based 50..85
ALPHA2_HELIX_IDX = np.arange(137, 175, dtype=np.int64) # 1-based 138..175
HOTSPOT_POS_1B = {
    "Tyr7": 7, "Glu63": 63, "Arg65": 65, "Lys66": 66, "Thr80": 80,
    "Tyr84": 84, "Tyr99": 99, "Tyr116": 116, "Thr143": 143,
    "Lys146": 146, "Trp147": 147, "Gln155": 155, "Tyr159": 159, "Tyr171": 171,
}


def kabsch(P, Q):
    cP, cQ = P.mean(0), Q.mean(0)
    P0, Q0 = P - cP, Q - cQ
    U, S, Vt = np.linalg.svd(P0.T @ Q0)
    d = np.linalg.det(Vt.T @ U.T)
    D = np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0])
    R = Vt.T @ D @ U.T
    t = cQ - cP @ R.T
    return R, t


def dihedral_rad(p0, p1, p2, p3):
    b0 = p0 - p1
    b1 = p2 - p1
    b2 = p3 - p2
    n1 = np.linalg.norm(b1)
    if n1 < 1e-6:
        return None
    b1u = b1 / n1
    v = b0 - np.dot(b0, b1u) * b1u
    w = b2 - np.dot(b2, b1u) * b1u
    nv, nw = np.linalg.norm(v), np.linalg.norm(w)
    if nv < 1e-6 or nw < 1e-6:
        return None
    return math.atan2(float(np.dot(np.cross(b1u, v), w)), float(np.dot(v, w)))


def chi1_angles_per_res(a14, obs, rt):
    N = len(rt)
    ang = np.full(N, np.nan, dtype=np.float64)
    valid = np.zeros(N, dtype=bool)
    for i in range(N):
        ri = int(rt[i])
        if ri < 0 or ri >= 20:
            continue
        rn = resnames[ri]
        chis = chi_angles_atoms.get(rn, [])
        if not chis or rn == "PRO":
            continue
        names = restype_name_to_atom14_names[rn]
        idx4 = [names.index(a) for a in chis[0]]
        if not all(bool(obs[i, j]) for j in idx4):
            continue
        val = dihedral_rad(*(a14[i, j] for j in idx4))
        if val is not None:
            ang[i] = val
            valid[i] = True
    return ang, valid


def ang_diff_deg(a, b, periodic=False):
    d = abs((a - b + math.pi) % (2.0 * math.pi) - math.pi)
    if periodic:
        d = min(d, abs(math.pi - d))
    return math.degrees(d)


def sym_rmsd(pred, true, obs, rt):
    sq, n = 0.0, 0
    for j in range(len(rt)):
        oj = obs[j]
        if not oj.any():
            continue
        ri = int(rt[j])
        pj = pred[j]
        tj = true[j]
        e1 = float(((pj[oj] - tj[oj]) ** 2).sum())
        if 0 <= ri < 20:
            pm = pj[PERM[ri]]
            e2 = float(((pm[oj] - tj[oj]) ** 2).sum())
            e = min(e1, e2)
        else:
            e = e1
        sq += e
        n += int(oj.sum())
    return math.sqrt(sq / max(1, n))


def parse_struct_file(path):
    p = Path(path)
    if p.suffix.lower() == ".pdb":
        chains, _ = parse_pdb(p)
        return chains
    from Bio.PDB import MMCIFParser
    parser = MMCIFParser(QUIET=True)
    struct = parser.get_structure(p.stem, str(p))
    model = next(struct.get_models())
    chains = {}
    for ch in model:
        res_dict = {}
        for res in ch:
            if res.id[0] != " ":
                continue
            rname = res.get_resname().strip()
            atoms = {}
            for at in res:
                if at.element == "H":
                    continue
                aname = at.get_name().strip()
                if aname not in atoms:
                    atoms[aname] = np.asarray(at.get_coord(), dtype=np.float32)
            if atoms:
                res_dict[(res.id[1], res.id[2])] = {"name": rname, "atoms": atoms}
        if res_dict:
            chains[ch.id] = res_dict
    return chains


def atomize(residues):
    coords = np.zeros((len(residues), 14, 3), np.float32)
    mask = np.zeros((len(residues), 14), bool)
    seq = ""
    for i, res in enumerate(residues.values()):
        seq += AA3.get(res["name"], "X")
        for j, name in enumerate(restype_name_to_atom14_names.get(res["name"], restype_name_to_atom14_names["UNK"])):
            if name and name in res["atoms"]:
                coords[i, j] = res["atoms"][name]
                mask[i, j] = True
    return seq, coords, mask


def _parse_external_worker(args):
    idx, path, peptide, reference = args
    try:
        chains = parse_struct_file(path)
        pep_hits, mhc_hits = [], []
        for cid, rdict in chains.items():
            seq, xyz, msk = atomize(rdict)
            if seq == peptide:
                pep_hits.append((cid, seq, xyz, msk))
            elif len(seq) >= 150:
                try:
                    cx, cm, mapping, ident, canon = register(seq, xyz, msk, reference)
                    if ident >= 0.65 and cm[:, 1].sum() >= 155:
                        mhc_hits.append((ident, int(cm[:, 1].sum()), cid, cx, cm, canon))
                except Exception:
                    pass
        if not pep_hits or not mhc_hits:
            return (idx, False, None)
        mhc_hits.sort(key=lambda x: (x[0], x[1]), reverse=True)
        _, _, _, cx, cm, canon = mhc_hits[0]
        m_cent = cx[cm[:, 1], 1].mean(0)
        best_pep = min(pep_hits, key=lambda ph: float(np.linalg.norm(ph[2][ph[3][:, 1], 1].mean(0) - m_cent)))
        _, _, px, pm = best_pep
        L = len(peptide)
        p15 = np.zeros((15, 14, 3), np.float32)
        pm15 = np.zeros((15, 14), bool)
        p15[:L] = px[:L]
        pm15[:L] = pm[:L]
        return (idx, True, (p15, pm15, cx.astype(np.float32), cm.astype(bool)))
    except Exception:
        return (idx, False, None)


def capri_peptide_dockq(pp_al, pm_al, tp, tm, op, om, prt, mrt):
    """Exact CAPRI-peptide DockQ v2 (Mirabello & Wallner 2024; Lensink et al. 2020)."""
    L = len(prt)
    # 1. Native residue contacts at 4.0 A heavy-atom cutoff (CAPRI-peptide)
    # Also compute 5.0 A standard protein-protein Fnat
    nat4, pred4 = set(), set()
    nat5, pred5 = set(), set()
    p_true_list = [tp[i, op[i]] for i in range(L)]
    p_pred_list = [pp_al[i, op[i]] for i in range(L)]
    m_true_list = [tm[j, om[j]] for j in range(180)]
    m_pred_list = [pm_al[j, om[j]] for j in range(180)]

    # Pre-filter MHC residues within 12 A of peptide CA centroid
    p_cent = tp[op[:, 1], 1].mean(0)
    near_m = [j for j in range(180) if om[j, 1] and np.linalg.norm(tm[j, 1] - p_cent) < 22.0]
    for i in range(L):
        if len(p_true_list[i]) == 0:
            continue
        pt, pp = p_true_list[i], p_pred_list[i]
        for j in near_m:
            if len(m_true_list[j]) == 0:
                continue
            dt = float(np.linalg.norm(pt[:, None, :] - m_true_list[j][None, :, :], axis=-1).min())
            dp = float(np.linalg.norm(pp[:, None, :] - m_pred_list[j][None, :, :], axis=-1).min())
            if dt <= 4.0:
                nat4.add((i, j))
            if dp <= 4.0:
                pred4.add((i, j))
            if dt <= 5.0:
                nat5.add((i, j))
            if dp <= 5.0:
                pred5.add((i, j))

    fnat_pep = len(nat4 & pred4) / max(1, len(nat4))
    fnat_std = len(nat5 & pred5) / max(1, len(nat5))
    fnonnat_pep = len(pred4 - nat4) / max(1, len(pred4))

    # 2. L-RMSD (peptide backbone N,CA,C,O in MHC-aligned frame)
    pbb_mask = op[:, :4]
    lrmsd = math.sqrt(float(((pp_al[:, :4][pbb_mask] - tp[:, :4][pbb_mask]) ** 2).sum(-1).mean()))

    # 3. Interface residues (CB-CB < 8.0 A, CA for GLY) -> iRMSD over backbone N,CA,C,O after optimal interface alignment
    p_cb = np.array([tp[i, 4] if (op[i, 4] and prt[i] != 7) else tp[i, 1] for i in range(L)])
    m_cb = np.array([tm[j, 4] if (om[j, 4] and mrt[j] != 7) else tm[j, 1] for j in range(180)])
    p_ok = op[:, 1]
    m_ok = om[:, 1]
    d_cb = np.linalg.norm(p_cb[:, None, :] - m_cb[None, :, :], axis=-1)
    d_cb[~p_ok, :] = 999.0
    d_cb[:, ~m_ok] = 999.0
    if_p = np.where((d_cb <= 8.0).any(axis=1))[0]
    if_m = np.where((d_cb <= 8.0).any(axis=0))[0]

    pts_t, pts_p = [], []
    for i in if_p:
        for a in range(4):
            if op[i, a]:
                pts_t.append(tp[i, a]); pts_p.append(pp_al[i, a])
    for j in if_m:
        for a in range(4):
            if om[j, a]:
                pts_t.append(tm[j, a]); pts_p.append(pm_al[j, a])
    pts_t = np.asarray(pts_t, dtype=np.float64)
    pts_p = np.asarray(pts_p, dtype=np.float64)
    Ri, ti = kabsch(pts_p, pts_t)
    irmsd = math.sqrt(float(((pts_p @ Ri.T + ti - pts_t) ** 2).sum(-1).mean()))

    # Standard DockQ (d1=1.5, d2=8.5) & DockQ v2 --capri_peptide (d1=1.0, d2=2.0)
    dockq_std = (fnat_std + 1.0 / (1.0 + (irmsd / 1.5) ** 2) + 1.0 / (1.0 + (lrmsd / 8.5) ** 2)) / 3.0
    dockq_pep = (fnat_pep + 1.0 / (1.0 + (irmsd / 1.0) ** 2) + 1.0 / (1.0 + (lrmsd / 2.0) ** 2)) / 3.0

    # Exact CAPRI-peptide discrete tier
    if fnat_pep >= 0.8 and (lrmsd <= 1.0 or irmsd <= 0.5):
        tier = "High"
    elif (0.5 <= fnat_pep < 0.8 and (lrmsd <= 2.0 or irmsd <= 1.0)) or (fnat_pep >= 0.8 and lrmsd > 1.0 and irmsd > 0.5):
        tier = "Medium"
    elif (0.2 <= fnat_pep < 0.5 and (lrmsd <= 4.0 or irmsd <= 2.0)) or (fnat_pep >= 0.5 and lrmsd > 2.0 and irmsd > 1.0):
        tier = "Acceptable"
    else:
        tier = "Incorrect"

    return {
        "fnat_pep": fnat_pep, "fnat_std": fnat_std, "fnonnat_pep": fnonnat_pep,
        "irmsd": irmsd, "lrmsd": lrmsd,
        "dockq_std": dockq_std, "dockq_pep": dockq_pep, "capri_tier": tier,
    }


def interface_lddt(pp, pm, tp, tm, op, om, inclusion_radius=15.0):
    """Superposition-free inter-chain heavy-atom iLDDT (OpenStructure tolerances 0.5, 1, 2, 4 A)."""
    p_t = tp[op]
    p_p = pp[op]
    m_t = tm[om]
    m_p = pm[om]
    if len(p_t) == 0 or len(m_t) == 0:
        return float("nan")
    dt = np.linalg.norm(p_t[:, None, :] - m_t[None, :, :], axis=-1)
    mask = dt < inclusion_radius
    if not mask.any():
        return float("nan")
    dp = np.linalg.norm(p_p[:, None, :] - m_p[None, :, :], axis=-1)
    diff = np.abs(dp[mask] - dt[mask])
    return float(0.25 * ((diff < 0.5).mean() + (diff < 1.0).mean() + (diff < 2.0).mean() + (diff < 4.0).mean()))


def bond_shrinkage_stats(a14, obs, rt):
    """Compute CA-CB (ideal 1.530 A) and CB-CG (ideal 1.525 A for aliphatic/aromatic) deviations."""
    cacb, cbcg = [], []
    for i in range(len(rt)):
        ri = int(rt[i])
        if ri < 0 or ri >= 20 or resnames[ri] == "GLY":
            continue
        if obs[i, 1] and obs[i, 4]:
            d = float(np.linalg.norm(a14[i, 4] - a14[i, 1]))
            cacb.append(d - 1.530)
        # Slot 5 is CG / CG1 / OG / OG1 / SG
        if obs[i, 4] and obs[i, 5] and resnames[ri] not in ("ALA", "GLY", "SER", "THR", "CYS", "VAL", "ILE"):
            d2 = float(np.linalg.norm(a14[i, 5] - a14[i, 4]))
            cbcg.append(d2 - 1.525)
    return cacb, cbcg


def clash_counts(pp, pm, op, om, prt, mrt):
    """Exact intrapeptide non-adjacent & cross-chain peptide-MHC heavy-atom clash counts at 2.0 / 1.8 / 1.6 A."""
    L = len(prt)
    p_pts, p_res = [], []
    for i in range(L):
        for a in range(14):
            if op[i, a]:
                p_pts.append(pp[i, a]); p_res.append(i)
    p_pts = np.asarray(p_pts, dtype=np.float64)
    p_res = np.asarray(p_res, dtype=np.int64)
    m_pts = pm[om].astype(np.float64)

    pep20 = pep16 = 0
    if len(p_pts) > 1:
        dp = np.linalg.norm(p_pts[:, None, :] - p_pts[None, :, :], axis=-1)
        na = np.abs(p_res[:, None] - p_res[None, :]) >= 2
        iu = np.triu(na, k=1)
        pep20 = int((dp[iu] < 2.0).sum())
        pep16 = int((dp[iu] < 1.6).sum())

    if20 = if18 = if16 = 0
    if len(p_pts) > 0 and len(m_pts) > 0:
        di = np.linalg.norm(p_pts[:, None, :] - m_pts[None, :, :], axis=-1)
        if20 = int((di < 2.0).sum())
        if18 = int((di < 1.8).sum())
        if16 = int((di < 1.6).sum())
    return pep20, pep16, if20, if18, if16


def evaluate_model(name, pred_pep_all, pred_mhc_all, valid_complex_mask, ds, cidx, donor_mhc_all, pred_pep_mask=None, pred_mhc_mask=None):
    rows = []
    # For flipped vs static MHC sidechain chi1 accounting & hotspot accounting
    all_cacb, all_cbcg = [], []
    for i, rec in enumerate(ds.records):
        if not valid_complex_mask[i]:
            continue
        L = int(ds.pep_len[i])
        tp = ds.pep_atom14[i, :L].astype(np.float64)
        tm = ds.mhc_atom14[i].astype(np.float64)
        op = ds.pep_obs[i, :L].astype(bool)
        om = ds.mhc_obs[i].astype(bool)
        prt = ds.pep_rt[i, :L].astype(np.int64)
        mrt = ds.mhc_rt[i].astype(np.int64)

        pp = pred_pep_all[i, :L].astype(np.float64)
        pm = pred_mhc_all[i].astype(np.float64)
        dm = donor_mhc_all[i].astype(np.float64)

        if pred_pep_mask is not None:
            op_eff = op & pred_pep_mask[i, :L].astype(bool)
        else:
            op_eff = op & (np.abs(pp).sum(-1) > 1e-4)
        if pred_mhc_mask is not None:
            om_eff = om & pred_mhc_mask[i].astype(bool)
        else:
            om_eff = om & (np.abs(pm).sum(-1) > 1e-4)

        mca_ok = om_eff[:, 1]
        if mca_ok.sum() < 150 or op_eff[:, 1].sum() < L:
            continue

        # 1. Standard 180-aa G-domain CA alignment (for peptide L-RMSD & full 180 BB)
        R, t = kabsch(pm[mca_ok, 1], tm[mca_ok, 1])
        pp_al = pp @ R.T + t
        pm_al = pm @ R.T + t

        # 2. Conserved beta-sheet floor alignment (for true alpha1/alpha2 helix breathing!)
        bf_ok = np.zeros(180, dtype=bool)
        bf_ok[BETA_FLOOR_IDX] = True
        bf_ok &= mca_ok
        R_bf, t_bf = kabsch(pm[bf_ok, 1], tm[bf_ok, 1])
        pm_bf = pm @ R_bf.T + t_bf

        # Peptide metrics
        ca_rmsd = math.sqrt(float(((pp_al[op_eff[:, 1], 1] - tp[op_eff[:, 1], 1]) ** 2).sum(-1).mean()))
        hv_rmsd = sym_rmsd(pp_al, tp, op_eff, prt)

        # MHC backbone metrics
        bb_m = om_eff[:, :4]
        mbb_180 = math.sqrt(float(((pm_al[:, :4][bb_m] - tm[:, :4][bb_m]) ** 2).sum(-1).mean()))
        a1_m = om_eff[ALPHA1_HELIX_IDX, :4]
        a2_m = om_eff[ALPHA2_HELIX_IDX, :4]
        mbb_a1 = math.sqrt(float(((pm_bf[ALPHA1_HELIX_IDX, :4][a1_m] - tm[ALPHA1_HELIX_IDX, :4][a1_m]) ** 2).sum(-1).mean()))
        mbb_a2 = math.sqrt(float(((pm_bf[ALPHA2_HELIX_IDX, :4][a2_m] - tm[ALPHA2_HELIX_IDX, :4][a2_m]) ** 2).sum(-1).mean()))

        # 59 contact-MHC sidechain symmetry-aware RMSD
        om_c_sc = om_eff[cidx].copy()
        om_c_sc[:, :4] = False
        msc_sym = sym_rmsd(pm_al[cidx], tm[cidx], om_c_sc, mrt[cidx])

        # Donor comparison in same frame for induced-fit delta & rotamer flips
        dm_ok = om[:, 1] & (np.abs(dm[:, 1]).sum(-1) > 1e-4)
        Rd, td = kabsch(dm[dm_ok, 1], tm[dm_ok, 1])
        dm_al = dm @ Rd.T + td
        dm_mbb_180 = math.sqrt(float(((dm_al[:, :4][om[:, :4]] - tm[:, :4][om[:, :4]]) ** 2).sum(-1).mean()))
        om_c_sc_d = om[cidx].copy(); om_c_sc_d[:, :4] = False
        om_c_sc_d &= (np.abs(dm[cidx]).sum(-1) > 1e-4)
        dm_msc_sym = sym_rmsd(dm_al[cidx], tm[cidx], om_c_sc_d, mrt[cidx])

        # MHC contact chi1: static vs flipped vs all + hotspots
        t_c1, t_v = chi1_angles_per_res(tm[cidx], om_eff[cidx], mrt[cidx])
        p_c1, p_v = chi1_angles_per_res(pm_al[cidx], om_eff[cidx], mrt[cidx])
        d_c1, d_v = chi1_angles_per_res(dm_al[cidx], om[cidx] & (np.abs(dm[cidx]).sum(-1) > 1e-4), mrt[cidx])

        m_all_ok = m_all_tot = 0
        m_st_ok = m_st_tot = 0
        m_fl_ok = m_fl_tot = 0
        hotspot_hits = {}
        flipped_details = []
        for slot, pos0 in enumerate(cidx):
            if not (t_v[slot] and p_v[slot]):
                continue
            ri = int(mrt[pos0])
            per1 = bool(chi_pi_periodic[ri][0])
            err_p = ang_diff_deg(p_c1[slot], t_c1[slot], per1)
            is_ok = int(err_p <= 20.0)
            m_all_ok += is_ok; m_all_tot += 1
            pos1 = int(pos0) + 1
            if d_v[slot]:
                d_shift = ang_diff_deg(d_c1[slot], t_c1[slot], per1)
                if d_shift <= 40.0:
                    m_st_ok += is_ok; m_st_tot += 1
                elif d_shift > 60.0:
                    m_fl_ok += is_ok; m_fl_tot += 1
                    flipped_details.append({
                        "pos1": pos1, "aa": resnames[ri],
                        "donor_err_deg": round(d_shift, 1), "pred_err_deg": round(err_p, 1),
                        "recovered": bool(is_ok),
                    })
            for hname, hpos in HOTSPOT_POS_1B.items():
                if pos1 == hpos:
                    hotspot_hits[hname] = (is_ok, 1, round(err_p, 1))

        # CAPRI-peptide DockQ v2 & iLDDT
        dq = capri_peptide_dockq(pp_al, pm_al, tp, tm, op_eff, om_eff, prt, mrt)
        ilddt = interface_lddt(pp_al, pm_al, tp, tm, op_eff, om_eff)

        # Clashes & bond shrinkage
        pep20, pep16, if20, if18, if16 = clash_counts(pp_al, pm_al, op_eff, om_eff, prt, mrt)
        cacb, cbcg = bond_shrinkage_stats(pp_al, op_eff, prt)
        all_cacb.extend(cacb); all_cbcg.extend(cbcg)

        rows.append({
            "idx": i, "pdb_id": rec["pdb_id"], "allele": rec["allele"], "peptide": rec["peptide"], "len": L,
            "cohorts": list(rec.get("cohorts", [])),
            "ca": round(ca_rmsd, 4), "hv": round(hv_rmsd, 4),
            "mbb_180": round(mbb_180, 4), "mbb_a1": round(mbb_a1, 4), "mbb_a2": round(mbb_a2, 4),
            "msc_sym": round(msc_sym, 4),
            "donor_mbb_180": round(dm_mbb_180, 4), "donor_msc_sym": round(dm_msc_sym, 4),
            "delta_mbb": round(mbb_180 - dm_mbb_180, 4), "delta_msc": round(msc_sym - dm_msc_sym, 4),
            "m_all_ok": m_all_ok, "m_all_tot": m_all_tot,
            "m_st_ok": m_st_ok, "m_st_tot": m_st_tot,
            "m_fl_ok": m_fl_ok, "m_fl_tot": m_fl_tot,
            "hotspots": hotspot_hits,
            "flipped_details": flipped_details,
            "dockq_pep": round(dq["dockq_pep"], 4), "dockq_std": round(dq["dockq_std"], 4),
            "fnat_pep": round(dq["fnat_pep"], 4), "fnat_std": round(dq["fnat_std"], 4),
            "irmsd": round(dq["irmsd"], 4), "lrmsd": round(dq["lrmsd"], 4),
            "capri_tier": dq["capri_tier"], "ilddt": round(ilddt, 4),
            "pep20": pep20, "pep16": pep16, "if20": if20, "if18": if18, "if16": if16,
        })

    shrink = {
        "n_cacb": len(all_cacb),
        "cacb_mean_err_A": round(float(np.mean(all_cacb)), 5) if all_cacb else None,
        "cacb_med_err_A": round(float(np.median(all_cacb)), 5) if all_cacb else None,
        "cacb_pct_shrunk_lt_m005": round(float(100.0 * np.mean(np.array(all_cacb) < -0.05)), 2) if all_cacb else None,
        "n_cbcg": len(all_cbcg),
        "cbcg_mean_err_A": round(float(np.mean(all_cbcg)), 5) if all_cbcg else None,
        "cbcg_pct_shrunk_lt_m005": round(float(100.0 * np.mean(np.array(all_cbcg) < -0.05)), 2) if all_cbcg else None,
    }
    return rows, shrink


def summarize_cohort(rows):
    if not rows:
        return None
    n = len(rows)
    tiers = collections.Counter(r["capri_tier"] for r in rows)
    m_all_tot = sum(r["m_all_tot"] for r in rows)
    m_st_tot = sum(r["m_st_tot"] for r in rows)
    m_fl_tot = sum(r["m_fl_tot"] for r in rows)
    dmbb = np.array([r["delta_mbb"] for r in rows])
    dmsc = np.array([r["delta_msc"] for r in rows])
    try:
        p_mbb = float(wilcoxon(dmbb).pvalue) if np.any(dmbb != 0) else 1.0
    except Exception:
        p_mbb = 1.0
    try:
        p_msc = float(wilcoxon(dmsc).pvalue) if np.any(dmsc != 0) else 1.0
    except Exception:
        p_msc = 1.0
    # Hotspot aggregate
    hs_ok, hs_tot = collections.Counter(), collections.Counter()
    for r in rows:
        for hn, (ok, tot, _) in r["hotspots"].items():
            hs_ok[hn] += ok; hs_tot[hn] += tot
    hs_acc = {hn: round(100.0 * hs_ok[hn] / hs_tot[hn], 1) for hn in sorted(hs_tot) if hs_tot[hn] >= 5}

    return {
        "n": n,
        "ca_med": round(float(np.median([r["ca"] for r in rows])), 4),
        "hv_med": round(float(np.median([r["hv"] for r in rows])), 4),
        "hv_mean": round(float(np.mean([r["hv"] for r in rows])), 4),
        "dockq_pep_mean": round(float(np.mean([r["dockq_pep"] for r in rows])), 4),
        "dockq_pep_med": round(float(np.median([r["dockq_pep"] for r in rows])), 4),
        "dockq_std_mean": round(float(np.mean([r["dockq_std"] for r in rows])), 4),
        "fnat_pep_mean": round(float(np.mean([r["fnat_pep"] for r in rows])), 4),
        "irmsd_med": round(float(np.median([r["irmsd"] for r in rows])), 4),
        "lrmsd_med": round(float(np.median([r["lrmsd"] for r in rows])), 4),
        "ilddt_mean": round(float(np.nanmean([r["ilddt"] for r in rows])), 4),
        "ilddt_med": round(float(np.nanmedian([r["ilddt"] for r in rows])), 4),
        "capri_pct": {k: round(100.0 * tiers[k] / n, 1) for k in ("High", "Medium", "Acceptable", "Incorrect")},
        "mbb_180_med": round(float(np.median([r["mbb_180"] for r in rows])), 4),
        "mbb_a1_med": round(float(np.median([r["mbb_a1"] for r in rows])), 4),
        "mbb_a2_med": round(float(np.median([r["mbb_a2"] for r in rows])), 4),
        "msc_sym_med": round(float(np.median([r["msc_sym"] for r in rows])), 4),
        "delta_mbb_med": round(float(np.median(dmbb)), 4),
        "mbb_win_pct_vs_donor": round(float(100.0 * (dmbb < 0).mean()), 1),
        "mbb_wilcoxon_p_vs_donor": p_mbb,
        "delta_msc_med": round(float(np.median(dmsc)), 4),
        "msc_win_pct_vs_donor": round(float(100.0 * (dmsc < 0).mean()), 1),
        "msc_wilcoxon_p_vs_donor": p_msc,
        "mhc_chi1_all_pct": round(100.0 * sum(r["m_all_ok"] for r in rows) / max(1, m_all_tot), 2),
        "mhc_chi1_static_pct": round(100.0 * sum(r["m_st_ok"] for r in rows) / max(1, m_st_tot), 2),
        "mhc_chi1_flipped_pct": round(100.0 * sum(r["m_fl_ok"] for r in rows) / max(1, m_fl_tot), 2),
        "mhc_flipped_n_res": m_fl_tot,
        "hotspots_chi1_pct": hs_acc,
        "pep_clash20_mean": round(float(np.mean([r["pep20"] for r in rows])), 3),
        "pep_clash16_mean": round(float(np.mean([r["pep16"] for r in rows])), 3),
        "iface_clash20_mean": round(float(np.mean([r["if20"] for r in rows])), 3),
        "iface_clash18_mean": round(float(np.mean([r["if18"] for r in rows])), 3),
        "iface_clash16_mean": round(float(np.mean([r["if16"] for r in rows])), 3),
    }


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ds = LockedTestA2Dataset(ROOT)
    N = len(ds.records)
    ret65 = set(json.loads((ROOT / "code/retained65_pdbs.json").read_text()))
    clean79 = set(json.loads((ROOT / "code/clean79_pdbs.json").read_text()))
    status = json.loads((ROOT / "data/prepared/STATUS.json").read_text())
    reference = status["reference_sequence"]
    import torch
    cidx = list(torch.load(ROOT / "runs/stage2_v3_ar_s16_all/best_stage2_ar.pt", map_location="cpu", weights_only=False)["contact_idx"])
    donor_mhc_all = np.asarray(ds.donor_atom14[ds.donor_idx], dtype=np.float32)

    # Index external baseline files for all 179 complexes
    ext_paths = collections.defaultdict(dict)
    # 1. From official prolif prediction_manifest.csv
    pman = Path(os.environ.get("PRISMMHC_BASELINES_MANIFEST", "baselines/prediction_manifest.csv"))
    if pman.exists():
        with open(pman) as f:
            for r in csv.DictReader(f):
                if r.get("sample_id") == "selected" and Path(r["path"]).exists():
                    ext_paths[r["method"]][r["pdb_id"].upper()] = r["path"]

    # 2. Fill ALL AF3 (all 179/179!)
    for root in [
        str(Path(os.environ.get("PRISMMHC_BASELINES_ROOT", "baselines")) / "af3_recent/outputs"),
        str(Path(os.environ.get("PRISMMHC_BASELINES_ROOT", "baselines")) / "af3_v3nat/outputs"),
        str(Path(os.environ.get("PRISMMHC_BASELINES_ROOT", "baselines")) / "af3_holdout/outputs"),
        str(Path(os.environ.get("PRISMMHC_BASELINES_ROOT", "baselines")) / "af3_nfb/outputs"),
        str(Path(os.environ.get("PRISMMHC_BASELINES_ROOT", "baselines")) / "af3_8xke"),
    ]:
        rp = Path(root)
        if not rp.exists(): continue
        for p in rp.rglob("*_model.cif"):
            pid = p.stem.replace("_model", "").upper()
            if pid not in ext_paths["af3"]:
                ext_paths["af3"][pid] = str(p)

    # 3. Fill remaining mhcfine, tfold, af2ft, pandora from path_a dirs
    for p in Path(os.environ.get("PRISMMHC_BASELINES_ROOT", "baselines")) / "mhcfine_v3nat/predictions".glob("*.pdb"):
        pid = p.stem.upper()
        if pid not in ext_paths["mhcfine"]:
            ext_paths["mhcfine"][pid] = str(p)
    for p in Path(os.environ.get("PRISMMHC_BASELINES_ROOT", "baselines")) / "tfold_v3nat/predictions".glob("*_pMHC.pdb"):
        pid = p.stem.replace("_pMHC", "").upper()
        if pid not in ext_paths["tfold"]:
            ext_paths["tfold"][pid] = str(p)
    for p in Path(os.environ.get("PRISMMHC_BASELINES_ROOT", "baselines")) / "motmaen_v3nat".rglob("*.pdb"):
        parts = p.stem.split("_")
        for tok in parts:
            if len(tok) == 4 and tok[0].isdigit() and tok.isalnum():
                pid = tok.upper()
                if pid not in ext_paths["af2ft"]:
                    ext_paths["af2ft"][pid] = str(p)
                break
    for p in Path(os.environ.get("PRISMMHC_BASELINES_ROOT", "baselines")) / "pandora_bench/work".rglob("*.B99990001.pdb"):
        pid = p.name.split(".")[0].upper()
        if pid not in ext_paths["pandora"]:
            ext_paths["pandora"][pid] = str(p)

    print("Indexed external 3D structures:", {m: len(v) for m, v in sorted(ext_paths.items())}, flush=True)

    # Parse all external models in parallel with 12 workers and save compact npz cache for ProLIF reuse!
    ext_parsed = {}
    for m in ("af3", "mhcfine", "tfold", "pandora", "af2ft"):
        tasks = []
        for i, rec in enumerate(ds.records):
            pid = rec["pdb_id"].upper()
            if pid in ext_paths[m]:
                tasks.append((i, ext_paths[m][pid], rec["peptide"], reference))
        pa = np.zeros((N, 15, 14, 3), np.float32)
        pm = np.zeros((N, 15, 14), bool)
        ma = np.zeros((N, 180, 14, 3), np.float32)
        mm = np.zeros((N, 180, 14), bool)
        vok = np.zeros(N, bool)
        with ProcessPoolExecutor(max_workers=12) as ex:
            for idx, ok, payload in ex.map(_parse_external_worker, tasks):
                if ok:
                    pa[idx], pm[idx], ma[idx], mm[idx] = payload
                    vok[idx] = True
        ext_parsed[m] = (pa, pm, ma, mm, vok)
        np.savez_compressed(OUT_DIR / f"parsed_{m}.npz", pep_atom14=pa, pep_mask=pm, mhc_atom14=ma, mhc_mask=mm, valid=vok)
        print(f"  Parsed {m:8s}: {int(vok.sum())}/{len(tasks)} complexes OK ({time.time()-t0:.1f}s)", flush=True)

    # Assemble all models to evaluate
    models = {}
    v5_npz = np.load(ROOT / "eval/stage3_v5_final/predictions.npz")
    models["donor_fixed_v5pep"] = (v5_npz["pep_atom14"], donor_mhc_all, np.ones(N, bool), None, None)
    for tag, rel in [
        ("stage1", "eval/stage1_warmstart_s2026_best_ema/predictions.npz"),
        ("stage15", "eval/stage15_best_ema/predictions.npz"),
        ("stage2", "eval/stage2_best/predictions.npz"),
        ("v2_final", "eval/stage3_v2_best/predictions.npz"),
        ("v5_final", "eval/stage3_v5_final/predictions.npz"),
    ]:
        p = ROOT / rel
        if p.exists():
            z = np.load(p)
            models[tag] = (z["pep_atom14"], z["mhc_atom14"], np.ones(N, bool), None, None)
    for m, (pa, pm, ma, mm, vok) in ext_parsed.items():
        models[m] = (pa, ma, vok, pm, mm)

    all_summaries = {}
    all_shrink = {}
    v5_rows_by_pdb = {}
    af3_rows_by_pdb = {}
    for mname, (pa, ma, vok, pm, mm) in models.items():
        rows, shrink = evaluate_model(mname, pa, ma, vok, ds, cidx, donor_mhc_all, pm, mm)
        all_shrink[mname] = shrink
        (OUT_DIR / f"per_complex_{mname}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        cohorts = {
            "all179": rows,
            "heldout_165": [r for r in rows if "held_out" in r["cohorts"] and r["pdb_id"] not in ("8ESA", "8ESB")],
            "clean79": [r for r in rows if r["pdb_id"] in clean79],
            "retained_65": [r for r in rows if r["pdb_id"] in ret65],
            "post2021_37": [r for r in rows if "post_af3" in r["cohorts"] and r["pdb_id"] not in ("8ESA", "8ESB")],
        }
        all_summaries[mname] = {ck: summarize_cohort(cr) for ck, cr in cohorts.items()}
        if mname == "v5_final":
            v5_rows_by_pdb = {r["pdb_id"]: r for r in rows}
        elif mname == "af3":
            af3_rows_by_pdb = {r["pdb_id"]: r for r in rows}

    # Compute paired v5 vs AF3 significance on DockQ_pep, iLDDT, mbb_180, msc_sym, iface_clash20!
    paired_v5_af3 = {}
    for cname, filt in [
        ("post2021_37", lambda r: "post_af3" in r["cohorts"] and r["pdb_id"] not in ("8ESA", "8ESB")),
        ("heldout_165", lambda r: "held_out" in r["cohorts"] and r["pdb_id"] not in ("8ESA", "8ESB")),
        ("clean79", lambda r: r["pdb_id"] in clean79),
        ("retained_65", lambda r: r["pdb_id"] in ret65),
    ]:
        common = [pid for pid, r in v5_rows_by_pdb.items() if filt(r) and pid in af3_rows_by_pdb]
        res = {"n": len(common)}
        for k in ("dockq_pep", "ilddt", "irmsd", "mbb_180", "mbb_a1", "mbb_a2", "msc_sym", "if20"):
            a = np.array([v5_rows_by_pdb[pid][k] for pid in common], dtype=np.float64)
            b = np.array([af3_rows_by_pdb[pid][k] for pid in common], dtype=np.float64)
            diff = a - b
            try:
                pv = float(wilcoxon(diff).pvalue) if np.any(diff != 0) else 1.0
            except Exception:
                pv = 1.0
            res[k] = {
                "v5_med": round(float(np.median(a)), 4), "af3_med": round(float(np.median(b)), 4),
                "v5_mean": round(float(np.mean(a)), 4), "af3_mean": round(float(np.mean(b)), 4),
                "diff_med": round(float(np.median(diff)), 4), "wilcoxon_p": round(pv, 5),
            }
        paired_v5_af3[cname] = res

    # Rank best induced-fit 3D showcase cases in post2021_37 & retained_65!
    def rank_cases(filt):
        cands = []
        for pid, r in v5_rows_by_pdb.items():
            if not filt(r):
                continue
            flips = [x for x in r["flipped_details"] if x["recovered"]]
            n_fl = len(flips)
            if n_fl == 0 and r["delta_mbb"] > -0.15:
                continue
            af = af3_rows_by_pdb.get(pid)
            score = 2.0 * n_fl - 3.0 * r["delta_mbb"] - 2.0 * r["delta_msc"] - 0.8 * r["hv"] - 0.3 * r["if20"]
            if af is not None:
                score += 0.5 * (af["hv"] - r["hv"])
            cands.append({
                "pdb_id": pid, "allele": r["allele"], "peptide": r["peptide"], "len": r["len"],
                "score": round(score, 3),
                "v5_ca": r["ca"], "v5_hv": r["hv"], "v5_dockq_pep": r["dockq_pep"], "v5_if20": r["if20"],
                "af3_ca": af["ca"] if af else None, "af3_hv": af["hv"] if af else None, "af3_mbb": af["mbb_180"] if af else None,
                "donor_mbb": r["donor_mbb_180"], "v5_mbb": r["mbb_180"], "delta_mbb": r["delta_mbb"],
                "donor_msc": r["donor_msc_sym"], "v5_msc": r["msc_sym"], "delta_msc": r["delta_msc"],
                "n_flipped_recovered": n_fl, "flipped_recovered": flips,
            })
        cands.sort(key=lambda x: x["score"], reverse=True)
        return cands[:8]

    top_cases = {
        "post2021_37": rank_cases(lambda r: "post_af3" in r["cohorts"] and r["pdb_id"] not in ("8ESA", "8ESB")),
        "retained_65": rank_cases(lambda r: r["pdb_id"] in ret65),
    }

    report = {
        "elapsed_seconds": round(time.time() - t0, 2),
        "summaries": all_summaries,
        "bond_shrinkage": all_shrink,
        "paired_v5_vs_af3": paired_v5_af3,
        "top_induced_fit_cases": top_cases,
    }
    (OUT_DIR / "COMPLEX_BENCH_REPORT.json").write_text(json.dumps(report, indent=2))
    print(f"\nCOMPLEX_BENCH_COMPLETE elapsed={time.time()-t0:.1f}s -> {OUT_DIR / 'COMPLEX_BENCH_REPORT.json'}", flush=True)

    # Compact console summary table for post2021_37 and heldout_165
    for grp in ("post2021_37", "heldout_165", "retained_65"):
        print(f"\n=== [{grp}] ===")
        for m in ("donor_fixed_v5pep", "stage1", "stage15", "stage2", "v2_final", "v5_final", "af3", "mhcfine", "tfold", "pandora", "af2ft"):
            s = all_summaries.get(m, {}).get(grp)
            if not s: continue
            cp = s["capri_pct"]
            print("  %-18s (n=%3d) | DQp=%.3f (H=%.0f%% M=%.0f%%) iRMSD=%.2f iLDDT=%.3f | mBB=%.3f(w=%.0f%%) a1=%.3f a2=%.3f mSC=%.3f | mC1=%.1f%%(st=%.1f%% fl=%.1f%%[%d]) | clP=%.2f clI20=%.2f clI16=%.2f" % (
                m, s["n"], s["dockq_pep_mean"], cp["High"], cp["Medium"], s["irmsd_med"], s["ilddt_mean"],
                s["mbb_180_med"], s["mbb_win_pct_vs_donor"], s["mbb_a1_med"], s["mbb_a2_med"], s["msc_sym_med"],
                s["mhc_chi1_all_pct"], s["mhc_chi1_static_pct"], s["mhc_chi1_flipped_pct"], s["mhc_flipped_n_res"],
                s["pep_clash20_mean"], s["iface_clash20_mean"], s["iface_clash16_mean"],
            ))
    print("\n=== BOND SHRINKAGE (CA-CB / CB-CG) ===")
    for m in ("stage1", "stage15", "stage2", "v2_final", "v5_final", "af3"):
        print(f"  {m:10s}: {all_shrink.get(m)}")
    print("\n=== TOP 5 INDUCED-FIT 3D CASES (post2021_37) ===")
    for c in top_cases["post2021_37"][:5]:
        print(" ", json.dumps(c))


if __name__ == "__main__":
    main()
