import os
"""Head-to-head Geometry & Crystal Accuracy & D116H-Arg9 Switch across ALL 6 models."""
import json, math, sys
from pathlib import Path
import numpy as np

OUT = Path(os.environ.get("PRISMMHC_AS43_OUT", Path.cwd() / "as43_b2709_out"))
sys.path.insert(0, str(OUT))
from compare_6models_common import load_structure_atom14, discover_model_paths, A14, resnames, SYM_SWAPS

PEPS = {"YEIH": "LRVMMLAPF", "PRPF3": "TRLALIAPK", "RNASEH2B": "GQVMVVAPR"}
CHI_ATOMS = {
    "ARG": [("N","CA","CB","CG"), ("CA","CB","CG","CD"), ("CB","CG","CD","NE"), ("CG","CD","NE","CZ")],
    "LYS": [("N","CA","CB","CG"), ("CA","CB","CG","CD"), ("CB","CG","CD","CE"), ("CG","CD","CE","NZ")],
    "PHE": [("N","CA","CB","CG"), ("CA","CB","CG","CD1")],
    "ASP": [("N","CA","CB","CG"), ("CA","CB","CG","OD1")],
    "HIS": [("N","CA","CB","CG"), ("CA","CB","CG","ND1")],
}

def kabsch(P, Q):
    cP, cQ = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - cP).T @ (Q - cQ))
    d = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0]) @ U.T
    return R, cP, cQ

def tf(X, R, cP, cQ):
    return (X - cP) @ R.T + cQ

def sym_sq(p, q, obs, rti):
    rn = resnames[int(rti)]
    imap = {an: j for j, an in enumerate(A14[rn]) if an}
    e0 = float(((p[obs] - q[obs]) ** 2).sum())
    if rn not in SYM_SWAPS:
        return e0, int(obs.sum())
    ps = p.copy()
    for a, b in SYM_SWAPS[rn]:
        if a in imap and b in imap:
            ps[imap[a]], ps[imap[b]] = p[imap[b]].copy(), p[imap[a]].copy()
    return min(e0, float(((ps[obs] - q[obs]) ** 2).sum())), int(obs.sum())

def heavy_rmsd(p, q, obs, rt):
    sq = n = 0
    for i in range(len(rt)):
        e, k = sym_sq(p[i], q[i], obs[i], rt[i])
        sq += e; n += k
    return math.sqrt(sq / max(n, 1))

def res_sc_rmsd(pi, qi, oi, rti):
    m = oi.copy(); m[:4] = False
    e, k = sym_sq(pi, qi, m, rti)
    return math.sqrt(e / max(k, 1))

def count_iface_clashes(p_xyz, p_obs, m_xyz, m_obs, thr=2.0):
    pp = p_xyz[p_obs]
    mp = m_xyz[m_obs]
    d = np.linalg.norm(pp[:, None, :] - mp[None, :, :], axis=-1)
    return int((d < thr).sum()), float(d.min())

def min_pair_dist(p_i, po_i, prt_i, m_j, mo_j, mrt_j, sc_only_p=True):
    pm = po_i.copy()
    if sc_only_p: pm[:4] = False
    mm = mo_j.copy()
    pi = np.flatnonzero(pm); mi = np.flatnonzero(mm)
    d = np.linalg.norm(p_i[pi, None, :] - m_j[None, mi, :], axis=-1)
    k = int(np.argmin(d)); a, b = divmod(k, len(mi))
    return float(d[a, b]), A14[resnames[int(prt_i)]][pi[a]], A14[resnames[int(mrt_j)]][mi[b]]

def polar_dist_116(p9, po9, prt9, m116, mo116, mrt116):
    rnp, rnm = resnames[int(prt9)], resnames[int(mrt116)]
    mp = {an: j for j, an in enumerate(A14[rnp]) if an}
    mm = {an: j for j, an in enumerate(A14[rnm]) if an}
    pa = ("NE","NH1","NH2") if rnp == "ARG" else (("NZ",) if rnp == "LYS" else ())
    ma = ("OD1","OD2") if rnm == "ASP" else (("ND1","NE2") if rnm == "HIS" else ())
    ds = [float(np.linalg.norm(p9[mp[a]] - m116[mm[b]])) for a in pa for b in ma if a in mp and b in mm and po9[mp[a]] and mo116[mm[b]]]
    return min(ds) if ds else None

def main():
    models = discover_model_paths()
    print("Discovered models:", list(models.keys()))
    crys = {
        "8CX4_YEIH": load_structure_atom14(Path(os.environ.get("PRISMMHC_PDB_DIR", Path.cwd() / "crystals")) / "8CX4.pdb", PEPS["YEIH"]),
        "7N2Q_YEIH": load_structure_atom14(OUT / "crystals/YEIH_ternary_aligned.pdb", PEPS["YEIH"]),
        "7N2R_PRPF3": load_structure_atom14(OUT / "crystals/PRPF3_ternary_aligned.pdb", PEPS["PRPF3"]),
        "7N2P_RNASEH2B": load_structure_atom14(OUT / "crystals/RNASEH2B_ternary_aligned.pdb", PEPS["RNASEH2B"]),
    }

    loaded = {}
    for mname, d in models.items():
        loaded[mname] = {}
        for cid, path in d.items():
            gene = cid.split("_")[1]
            loaded[mname][cid] = load_structure_atom14(path, PEPS[gene])

    print("\n=== 1. CRYSTAL ACCURACY ON HLA-B*27:05 (Aligned on common MHC CA 1-179) ===")
    for cr_key, cid in [("7N2P_RNASEH2B", "B2705_RNASEH2B"), ("7N2R_PRPF3", "B2705_PRPF3"), ("8CX4_YEIH", "B2705_YEIH"), ("7N2Q_YEIH", "B2705_YEIH")]:
        cm, cmo, cmrt, cp, cpo, cprt = crys[cr_key]
        print(f"\n--- {cr_key} ({cid}) ---")
        for mname in loaded:
            if mname == "PrismMHC-AA(x05)": continue
            pm, pmo, pmrt, pp, ppo, pprt = loaded[mname][cid]
            ok = pmo[:, 1] & cmo[:, 1]
            R, cP, cQ = kabsch(pm[ok, 1], cm[ok, 1])
            pm_a, pp_a = tf(pm, R, cP, cQ), tf(pp, R, cP, cQ)
            ca = math.sqrt(((pp_a[:, 1] - cp[:, 1]) ** 2).sum(-1).mean())
            hv = heavy_rmsd(pp_a, cp, ppo & cpo, cprt)
            p9sc = res_sc_rmsd(pp_a[8], cp[8], ppo[8] & cpo[8], cprt[8])
            d116sc = res_sc_rmsd(pm_a[113], cm[113], pmo[113] & cmo[113], cmrt[113])
            mbb = math.sqrt(((pm_a[ok, 1] - cm[ok, 1]) ** 2).sum(-1).mean())
            cl20, dmin = count_iface_clashes(pp, ppo, pm, pmo)
            print(f"  {mname:15s} | CA={ca:.3f}A | Heavy={hv:.3f}A | P9_SC={p9sc:.3f}A | D116_SC={d116sc:.3f}A | MHC_BB={mbb:.3f}A | clashes<2A={cl20} (dmin={dmin:.2f}A)")

    print("\n=== 2. PAIRED HLA-B*27:05 vs HLA-B*27:09 STRUCTURAL SHIFT & F-POCKET D116H GEOMETRY ===")
    for gene in ("RNASEH2B", "PRPF3", "YEIH"):
        print(f"\n--- {gene} (P9={PEPS[gene][-1]}) ---")
        for mname in loaded:
            m5, mo5, mrt5, p5, po5, prt5 = loaded[mname][f"B2705_{gene}"]
            m9, mo9, mrt9, p9, po9, prt9 = loaded[mname][f"B2709_{gene}"]
            assert resnames[int(mrt5[113])] == "ASP" and resnames[int(mrt9[113])] == "HIS", f"{mname} {gene} pos116 mismatch!"
            ok = mo5[:, 1] & mo9[:, 1]
            R, cP, cQ = kabsch(m9[ok, 1], m5[ok, 1])
            m9_a, p9_a = tf(m9, R, cP, cQ), tf(p9, R, cP, cQ)
            dca = math.sqrt(((p9_a[:, 1] - p5[:, 1]) ** 2).sum(-1).mean())
            dhv = heavy_rmsd(p9_a, p5, po5 & po9, prt5)
            dp9sc = res_sc_rmsd(p9_a[8], p5[8], po5[8] & po9[8], prt5[8])
            dp9ca = float(np.linalg.norm(p9_a[8, 1] - p5[8, 1]))
            per_ca = [round(float(np.linalg.norm(p9_a[i, 1] - p5[i, 1])), 2) for i in range(9)]
            d116_5, a5p, a5m = min_pair_dist(p5[8], po5[8], prt5[8], m5[113], mo5[113], mrt5[113])
            d116_9, a9p, a9m = min_pair_dist(p9[8], po9[8], prt9[8], m9[113], mo9[113], mrt9[113])
            pol5 = polar_dist_116(p5[8], po5[8], prt5[8], m5[113], mo5[113], mrt5[113])
            pol9 = polar_dist_116(p9[8], po9[8], prt9[8], m9[113], mo9[113], mrt9[113])
            cl5, _ = count_iface_clashes(p5, po5, m5, mo5)
            cl9, dmin9 = count_iface_clashes(p9, po9, m9, mo9)
            pol_s = f"pol={pol5:.2f}->{pol9:.2f}A" if (pol5 and pol9) else "pol=-"
            print(f"  {mname:17s} | dCA={dca:.3f}A dHv={dhv:.3f}A dP9_SC={dp9sc:.3f}A dP9_CA={dp9ca:.3f}A | min(P9-116)={d116_5:.2f}({a5p}-{a5m})->{d116_9:.2f}({a9p}-{a9m}) | {pol_s} | clash09={cl9}(min={dmin9:.2f}A) | perCA={per_ca}")

if __name__ == "__main__":
    main()
