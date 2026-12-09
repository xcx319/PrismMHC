import os
"""Exact directional ProLIF 2.2.2 benchmark with physiological pH 7.4 protonation
and addResidueInfo=True so RDKit hydrogens retain residue ownership in ProLIF."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import collections, json, os, sys, time, warnings
import numpy as np

warnings.filterwarnings("ignore")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

ROOT = Path(os.environ.get("PRISMMHC_JOINT_ROOT", "."))
BENCH_DIR = ROOT / "eval/nmi_complex_bench_v5"
OUT_DIR = BENCH_DIR / "prolif"
sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor"))
from path_a_geometry import restype_name_to_atom14_names as A14, resnames

from rdkit import Chem, RDLogger
import prolif as plf
RDLogger.DisableLog("rdApp.*")

AA3_LIST = [resnames[i] for i in range(20)]
BACKBONE_ATOMS = {"N", "CA", "C", "O", "OXT"}
PROLIF_KINDS = ["HBDonor", "HBAcceptor", "Anionic", "Cationic", "PiStacking", "Hydrophobic"]


def coords_to_pdb_str(xyz, obs, rt, chain_id="A", add_oxt=False):
    lines = []
    atom_id = 1
    N = len(rt)
    for i in range(N):
        ri = int(rt[i])
        if ri < 0 or ri >= 20: continue
        rn = AA3_LIST[ri]
        res_atoms = {}
        for j, an in enumerate(A14[rn]):
            if an and obs[i, j]:
                c = xyz[i, j]
                if np.isfinite(c).all() and np.abs(c).sum() > 1e-4:
                    res_atoms[an] = c
        if "CA" not in res_atoms: continue
        if add_oxt and i == N - 1 and {"CA", "C", "O"}.issubset(res_atoms):
            u = res_atoms["CA"] - res_atoms["C"]
            nu = float(np.linalg.norm(u))
            if nu > 1e-5:
                u = u / nu; v = res_atoms["O"] - res_atoms["C"]
                res_atoms["OXT"] = res_atoms["C"] + 2.0 * float(np.dot(v, u)) * u - v
        for an, c in res_atoms.items():
            elem = an[0] if an[0] in ("C", "N", "O", "S") else "C"
            an_fmt = f" {an:<3s}" if len(an) < 4 else f"{an:<4s}"
            lines.append(f"ATOM  {atom_id:5d} {an_fmt} {rn:3s} {chain_id:1s}{i+1:4d}    {float(c[0]):8.3f}{float(c[1]):8.3f}{float(c[2]):8.3f}  1.00  0.00          {elem:>2s}")
            atom_id += 1
    lines.append("END")
    return "\n".join(lines) + "\n"


def apply_ph74_charges(mol, protonate_nterm=False):
    rw = Chem.RWMol(mol)
    for at in rw.GetAtoms():
        info = at.GetPDBResidueInfo()
        if info is None: continue
        rn = info.GetResidueName().strip()
        an = info.GetName().strip()
        rnum = info.GetResidueNumber()
        if rn == "ASP" and an in ("OD1", "OD2"):
            if all(b.GetBondType() == Chem.BondType.SINGLE for b in at.GetBonds()):
                at.SetFormalCharge(-1)
        elif rn == "GLU" and an in ("OE1", "OE2"):
            if all(b.GetBondType() == Chem.BondType.SINGLE for b in at.GetBonds()):
                at.SetFormalCharge(-1)
        elif rn == "LYS" and an == "NZ":
            at.SetFormalCharge(1)
        elif rn == "ARG" and an in ("NH1", "NH2"):
            if any(b.GetBondType() == Chem.BondType.DOUBLE for b in at.GetBonds()):
                at.SetFormalCharge(1)
        elif an == "OXT":
            if all(b.GetBondType() == Chem.BondType.SINGLE for b in at.GetBonds()):
                at.SetFormalCharge(-1)
        elif protonate_nterm and rnum == 1 and an == "N":
            if at.GetDegree() <= 2:
                at.SetFormalCharge(1)
    out = rw.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        Chem.SanitizeMol(out, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
    return out


def extract_prolif_sets(pep_xyz, pep_obs, pep_rt, mhc_xyz, mhc_obs, mhc_rt):
    L = len(pep_rt)
    p_pdb = coords_to_pdb_str(pep_xyz[:L], pep_obs[:L], pep_rt[:L], chain_id="P", add_oxt=True)
    m_pdb = coords_to_pdb_str(mhc_xyz, mhc_obs, mhc_rt, chain_id="M", add_oxt=False)
    p_rd = Chem.MolFromPDBBlock(p_pdb, sanitize=True, removeHs=False)
    m_rd = Chem.MolFromPDBBlock(m_pdb, sanitize=True, removeHs=False)
    if p_rd is None or m_rd is None:
        p_rd = Chem.MolFromPDBBlock(p_pdb, sanitize=False, removeHs=False)
        m_rd = Chem.MolFromPDBBlock(m_pdb, sanitize=False, removeHs=False)
        if p_rd is None or m_rd is None: return None
        Chem.SanitizeMol(p_rd, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        Chem.SanitizeMol(m_rd, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
    p_rd = apply_ph74_charges(p_rd, protonate_nterm=True)
    m_rd = apply_ph74_charges(m_rd, protonate_nterm=False)
    p_rd = Chem.AddHs(p_rd, addCoords=True, addResidueInfo=True)
    m_rd = Chem.AddHs(m_rd, addCoords=True, addResidueInfo=True)
    pmol = plf.Molecule.from_rdkit(p_rd)
    mmol = plf.Molecule.from_rdkit(m_rd)
    fp = plf.Fingerprint(PROLIF_KINDS, count=True, vicinity_cutoff=10.0)
    fp.run_from_iterable([pmol], mmol, progress=False, n_jobs=1)
    ifp = fp.ifp[0] if fp.ifp else {}

    p_anames = {}
    for at in p_rd.GetAtoms():
        info = at.GetPDBResidueInfo()
        if info is not None:
            p_anames[at.GetIdx()] = info.GetName().strip()

    sets = {k: set() for k in ("hbond_all", "hbond_bb", "hbond_sc", "ionic", "pistack", "hydrophobic", "directional_union", "specific_union", "heavy_45")}
    for (pres, mres), idict in ifp.items():
        pair = (int(pres.number) - 1, int(mres.number) - 1)
        for kind, entries in idict.items():
            if not entries: continue
            if kind in ("HBDonor", "HBAcceptor"):
                sets["hbond_all"].add(pair); sets["directional_union"].add(pair); sets["specific_union"].add(pair)
                is_bb = is_sc = False
                for ent in entries:
                    for idx_a in ent.get("parent_indices", {}).get("ligand", ()):
                        an = p_anames.get(int(idx_a), "")
                        if an in BACKBONE_ATOMS: is_bb = True
                        elif an and not an.startswith("H"): is_sc = True
                if is_bb: sets["hbond_bb"].add(pair)
                if is_sc: sets["hbond_sc"].add(pair)
                if not is_bb and not is_sc: sets["hbond_bb"].add(pair)
            elif kind in ("Anionic", "Cationic"):
                sets["ionic"].add(pair); sets["directional_union"].add(pair); sets["specific_union"].add(pair)
            elif kind == "PiStacking":
                sets["pistack"].add(pair); sets["directional_union"].add(pair); sets["specific_union"].add(pair)
            elif kind == "Hydrophobic":
                sets["hydrophobic"].add(pair); sets["specific_union"].add(pair)

    for i in range(L):
        pi_pts = pep_xyz[i, pep_obs[i]]
        if len(pi_pts) == 0: continue
        for j in range(180):
            if not mhc_obs[j].any(): continue
            mj_pts = mhc_xyz[j, mhc_obs[j]]
            if float(np.linalg.norm(pi_pts[:, None, :] - mj_pts[None, :, :], axis=-1).min()) < 4.5:
                sets["heavy_45"].add((i, j))
    return sets


def _eval_one_complex(args):
    i, pid, L, prt, mrt, tp, op, tm, om, arms_data = args
    gt = extract_prolif_sets(tp, op, prt, tm, om, mrt)
    if gt is None: return (pid, False, None)
    out = {}
    for arm_name, (pp, po, pm, mo) in arms_data.items():
        pr = extract_prolif_sets(pp, po, prt, pm, mo, mrt)
        if pr is None: continue
        out[arm_name] = {k: [len(gt[k] & pr[k]), len(pr[k] - gt[k]), len(gt[k] - pr[k])] for k in gt}
    return (pid, True, out)


def main():
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    man = [json.loads(l) for l in (ROOT / "eval/locked_test_packed/manifest.jsonl").read_text().splitlines()]
    ret65 = set(json.loads((ROOT / "code/retained65_pdbs.json").read_text()))
    clean79 = set(json.loads((ROOT / "code/clean79_pdbs.json").read_text()))
    tp_all = np.load(ROOT / "eval/locked_test_packed/pep_atom14.npy")
    op_all = np.load(ROOT / "eval/locked_test_packed/pep_obs.npy").astype(bool)
    prt_all = np.load(ROOT / "eval/locked_test_packed/pep_restypes.npy").astype(np.int64)
    tm_all = np.load(ROOT / "eval/locked_test_packed/mhc_atom14.npy")
    om_all = np.load(ROOT / "eval/locked_test_packed/mhc_obs.npy").astype(bool)
    mrt_all = np.load(ROOT / "eval/locked_test_packed/mhc_restypes.npy").astype(np.int64)
    plen_all = np.load(ROOT / "eval/locked_test_packed/pep_len.npy").astype(np.int64)
    didx_all = np.load(ROOT / "eval/locked_test_packed/donor_idx.npy").astype(np.int64)
    donor_a14 = np.load(ROOT / "data/joint_targets/donor_atom14.npy")
    donor_msk = np.load(ROOT / "data/joint_targets/donor_mask.npy").astype(bool)
    v5 = np.load(ROOT / "eval/stage3_v5_final/predictions.npz")
    v2 = np.load(ROOT / "eval/stage3_v2_best/predictions.npz")
    ext = {m: np.load(BENCH_DIR / f"parsed_{m}.npz") for m in ("af3", "mhcfine", "tfold", "pandora", "af2ft") if (BENCH_DIR / f"parsed_{m}.npz").exists()}
    s0 = extract_prolif_sets(tp_all[0, :int(plen_all[0])], op_all[0, :int(plen_all[0])], prt_all[0, :int(plen_all[0])], tm_all[0], om_all[0], mrt_all[0])
    print("Sanity crystal[0] counts:", {k: len(v) for k, v in s0.items()}, flush=True)

    tasks = []
    for i, r in enumerate(man):
        L = int(plen_all[i]); prt = prt_all[i, :L]; mrt = mrt_all[i]; di = int(didx_all[i])
        dm = donor_a14[di]; d_ok = om_all[i] & donor_msk[di]
        chem_p = op_all[i, :L]; chem_m = om_all[i]
        arms = {
            "v5_joint": (v5["pep_atom14"][i, :L], chem_p, v5["mhc_atom14"][i], chem_m),
            "v5_fixed_donor": (v5["pep_atom14"][i, :L], chem_p, dm, d_ok),
            "v2_joint": (v2["pep_atom14"][i, :L], chem_p, v2["mhc_atom14"][i], chem_m),
        }
        for m, z in ext.items():
            if bool(z["valid"][i]):
                arms[m] = (z["pep_atom14"][i, :L], chem_p & z["pep_mask"][i, :L].astype(bool), z["mhc_atom14"][i], chem_m & z["mhc_mask"][i].astype(bool))
        tasks.append((i, r["pdb_id"], L, prt, mrt, tp_all[i, :L], op_all[i, :L], tm_all[i], om_all[i], arms))

    per_pdb = {}
    with ProcessPoolExecutor(max_workers=20) as ex:
        for done, (pid, ok, res) in enumerate(ex.map(_eval_one_complex, tasks), 1):
            if ok: per_pdb[pid] = res
            if done % 45 == 0 or done == len(tasks):
                print(f"  [ProLIF] {done}/{len(tasks)} ({time.time()-t0:.1f}s)", flush=True)

    cohorts = {
        "post2021_37": {r["pdb_id"] for r in man if "post_af3" in r.get("cohorts", []) and r["pdb_id"] not in ("8ESA", "8ESB")},
        "clean79": clean79, "retained_65": ret65,
        "heldout_165": {r["pdb_id"] for r in man if "held_out" in r.get("cohorts", []) and r["pdb_id"] not in ("8ESA", "8ESB")},
    }
    summary = {}
    for cname, pids in cohorts.items():
        c_res = {}
        for arm in ("v5_joint", "v5_fixed_donor", "v2_joint", "af3", "mhcfine", "tfold", "pandora", "af2ft"):
            counts = collections.defaultdict(lambda: [0, 0, 0]); n_cov = 0
            for pid in pids:
                if pid in per_pdb and arm in per_pdb[pid]:
                    n_cov += 1
                    for k, (tp_c, fp_c, fn_c) in per_pdb[pid][arm].items():
                        counts[k][0] += tp_c; counts[k][1] += fp_c; counts[k][2] += fn_c
            if n_cov == 0: continue
            arm_m = {"n": n_cov}
            for k, (tp_c, fp_c, fn_c) in counts.items():
                prec = tp_c / max(1, tp_c + fp_c); rec = tp_c / max(1, tp_c + fn_c)
                f1 = 2 * tp_c / max(1, 2 * tp_c + fp_c + fn_c)
                arm_m[k] = {"prec": round(prec, 4), "rec": round(rec, 4), "f1": round(f1, 4), "tp": tp_c, "fp": fp_c, "fn": fn_c}
            c_res[arm] = arm_m
        summary[cname] = c_res

    (OUT_DIR / "PROLIF_SUMMARY.json").write_text(json.dumps({"elapsed_seconds": round(time.time() - t0, 2), "summary": summary}, indent=2))
    (OUT_DIR / "per_complex_prolif.json").write_text(json.dumps(per_pdb))
    print(f"\nPROLIF_BENCH_COMPLETE elapsed={time.time()-t0:.1f}s", flush=True)
    for cname in ("post2021_37", "heldout_165", "clean79", "retained_65"):
        print(f"\n=== ProLIF [{cname}] ===")
        for arm, m in summary[cname].items():
            print("  %-15s (n=%3d) | HB=%.3f (BB=%.3f SC=%.3f) Ion=%.3f Pi=%.3f | DirU=%.3f | Hyd=%.3f | Hvy45=%.3f" % (
                arm, m["n"], m["hbond_all"]["f1"], m["hbond_bb"]["f1"], m["hbond_sc"]["f1"],
                m["ionic"]["f1"], m["pistack"]["f1"], m["directional_union"]["f1"], m["hydrophobic"]["f1"], m["heavy_45"]["f1"],
            ))

if __name__ == "__main__":
    main()
