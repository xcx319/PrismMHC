import os
"""Unified PDB2PQR + PROPKA (pH 7.4, PARSE ff, eps=4) Electrostatic Switch across ALL 6 models."""
import subprocess, sys
from pathlib import Path
import numpy as np

ROOT = Path(os.environ.get("PRISMMHC_JOINT_ROOT", "."))
OUT = Path(os.environ.get("PRISMMHC_AS43_OUT", Path.cwd() / "as43_b2709_out"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "structure_joint/vendor"))
sys.path.insert(0, str(OUT))
from path_a_geometry import restype_name_to_atom14_names as A14, resnames
from compare_6models_common import load_structure_atom14, discover_model_paths

PDB2PQR = os.environ.get("PDB2PQR_BIN", "pdb2pqr")
PEPS = {"YEIH": "LRVMMLAPF", "PRPF3": "TRLALIAPK", "RNASEH2B": "GQVMVVAPR"}
F_POCKET = {74, 77, 80, 81, 84, 95, 97, 114, 116, 123, 143, 146, 147}
K_COUL = 332.0637 / 4.0

def write_clean_pdb(m_xyz, m_obs, m_rt, p_xyz, p_obs, p_rt, dst: Path):
    lines = []
    aid = 1
    for ch, xyz, obs, rt, offset in [("A", m_xyz, m_obs, m_rt, 3), ("C", p_xyz, p_obs, p_rt, 1)]:
        for i in range(len(rt)):
            ri = int(rt[i])
            if ri < 0 or ri >= 20 or not obs[i, 1]: continue
            rn = resnames[ri]
            for j, an in enumerate(A14[rn]):
                if an and obs[i, j]:
                    c = xyz[i, j]
                    an_fmt = f" {an:<3s}" if len(an) < 4 else f"{an:<4s}"
                    lines.append(f"ATOM  {aid:5d} {an_fmt} {rn:3s} {ch}{i+offset:4d}    {c[0]:8.3f}{c[1]:8.3f}{c[2]:8.3f}  1.00  0.00          {an[0]:>2s}")
                    aid += 1
        lines.append("TER")
    lines.append("END")
    dst.write_text("\n".join(lines) + "\n")

def parse_pqr(pqr_path: Path):
    atoms = []
    for ln in pqr_path.read_text().splitlines():
        if not ln.startswith("ATOM"): continue
        t = ln.split()
        if len(t) == 11: _, _, an, rn, ch, rnum, x, y, z, q, r = t
        elif len(t) == 10:
            _, _, an, rn, rnum, x, y, z, q, r = t
            ch = "A" if int(rnum) > 9 else "C"
        else: continue
        atoms.append((ch, int(rnum), rn, an, np.array([float(x), float(y), float(z)]), float(q)))
    return atoms

def parse_pka116(log_path: Path):
    if not log_path.exists(): return None
    in_s = False
    for ln in log_path.read_text().splitlines():
        if ln.strip().startswith("SUMMARY OF THIS PREDICTION"): in_s = True; continue
        if in_s:
            t = ln.split()
            if len(t) >= 5 and t[0] in ("ASP", "HIS") and t[1] == "116" and t[2] == "A":
                try: return float(t[3])
                except: pass
    return None

def ecoul(a1, a2):
    if not a1 or not a2: return 0.0
    x1, q1 = np.array([a[4] for a in a1]), np.array([a[5] for a in a1])
    x2, q2 = np.array([a[4] for a in a2]), np.array([a[5] for a in a2])
    d = np.maximum(np.linalg.norm(x1[:, None, :] - x2[None, :, :], axis=-1), 0.5)
    return float(K_COUL * np.sum((q1[:, None] * q2[None, :]) / d))

def main():
    pqr_dir = OUT / "pqr_6models"
    pqr_dir.mkdir(exist_ok=True)
    models = discover_model_paths()
    print("=== PDB2PQR + PROPKA (pH 7.4, PARSE, eps=4) ELECTROSTATIC SWITCH ACROSS ALL 6 MODELS ===")
    for gene in ("RNASEH2B", "PRPF3", "YEIH"):
        print(f"\n--- {gene} ---")
        for mname, d in models.items():
            row_e = {}
            for al in ("B2705", "B2709"):
                cid = f"{al}_{gene}"
                safe_m = mname.replace("(", "_").replace(")", "")
                in_p = pqr_dir / f"{safe_m}_{cid}_in.pdb"
                out_p = pqr_dir / f"{safe_m}_{cid}.pqr"
                write_clean_pdb(*load_structure_atom14(d[cid], PEPS[gene]), in_p)
                r = subprocess.run([PDB2PQR, "--ff=PARSE", "--titration-state-method=propka", "--with-ph=7.4", "--keep-chain", str(in_p), str(out_p)], capture_output=True, text=True)
                if r.returncode != 0:
                    print(f"  {mname:17s} {al} FAILED")
                    continue
                at = parse_pqr(out_p)
                pka116 = parse_pka116(out_p.with_suffix(".log"))
                p9_sc = [a for a in at if a[0]=="C" and a[1]==9 and a[3] not in ("N","H","H2","H3","CA","HA","C","O","OXT")]
                p2_all = [a for a in at if a[0]=="C" and a[1]==2]
                m116 = [a for a in at if a[0]=="A" and a[1]==116]
                mfp = [a for a in at if a[0]=="A" and a[1] in F_POCKET]
                mall = [a for a in at if a[0]=="A"]
                pall = [a for a in at if a[0]=="C"]
                q116 = sum(a[5] for a in m116)
                e116 = ecoul(p9_sc, m116)
                efp = ecoul(p9_sc, mfp)
                ep2 = ecoul(p2_all, mall)
                etot = ecoul(pall, mall)
                row_e[al] = (q116, pka116, e116, efp, ep2, etot)
            if "B2705" in row_e and "B2709" in row_e:
                q5, pk5, e116_5, efp5, ep2_5, et5 = row_e["B2705"]
                q9, pk9, e116_9, efp9, ep2_9, et9 = row_e["B2709"]
                print(f"  {mname:17s} | q116={q5:+.0f}->{q9:+.0f}(pKa={pk9}) | E(P9-116)={e116_5:+6.2f}->{e116_9:+6.2f} (d={e116_9-e116_5:+6.2f}) | E(P9-Fp)={efp5:+6.2f}->{efp9:+6.2f} (d={efp9-efp5:+6.2f}) | E(Pep-MHC)={et5:+7.1f}->{et9:+7.1f} (d={et9-et5:+6.1f})")

if __name__ == "__main__":
    main()
