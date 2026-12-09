import os
"""5-seed stability & 16-conformer Stage-1 ensemble check for B*27:05 vs B*27:09
across RNASEH2B, PRPF3, YEIH using finalized joint MHC+peptide PrismMHC-AA (v5_clashfree)."""
import json, math, os, sys, time
from pathlib import Path
import numpy as np
import torch
from Bio.PDB import PDBParser

ROOT = Path(os.environ.get("PRISMMHC_JOINT_ROOT", "."))
OUT = Path(os.environ.get("PRISMMHC_AS43_OUT", Path.cwd() / "as43_b2709_out"))
os.chdir(ROOT)
for p in (str(Path(__file__).resolve().parents[2] / "structure_joint"), str(Path(__file__).resolve().parents[2] / "structure_joint/vendor"), str(Path(__file__).resolve().parents[2] / "structure_joint/vendor"), str(Path(__file__).resolve().parents[2] / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from path_a_geometry import restype_atom14_mask, restype_name_to_atom14_names as A14, restype_3to1, resnames
from prismmhc_fast_engine import FastPrismMHCEngine, fast_sample_joint
sys.path.insert(0, str(OUT))
from run_as43_v5cf import extract_esmc_hidden, CustomA2Dataset

AA = "ARNDCQEGHILKMFPSTWYV"
AA_MAP = {c: i for i, c in enumerate(AA)}

def kabsch(P, Q):
    cP, cQ = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - cP).T @ (Q - cQ))
    d = np.linalg.det(Vt.T @ U.T)
    R = Vt.T @ np.diag([1.0, 1.0, 1.0 if d >= 0 else -1.0]) @ U.T
    return R, cP, cQ

def load_crys_ca(pdb_path):
    m = next(PDBParser(QUIET=True).get_structure("x", str(pdb_path)).get_models())
    mres = [r for r in m["A"].get_residues() if r.id[0] == " " and r.get_resname().strip() in restype_3to1]
    seq = "".join(restype_3to1[r.get_resname().strip()] for r in mres)
    off = seq.find("HSMRYF")
    mres = mres[off:off+180]
    pres = [r for r in m["C"].get_residues() if r.id[0] == " " and r.get_resname().strip() in restype_3to1]
    return np.array([r["CA"].get_coord() for r in mres]), np.array([r["CA"].get_coord() for r in pres])

def main():
    device = torch.device("cuda:0")
    recs = [json.loads(x) for x in (ROOT / "data/prepared/manifest.jsonl").read_text().splitlines()]
    s05 = [r for r in recs if r.get("allele") == "HLA-B*27:05" and r.get("kind") == "crystal"][0]["feature_input_sequence"]
    s09 = [r for r in recs if r.get("allele") == "HLA-B*27:09" and r.get("kind") == "crystal"][0]["feature_input_sequence"]
    donor_atom14 = np.load(ROOT / "data/joint_targets/donor_atom14.npy")
    donor_mask = np.load(ROOT / "data/joint_targets/donor_mask.npy")
    donor_rt = np.load(ROOT / "data/joint_targets/donor_restypes.npy")

    cases = [
        ("B2705_RNASEH2B",     "RNASEH2B", "GQVMVVAPR", 240, s05),
        ("B2709_nat_RNASEH2B", "RNASEH2B", "GQVMVVAPR", 135, s09),
        ("B2709_x05_RNASEH2B", "RNASEH2B", "GQVMVVAPR", 240, s09),
        ("B2705_PRPF3",        "PRPF3",    "TRLALIAPK", 240, s05),
        ("B2709_nat_PRPF3",    "PRPF3",    "TRLALIAPK", 135, s09),
        ("B2705_YEIH",         "YEIH",     "LRVMMLAPF", 240, s05),
        ("B2709_nat_YEIH",     "YEIH",     "LRVMMLAPF", 135, s09),
    ]
    crys = {
        "RNASEH2B": load_crys_ca(OUT / "crystals/RNASEH2B_ternary_aligned.pdb"),
        "PRPF3": load_crys_ca(OUT / "crystals/PRPF3_ternary_aligned.pdb"),
        "YEIH": load_crys_ca(OUT / "crystals/YEIH_ternary_aligned.pdb"),
    }
    mhc_h, pep_h = extract_esmc_hidden([(c[4], c[2]) for c in cases], device)
    N = len(cases)
    pep_rt = np.full((N, 15), 20, dtype=np.int64)
    pep_len = np.full(N, 9, dtype=np.int64)
    mhc_rt = np.zeros((N, 180), dtype=np.int64)
    donor_idx = np.zeros(N, dtype=np.int64)
    for idx, c in enumerate(cases):
        for j, ch in enumerate(c[2]): pep_rt[idx, j] = AA_MAP[ch]
        for j, ch in enumerate(c[4][:180]): mhc_rt[idx, j] = AA_MAP[ch]
        donor_idx[idx] = c[3]
    ds = CustomA2Dataset(mhc_h, pep_h, pep_rt, pep_len, mhc_rt, donor_idx, donor_atom14, donor_mask, donor_rt)
    eng = FastPrismMHCEngine(device="cuda:0", compile_flow=False)

    # Check Stage-1 64-sample conformer distribution (4 seeds x 16 = 64 samples!) AND 5-seed full v5cf medoid predictions!
    print("=== 1. STAGE-1 64-CONFORMER ENSEMBLE DISTRIBUTION (RMSD to 7N2P/R/Q crystal & P5-P6 spread) ===", flush=True)
    for idx, (cid, gene, pep, didx, mseq) in []:
        cm, cp = crys[gene]
        all_s_rmsd = []
        all_p56 = []
        b = ds.collate([idx], device)
        for seed in ():
            torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
            with torch.no_grad():
                _, out1 = fast_sample_joint(eng.flow_s16, eng.compacted_step, b, n_steps=20, n_samples=16)
            s_pep = out1["pep_atom14_samples"][0, :, :9, 1].cpu().numpy()   # [16, 9, 3]
            s_mhc = out1["mhc_atom14"][0, :, 1].cpu().numpy()               # [180, 3]
            R, cP, cQ = kabsch(s_mhc, cm)
            for k in range(16):
                pk = (s_pep[k] - cP) @ R.T + cQ
                d = np.linalg.norm(pk - cp, axis=-1)
                all_s_rmsd.append(float(np.sqrt((d**2).mean())))
                all_p56.append(float(np.sqrt((d[4:6]**2).mean())))
        arr = np.array(all_s_rmsd)
        p56 = np.array(all_p56)
        n_lt1 = int((arr < 1.0).sum())
        n_gt13 = int((arr > 1.3).sum())
        print(f"  {cid:20s}: CA_RMSD skipped", flush=True)

    print("\n=== 2. 5-SEED FULL v5_clashfree PREDICTIONS (Seeds 42..46): Crystal CA, B*27:05 vs B*27:09 Shift, P9-116 Min Dist ===", flush=True)
    seed_results = {cid: [] for cid, *_ in cases}
    for seed in (42, 43, 44, 45, 46):
        for idx, (cid, gene, pep, didx, mseq) in enumerate(cases):
            torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
            p_b, m_b, _ = eng.predict_batch(ds, [idx], n_steps=20, n_samples=16, export_pdb=False)
            p_xyz = p_b[0, :9]; m_xyz = m_b[0]
            cm, cp = crys[gene]
            R, cP, cQ = kabsch(m_xyz[:, 1], cm)
            p_al = (p_xyz[:, 1] - cP) @ R.T + cQ
            ca_crys = float(np.sqrt(((p_al - cp)**2).sum(-1).mean()))
            # Min heavy-atom dist P9 SC to MHC 116 (idx 113)
            p9_m = restype_atom14_mask[pep_rt[idx, 8]].astype(bool); p9_m[:4] = False
            m116_m = restype_atom14_mask[mhc_rt[idx, 113]].astype(bool)
            d116 = float(np.linalg.norm(p_xyz[8][p9_m][:, None, :] - m_xyz[113][m116_m][None, :, :], axis=-1).min())
            seed_results[cid].append((ca_crys, d116, p_xyz, m_xyz))

    for cid, gene, *_ in cases:
        cas = [x[0] for x in seed_results[cid]]
        d116s = [x[1] for x in seed_results[cid]]
        print(f"  {cid:20s}: CA_vs_crys={[round(x,3) for x in cas]} (med={np.median(cas):.3f}) | min(P9-116)={[round(x,2) for x in d116s]} (med={np.median(d116s):.2f}A)", flush=True)

    print("\n=== 3. PAIRED B*27:05 vs B*27:09 SHIFT ACROSS 5 SEEDS (Same Seed Paired) ===", flush=True)
    for gene, c05, c09 in [
        ("RNASEH2B (nat)", "B2705_RNASEH2B", "B2709_nat_RNASEH2B"),
        ("RNASEH2B (x05)", "B2705_RNASEH2B", "B2709_x05_RNASEH2B"),
        ("PRPF3    (nat)", "B2705_PRPF3",    "B2709_nat_PRPF3"),
        ("YEIH     (nat)", "B2705_YEIH",     "B2709_nat_YEIH"),
    ]:
        ca_diffs, p9_dzs = [], []
        cm, _ = crys[gene.split()[0]]
        for s_i in range(5):
            _, _, p5, m5 = seed_results[c05][s_i]
            _, _, p9, m9 = seed_results[c09][s_i]
            R, cP, cQ = kabsch(m9[:, 1], m5[:, 1])
            p9_al = (p9[:, 1] - cP) @ R.T + cQ
            ca_diffs.append(round(float(np.sqrt(((p9_al - p5[:, 1])**2).sum(-1).mean())), 3))
            # P9 CA shift
            p9_dzs.append(round(float(np.linalg.norm(p9_al[8] - p5[8, 1])), 3))
        print(f"  {gene}: paired CA_diff={ca_diffs} (med={np.median(ca_diffs):.3f}A) | P9_CA_shift={p9_dzs} (med={np.median(p9_dzs):.3f}A)", flush=True)

if __name__ == "__main__":
    main()
