import os
"""Unified ProLIF 2.2.2 (pH 7.4) comparison across ALL 6 models on B*27:05 vs B*27:09."""
import sys, warnings
from pathlib import Path
import numpy as np
from rdkit import Chem, RDLogger
import prolif as plf

warnings.filterwarnings("ignore")
RDLogger.DisableLog("rdApp.*")

ROOT = Path(os.environ.get("PRISMMHC_JOINT_ROOT", "."))
OUT = Path(os.environ.get("PRISMMHC_AS43_OUT", Path.cwd() / "as43_b2709_out"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "structure_joint/vendor"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "structure_joint"))
sys.path.insert(0, str(OUT))
from bench_prolif_v5 import coords_to_pdb_str, apply_ph74_charges
from compare_6models_common import load_structure_atom14, discover_model_paths

PEPS = {"YEIH": "LRVMMLAPF", "PRPF3": "TRLALIAPK", "RNASEH2B": "GQVMVVAPR"}
PROLIF_KINDS = ["HBDonor", "HBAcceptor", "Anionic", "Cationic", "PiStacking", "Hydrophobic", "PiCation", "CationPi"]

def safe_mol(pdb_str):
    mol = Chem.MolFromPDBBlock(pdb_str, removeHs=True, sanitize=True, proximityBonding=True)
    if mol is not None: return mol
    mol = Chem.MolFromPDBBlock(pdb_str, removeHs=True, sanitize=False, proximityBonding=True)
    mol.UpdatePropertyCache(strict=False)
    Chem.SanitizeMol(mol, sanitizeOps=Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
    return mol

def run_prolif(m_xyz, m_obs, m_rt, p_xyz, p_obs, p_rt):
    valid_m = m_obs[:, 1]
    n_m = int(valid_m.sum())
    pm = safe_mol(coords_to_pdb_str(p_xyz, p_obs, p_rt, "C", add_oxt=True))
    mm = safe_mol(coords_to_pdb_str(m_xyz[:n_m], m_obs[:n_m], m_rt[:n_m], "A", add_oxt=False))
    pm = apply_ph74_charges(pm, protonate_nterm=True)
    mm = apply_ph74_charges(mm, protonate_nterm=False)
    pm = Chem.AddHs(pm, addCoords=True, addResidueInfo=True)
    mm = Chem.AddHs(mm, addCoords=True, addResidueInfo=True)
    fp = plf.Fingerprint(PROLIF_KINDS)
    fp.run_from_iterable([plf.Molecule.from_rdkit(pm)], plf.Molecule.from_rdkit(mm), progress=False)
    ifp = fp.ifp[0]
    m116, p9_fp = [], []
    hb_tot = 0
    for (p_res, m_res), d in ifp.items():
        pi = int(p_res.number)
        mi = int(m_res.number) + 2
        ks = sorted(d.keys())
        hb_tot += sum(1 for k in ks if k in ("HBDonor", "HBAcceptor"))
        if mi == 116:
            m116.append((f"P{pi}({p_res.name})", f"{m_res.name}116", ks))
        if pi == 9 and mi in (74, 77, 84, 114, 116, 123, 143, 146, 147):
            p9_fp.append((f"{m_res.name}{mi}", ks))
    return sorted(m116), sorted(p9_fp), hb_tot

def main():
    models = discover_model_paths()
    print("=== ProLIF 2.2.2 (pH 7.4) P9--116 & F-POCKET CHEMICAL SWITCH ACROSS ALL 6 MODELS ===")
    for gene in ("RNASEH2B", "PRPF3", "YEIH"):
        print(f"\n--- {gene} ---")
        for mname, d in models.items():
            for al in ("B2705", "B2709"):
                cid = f"{al}_{gene}"
                data = load_structure_atom14(d[cid], PEPS[gene])
                m116, p9fp, hb = run_prolif(*data)
                fp_str = ", ".join(f"{r}:{ks}" for r, ks in p9fp if r.endswith(("74","77","116","123")))
                print(f"  {mname:17s} {al} | HB_tot={hb:2d} | 116={m116} | keyF=[{fp_str}]")

if __name__ == "__main__":
    main()
