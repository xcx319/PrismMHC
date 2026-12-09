import os
"""Unified structure loader (atom14) across PrismMHC-AA, AlphaFold3, Boltz-2,
MHC-Fine, AF2-finetune, PANDORA, and experimental crystals."""
import json, math, sys
from pathlib import Path
import numpy as np
from Bio.PDB import PDBParser, MMCIFParser

ROOT = Path(os.environ.get("PRISMMHC_JOINT_ROOT", "."))
OUT = Path(os.environ.get("PRISMMHC_AS43_OUT", Path.cwd() / "as43_b2709_out"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "structure_joint/vendor"))
from path_a_geometry import restype_name_to_atom14_names as A14, restype_3to1, resnames

AA = "ARNDCQEGHILKMFPSTWYV"
AA_MAP = {c: i for i, c in enumerate(AA)}

SYM_SWAPS = {
    "ASP": [("OD1", "OD2")], "GLU": [("OE1", "OE2")],
    "PHE": [("CD1", "CD2"), ("CE1", "CE2")], "TYR": [("CD1", "CD2"), ("CE1", "CE2")],
    "ARG": [("NH1", "NH2")], "VAL": [("CG1", "CG2")], "LEU": [("CD1", "CD2")],
    "ASN": [("OD1", "ND2")], "GLN": [("OE1", "NE2")], "HIS": [("ND1", "CD2"), ("CE1", "NE2")],
}


def load_structure_atom14(path: Path, pep_seq: str):
    """Auto-detect PDB/CIF and locate MHC groove (starting HSMRYF, up to 180 res) and exact 9-mer peptide."""
    parser = MMCIFParser(QUIET=True) if path.suffix.lower() == ".cif" else PDBParser(QUIET=True)
    m = next(parser.get_structure("s", str(path)).get_models())
    chains = {}
    for ch in m.get_chains():
        rl = [r for r in ch.get_residues() if r.id[0] == " " and r.get_resname().strip() in restype_3to1]
        if rl:
            seq = "".join(restype_3to1[r.get_resname().strip()] for r in rl)
            chains[ch.id] = (seq, rl)

    mhc_res = None
    pep_res = None
    for cid, (seq, rl) in chains.items():
        off = seq.find("HSMRYF")
        if off >= 0 and mhc_res is None:
            # Handle single-chain AF2-finetune where peptide is concatenated at end of same chain!
            poff = seq.find(pep_seq, off + 170)
            if poff >= 0:
                mhc_res = rl[off:min(off + 180, poff)]
                pep_res = rl[poff:poff + len(pep_seq)]
            else:
                mhc_res = rl[off:off + 180]
        if seq == pep_seq and pep_res is None:
            pep_res = rl
    if pep_res is None:
        for cid, (seq, rl) in chains.items():
            poff = seq.find(pep_seq)
            if poff >= 0 and len(seq) <= 20:
                pep_res = rl[poff:poff + len(pep_seq)]
                break

    assert mhc_res is not None and len(mhc_res) >= 179, f"MHC not found in {path}: {[(k, len(v[0]), v[0][:12]) for k,v in chains.items()]}"
    assert pep_res is not None and len(pep_res) == len(pep_seq), f"Peptide {pep_seq} not found in {path}: {[(k, v[0]) for k,v in chains.items()]}"

    def to_a14(rl, pad_to=None):
        N = pad_to if pad_to is not None else len(rl)
        xyz = np.zeros((N, 14, 3), np.float32)
        obs = np.zeros((N, 14), bool)
        rt = np.full(N, 20, np.int64)
        for i, r in enumerate(rl[:N]):
            rn = r.get_resname().strip()
            rt[i] = AA_MAP[restype_3to1[rn]]
            for j, an in enumerate(A14[rn]):
                if an and an in r:
                    xyz[i, j] = r[an].get_coord().astype(np.float32)
                    obs[i, j] = True
        return xyz, obs, rt

    m_xyz, m_obs, m_rt = to_a14(mhc_res, pad_to=180)
    p_xyz, p_obs, p_rt = to_a14(pep_res)
    return m_xyz, m_obs, m_rt, p_xyz, p_obs, p_rt


def discover_model_paths():
    """Return {model_name: {case_id: Path}} for all available models."""
    cids = ["B2705_YEIH", "B2705_PRPF3", "B2705_RNASEH2B", "B2709_YEIH", "B2709_PRPF3", "B2709_RNASEH2B"]
    models = {}

    # 1. PrismMHC-AA (native B*27:05 & native B*27:09)
    models["PrismMHC-AA"] = {
        "B2705_YEIH": OUT / "pdbs_v5cf/B2705_YEIH.pdb",
        "B2705_PRPF3": OUT / "pdbs_v5cf/B2705_PRPF3.pdb",
        "B2705_RNASEH2B": OUT / "pdbs_v5cf/B2705_RNASEH2B.pdb",
        "B2709_YEIH": OUT / "pdbs_v5cf/B2709_native_YEIH.pdb",
        "B2709_PRPF3": OUT / "pdbs_v5cf/B2709_native_PRPF3.pdb",
        "B2709_RNASEH2B": OUT / "pdbs_v5cf/B2709_native_RNASEH2B.pdb",
    }
    models["PrismMHC-AA(x05)"] = {
        "B2705_YEIH": OUT / "pdbs_v5cf/B2705_YEIH.pdb",
        "B2705_PRPF3": OUT / "pdbs_v5cf/B2705_PRPF3.pdb",
        "B2705_RNASEH2B": OUT / "pdbs_v5cf/B2705_RNASEH2B.pdb",
        "B2709_YEIH": OUT / "pdbs_v5cf/B2709_x2705_YEIH.pdb",
        "B2709_PRPF3": OUT / "pdbs_v5cf/B2709_x2705_PRPF3.pdb",
        "B2709_RNASEH2B": OUT / "pdbs_v5cf/B2709_x2705_RNASEH2B.pdb",
    }

    # 2. AlphaFold3
    af3_dir = OUT / "baselines/af3/outputs"
    d = {c: af3_dir / c.lower() / f"{c.lower()}_model.cif" for c in cids}
    if all(p.exists() for p in d.values()):
        models["AlphaFold3"] = d

    # 3. Boltz-2
    b2_base = OUT / "baselines/boltz2/outputs/boltz_results_inputs/predictions"
    d = {c: b2_base / c / f"{c}_model_0.pdb" for c in cids}
    if all(p.exists() for p in d.values()):
        models["Boltz-2"] = d

    # 4. MHC-Fine
    mf_dir = OUT / "baselines/mhcfine/predictions"
    d = {c: mf_dir / f"{c}.pdb" for c in cids}
    if all(p.exists() for p in d.values()):
        models["MHC-Fine"] = d

    # 5. AF2-finetune
    af2_dir = OUT / "baselines/af2ft/predictions"
    d = {}
    for c in cids:
        hits = sorted(af2_dir.glob(f"*{c}*model*.pdb"))
        if hits:
            d[c] = hits[0]
    if len(d) == len(cids):
        models["AF2-finetune"] = d

    # 6. PANDORA
    pan_sum = OUT / "baselines/pandora/pandora_summary.json"
    if pan_sum.exists():
        recs = json.loads(pan_sum.read_text())
        d = {r["case_id"]: Path(r["best_pdb"]) for r in recs if r.get("best_pdb") and Path(r["best_pdb"]).exists()}
        if len(d) == len(cids):
            models["PANDORA"] = d

    return models
