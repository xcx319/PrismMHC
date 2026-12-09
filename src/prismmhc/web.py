"""Web workspace helpers, result parsers, and local server launcher."""
from __future__ import annotations

import csv
import io
import json
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .resources import asset_root, load_allele_sequences, project_root, resource
from .structure.chemistry import restype_3to1


def ic50_nm(ba_score: float) -> float:
    """Convert a 1 - log(IC50)/log(50000) binding score into IC50 (nM)."""
    value = max(-1.0, min(3.0, float(ba_score)))
    return float(50000.0 ** (1.0 - value))


def _allele_locus(allele: str) -> str:
    if allele.startswith(("HLA-A*", "HLA-B*", "HLA-C*", "HLA-E*")):
        return allele.split("*", 1)[0]
    return "Other"


def allele_catalog() -> list[dict]:
    """Return cataloged MHC alleles along with scaffold availability."""
    sequences = load_allele_sequences()
    scaffold_alleles: set[str] = set()
    try:
        bank_path = resource("structure/scaffold_bank.npz")
        with np.load(bank_path, allow_pickle=False) as bank:
            scaffold_alleles = {
                key[:-8] for key in bank.files if key.endswith("__atom14")
            }
    except FileNotFoundError:
        scaffold_alleles = set()

    items = []
    for allele in sorted(sequences, key=lambda a: (0 if a.startswith("HLA-") else 1, a)):
        seq = sequences[allele]
        items.append(
            {
                "allele": allele,
                "locus": _allele_locus(allele),
                "length": len(seq),
                "has_scaffold": allele in scaffold_alleles,
                "sequence_preview": seq[:36] + ("..." if len(seq) > 36 else ""),
            }
        )
    return items


def parse_binding_csv(text: str) -> list[dict]:
    """Parse binding prediction CSV text into structured rows with IC50 (nM)."""
    stream = io.StringIO(text.lstrip("\ufeff"))
    reader = csv.DictReader(stream)
    required = {"peptide", "allele", "el_probability", "ba_score"}
    if not required.issubset(reader.fieldnames or []):
        raise ValueError("CSV requires peptide, allele, el_probability, ba_score columns")
    rows = []
    for row in reader:
        peptide = (row.get("peptide") or "").strip().upper()
        allele = (row.get("allele") or "").strip()
        if not peptide or not allele:
            continue
        el_prob = float(row["el_probability"])
        ba_score = float(row["ba_score"])
        rows.append(
            {
                "peptide": peptide,
                "allele": allele,
                "el_probability": el_prob,
                "ba_score": ba_score,
                "ic50_nm": ic50_nm(ba_score),
            }
        )
    if not rows:
        raise ValueError("Binding CSV contains no valid prediction rows")
    return rows


def parse_pdb_summary(pdb_text: str) -> dict:
    """Summarize chains, peptide residue coordinates, and PDB header lines."""
    remarks: list[str] = []
    mhc_atoms = 0
    pep_atoms = 0
    mhc_residues: set[tuple[str, str]] = set()
    pep_residues: OrderedDict[tuple[int, str], dict] = OrderedDict()
    chain_a_preview: list[str] = []
    chain_p_preview: list[str] = []
    peptide_chain = ""
    allele_hint = ""

    for raw in pdb_text.splitlines():
        if raw.startswith("REMARK"):
            remarks.append(raw)
            marker = "CONDITIONED ON "
            if marker in raw:
                allele_hint = raw.split(marker, 1)[1].strip()
            continue
        if not raw.startswith("ATOM") or len(raw) < 54:
            continue
        atom_name = raw[12:16].strip()
        res_name = raw[17:20].strip()
        chain = raw[21].strip() or "C"
        res_seq_text = raw[22:26].strip()
        res_seq = int(res_seq_text) if res_seq_text.lstrip("-").isdigit() else 0
        x = float(raw[30:38])
        y = float(raw[38:46])
        z = float(raw[46:54])

        if chain == "A":
            mhc_atoms += 1
            mhc_residues.add((res_seq_text, res_name))
            if len(chain_a_preview) < 6:
                chain_a_preview.append(raw)
        else:
            if not peptide_chain:
                peptide_chain = chain
            pep_atoms += 1
            if len(chain_p_preview) < 10:
                chain_p_preview.append(raw)
            key = (res_seq, res_name)
            entry = pep_residues.setdefault(
                key,
                {
                    "position": res_seq,
                    "resname3": res_name,
                    "aa": restype_3to1.get(res_name, "X"),
                    "ca": None,
                    "atom_count": 0,
                },
            )
            entry["atom_count"] += 1
            if atom_name == "CA":
                entry["ca"] = [round(x, 3), round(y, 3), round(z, 3)]

    if mhc_atoms == 0 and pep_atoms == 0:
        raise ValueError("PDB text contains no recognizable ATOM records")

    residue_list = list(pep_residues.values())
    preview_lines = remarks + chain_a_preview
    if chain_a_preview and chain_p_preview:
        preview_lines.append("... (remaining Chain A scaffold ATOM records omitted) ...")
    preview_lines.extend(chain_p_preview)

    return {
        "allele": allele_hint or "HLA-A*02:01",
        "peptide": "".join(item["aa"] for item in residue_list),
        "peptide_chain": peptide_chain or "C",
        "mhc_atoms": mhc_atoms,
        "mhc_residues": len(mhc_residues),
        "peptide_atoms": pep_atoms,
        "peptide_length": len(residue_list),
        "peptide_residues": residue_list,
        "remarks": remarks,
        "preview": "\n".join(preview_lines),
    }


def workspace_results_dir() -> Path:
    """Resolve the active results directory for local web result loading."""
    configured = os.environ.get("PRISMMHC_RESULTS")
    if configured:
        return Path(configured).resolve()
    return (Path.cwd() / "results").resolve()


def assets_summary() -> dict:
    """Inspect configured asset presence by functional module without throwing."""
    root = asset_root()
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return {"manifest_present": False, "total_files": 0, "present_files": 0, "modules": {}}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    modules: dict[str, dict[str, int]] = {}
    present_total = 0
    for item in manifest.get("files", []):
        rel = item["path"]
        group = rel.split("/", 1)[0]
        bucket = modules.setdefault(group, {"expected": 0, "present": 0})
        bucket["expected"] += 1
        if (root / rel).is_file():
            bucket["present"] += 1
            present_total += 1
    return {
        "manifest_present": True,
        "total_files": len(manifest.get("files", [])),
        "present_files": present_total,
        "modules": modules,
    }


def serve_web(
    host: str = "127.0.0.1",
    port: int = 8848,
    device: str = "cpu",
    results_dir: Path | None = None,
) -> None:
    """Configure runtime variables and start the local FastAPI workbench."""
    import uvicorn

    os.environ["PRISMMHC_DEVICE"] = device
    if results_dir is not None:
        os.environ["PRISMMHC_RESULTS"] = str(Path(results_dir).resolve())
    print(f"Starting PrismMHC V1.0 web workspace at http://{host}:{port} (device={device})", flush=True)
    uvicorn.run("prismmhc.api:app", host=host, port=port, log_level="info")
