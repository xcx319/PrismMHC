"""Command-line interface for the installed PrismMHC program."""
import argparse
import csv
import json
from pathlib import Path

from .resources import load_allele_sequences, resource, verify_assets


def read_pairs(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"peptide", "allele"}.issubset(reader.fieldnames or []):
            raise ValueError("CSV requires peptide and allele columns")
        rows = list(reader)
    if not 1 <= len(rows) <= 50:
        raise ValueError("Supply 1 to 50 peptide-HLA pairs per file")
    sequences = load_allele_sequences()
    for row in rows:
        peptide = (row.get("peptide") or "").strip().upper()
        allele = (row.get("allele") or "").strip()
        if not 8 <= len(peptide) <= 15 or set(peptide) - set("ACDEFGHIKLMNPQRSTVWY"):
            raise ValueError("Peptides require 8 to 15 canonical amino acids")
        if allele not in sequences:
            raise ValueError(f"Unsupported HLA allele: {allele}")
        row.update(peptide=peptide, allele=allele)
    return rows


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def parser():
    p = argparse.ArgumentParser(prog="python -m prismmhc", description="PrismMHC V1.0 prediction program")
    p.add_argument("--version", action="version", version="PrismMHC 1.0.0")
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("check", help="Verify all packaged model resources")
    a = sub.add_parser("alleles", help="Export supported HLA names")
    a.add_argument("--output", type=Path, default=Path("results/alleles.txt"))
    for name, help_text in [("binding", "Predict EL and BA from CSV"), ("structure", "Export one predicted PDB"),
                            ("contacts", "Decode prepared contact NPZ features"), ("imm", "Score prepared IMM NPZ features")]:
        a = sub.add_parser(name, help=help_text)
        a.add_argument("--input", type=Path, required=True)
        a.add_argument("--output", type=Path, required=True)
        a.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    w = sub.add_parser("web", help="Launch local PrismMHC Web workbench")
    w.add_argument("--host", default="127.0.0.1")
    w.add_argument("--port", type=int, default=8848)
    w.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    w.add_argument("--results", type=Path, default=Path("results"))
    return p


def run(args):
    if args.command == "check":
        print(f"Resource check passed: {verify_assets()} files")
        return
    if args.command == "alleles":
        names = sorted(load_allele_sequences())
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("\n".join(names) + "\n", encoding="utf-8")
        print(f"Saved {len(names)} HLA names to {args.output}")
        return
    if args.command == "web":
        from .web import serve_web

        serve_web(host=args.host, port=args.port, device=args.device, results_dir=args.results)
        return
    if args.output.exists():
        raise ValueError("Output already exists; choose a new output name")
    rows = read_pairs(args.input) if args.command in {"binding", "structure"} else None
    if args.command == "structure" and len(rows) != 1:
        raise ValueError("Structure input must contain exactly one pair")
    import numpy as np
    import torch
    from .services import PredictionService

    torch.set_num_threads(4)
    if args.device == "cuda:0" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use CPU for supported tasks or configure CUDA")
    if args.command == "structure" and args.device != "cuda:0":
        raise ValueError("Structure prediction requires --device cuda:0")
    service = PredictionService(args.device)
    if args.command == "binding":
        result = service.binding([r["peptide"] for r in rows], [r["allele"] for r in rows])
        output = [dict(peptide=r["peptide"], allele=r["allele"],
                       el_probability=float(result["el_probability"][i]),
                       ba_score=float(result["ba_score"][i])) for i, r in enumerate(rows)]
        write_csv(args.output, ["peptide", "allele", "el_probability", "ba_score"], output)
        print(f"Saved {len(output)} predictions to {args.output}")
    elif args.command == "structure":
        result = service.structure(rows[0]["peptide"], rows[0]["allele"])
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(result["pdb"], encoding="utf-8")
        print(f"Saved predicted structure to {args.output}")
    elif args.command == "contacts":
        with np.load(args.input, allow_pickle=False) as values:
            raw = {key[10:]: values[key].copy() for key in values.files if key.startswith("attention_")}
            probabilities = service.contacts(raw, values["shared"].copy())
        fields = ["pair_index", "hydrogen_bond", "ionic", "pi_stacking", "hydrophobic", "fingerprint", "heavy_atom"]
        output = [dict(zip(fields, [i] + p.tolist())) for i, p in enumerate(probabilities)]
        write_csv(args.output, fields, output)
        print(f"Saved {len(output)} residue-pair predictions to {args.output}")
    elif args.command == "imm":
        with np.load(args.input, allow_pickle=False) as values:
            batch = {k: values[k].copy() for k in ["tokens", "edge", "pa", "ma", "pm"]}
            batch["views"] = {k[5:]: values[k].copy() for k in values.files if k.startswith("view_")}
        result = service.immunogenicity(batch)
        output = [{"pair_index": i, "imm_score": float(s)} for i, s in enumerate(result["score"])]
        write_csv(args.output, ["pair_index", "imm_score"], output)
        print(f"Saved {len(output)} immunogenicity scores to {args.output}")


def main():
    p = parser()
    try:
        run(p.parse_args())
    except (ValueError, OSError, KeyError) as exc:
        p.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
