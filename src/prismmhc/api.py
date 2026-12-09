"""HTTP integration and local Web interface entry for PrismMHC."""
import io
import json
import os
import platform
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import Annotated

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from scipy.special import expit

from .resources import load_allele_sequences, project_root, resource, verify_assets
from .services import PredictionService
from .web import (
    allele_catalog,
    assets_summary,
    ic50_nm,
    parse_binding_csv,
    parse_pdb_summary,
    workspace_results_dir,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
CONTACT_FIELDS = [
    "pair_index",
    "hydrogen_bond",
    "ionic",
    "pi_stacking",
    "hydrophobic",
    "fingerprint",
    "heavy_atom",
]

app = FastAPI(title="PrismMHC", version="1.0.0")
if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@lru_cache(maxsize=1)
def service():
    return PredictionService(os.environ.get("PRISMMHC_DEVICE", "cpu"))


class PairRequest(BaseModel):
    peptide: str = Field(min_length=8, max_length=15)
    allele: str = Field(min_length=1, max_length=64)

    @field_validator("peptide", mode="before")
    @classmethod
    def peptide_sequence(cls, value):
        value = value.strip().upper()
        if set(value) - set("ACDEFGHIKLMNPQRSTVWY"):
            raise ValueError("Use canonical amino-acid letters only")
        return value

    @field_validator("allele", mode="before")
    @classmethod
    def allele_name(cls, value):
        value = value.strip()
        sequences = load_allele_sequences()
        if value not in sequences:
            raise ValueError("Select a supported HLA allele")
        return value


class BindingRequest(BaseModel):
    pairs: Annotated[list[PairRequest], Field(min_length=1, max_length=50)]


@app.get("/")
def index():
    page = STATIC_DIR / "index.html"
    if not page.is_file():
        raise HTTPException(status_code=404, detail="Web frontend unavailable")
    return FileResponse(page)


@app.get("/api/health")
def health():
    cuda_ok = bool(torch.cuda.is_available())
    gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "CPU"
    try:
        items = allele_catalog()
        allele_count = len(items)
        scaffold_count = sum(1 for item in items if item["has_scaffold"])
    except FileNotFoundError:
        allele_count = 0
        scaffold_count = 0
    return {
        "status": "available",
        "version": "1.0.0",
        "model_loading": "on_first_request",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__.split("+", 1)[0],
        "os_label": f"{platform.system()} {platform.machine()}",
        "device": os.environ.get("PRISMMHC_DEVICE", "cpu"),
        "cuda_available": cuda_ok,
        "gpu_name": gpu_name,
        "allele_count": allele_count,
        "scaffold_count": scaffold_count,
        "assets": assets_summary(),
    }


@app.get("/api/alleles")
def alleles(q: str = "", locus: str = ""):
    items = allele_catalog()
    locus_counts = dict(Counter(item["locus"] for item in items))
    query = q.strip().lower()
    locus_filter = locus.strip()
    filtered = [
        item
        for item in items
        if (not locus_filter or item["locus"] == locus_filter)
        and (not query or query in item["allele"].lower())
    ]
    return {
        "alleles": [item["allele"] for item in filtered],
        "items": filtered,
        "total": len(items),
        "filtered_count": len(filtered),
        "scaffold_count": sum(1 for item in items if item["has_scaffold"]),
        "loci": locus_counts,
    }


@app.get("/api/alleles/export")
def export_alleles():
    names = sorted(json.loads(resource("structure/sequences.json").read_text()))
    return PlainTextResponse(
        "\n".join(names) + "\n",
        headers={"Content-Disposition": 'attachment; filename="alleles.txt"'},
    )


@app.get("/api/assets/summary")
def get_assets_summary():
    return assets_summary()


@app.post("/api/check")
def check_assets():
    try:
        count = verify_assets()
        return {"ok": True, "verified_files": count, "summary": assets_summary()}
    except (FileNotFoundError, ValueError) as exc:
        return {"ok": False, "error": str(exc), "summary": assets_summary()}


@app.post("/api/predict")
def predict(request: BindingRequest):
    try:
        values = service().binding(
            [p.peptide for p in request.pairs], [p.allele for p in request.pairs]
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {
        "results": [
            {
                "peptide": p.peptide,
                "allele": p.allele,
                "el_probability": float(values["el_probability"][i]),
                "ba_score": float(values["ba_score"][i]),
                "ic50_nm": ic50_nm(values["ba_score"][i]),
            }
            for i, p in enumerate(request.pairs)
        ]
    }


@app.post("/api/structure")
def structure(request: PairRequest):
    try:
        data = service().structure(request.peptide, request.allele)
        data["summary"] = parse_pdb_summary(data["pdb"])
        return data
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.get("/api/results/binding")
def load_binding_result():
    path = workspace_results_dir() / "binding.csv"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="No binding.csv found in results directory")
    try:
        rows = parse_binding_csv(path.read_text(encoding="utf-8-sig"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"filename": path.name, "rows": rows}


@app.post("/api/results/binding")
async def parse_uploaded_binding(request: Request):
    raw = await request.body()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty CSV payload")
    try:
        rows = parse_binding_csv(raw.decode("utf-8-sig"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"filename": "uploaded_binding.csv", "rows": rows}


@app.get("/api/results/structure")
def load_structure_result():
    path = workspace_results_dir() / "structure.pdb"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="No structure.pdb found in results directory")
    pdb_text = path.read_text(encoding="utf-8")
    try:
        summary = parse_pdb_summary(pdb_text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"filename": path.name, "pdb": pdb_text, "summary": summary}


@app.post("/api/results/structure")
async def parse_uploaded_structure(request: Request):
    raw = await request.body()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty PDB payload")
    try:
        pdb_text = raw.decode("utf-8")
        summary = parse_pdb_summary(pdb_text)
    except (ValueError, UnicodeDecodeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return {"filename": "uploaded_structure.pdb", "pdb": pdb_text, "summary": summary}


def _load_npz(source: str, default_rel: str, raw_body: bytes):
    if source == "example":
        path = project_root() / default_rel
        if not path.is_file():
            raise HTTPException(status_code=404, detail=f"Example file missing: {default_rel}")
        return path.name, np.load(path, allow_pickle=False)
    if not raw_body:
        raise HTTPException(status_code=400, detail="Empty NPZ payload")
    return "uploaded.npz", np.load(io.BytesIO(raw_body), allow_pickle=False)


@app.post("/api/contacts")
async def run_contacts(request: Request, source: str = ""):
    raw_body = b"" if source == "example" else await request.body()
    try:
        filename, values = _load_npz(source, "examples/contacts.npz", raw_body)
        with values:
            if "shared" not in values.files:
                raise ValueError("Contact NPZ requires shared feature array")
            raw_attn = {
                key[10:]: values[key].copy()
                for key in values.files
                if key.startswith("attention_")
            }
            shared = values["shared"].copy()
        probabilities = service().contacts(raw_attn, shared)
    except HTTPException:
        raise
    except (ValueError, KeyError, OSError, FileNotFoundError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    channels = CONTACT_FIELDS[1:]
    rows = [
        dict(zip(CONTACT_FIELDS, [i] + [float(v) for v in row]))
        for i, row in enumerate(probabilities)
    ]
    channel_stats = {
        name: {
            "max": float(probabilities[:, idx].max()),
            "mean": float(probabilities[:, idx].mean()),
            "count_gt_05": int((probabilities[:, idx] >= 0.5).sum()),
        }
        for idx, name in enumerate(channels)
    }
    return {
        "filename": filename,
        "fields": CONTACT_FIELDS,
        "row_count": len(rows),
        "shared_shape": list(shared.shape),
        "backbones": [{"name": k, "dim": int(v.shape[1])} for k, v in sorted(raw_attn.items())],
        "channel_stats": channel_stats,
        "rows": rows,
    }


@app.post("/api/imm")
async def run_immunogenicity(request: Request, source: str = ""):
    raw_body = b"" if source == "example" else await request.body()
    try:
        filename, values = _load_npz(source, "examples/imm.npz", raw_body)
        with values:
            required_keys = ["tokens", "edge", "pa", "ma", "pm"]
            missing = [k for k in required_keys if k not in values.files]
            if missing:
                raise ValueError(f"IMM NPZ missing arrays: {', '.join(missing)}")
            batch = {k: values[k].copy() for k in required_keys}
            batch["views"] = {
                k[5:]: values[k].copy() for k in values.files if k.startswith("view_")
            }
        result = service().immunogenicity(batch)
    except HTTPException:
        raise
    except (ValueError, KeyError, OSError, FileNotFoundError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    scores = np.asarray(result["score"], dtype=np.float64)
    member_probs = expit(np.asarray(result["member_logits"], dtype=np.float64))
    order = np.argsort(-scores)
    ranks = np.empty(len(scores), dtype=int)
    ranks[order] = np.arange(1, len(scores) + 1)

    spec = service()._imm[0]
    member_ids = [m["id"] for m in spec["members"]]
    member_weights = [float(m["weight"]) for m in spec["members"]]
    rows = [
        {
            "pair_index": i,
            "imm_score": float(scores[i]),
            "rank": int(ranks[i]),
            "members": [float(v) for v in member_probs[i]],
        }
        for i in range(len(scores))
    ]
    return {
        "filename": filename,
        "row_count": len(rows),
        "member_ids": member_ids,
        "member_weights": member_weights,
        "view_shapes": {k: list(v.shape) for k, v in sorted(batch["views"].items())},
        "rows": rows,
    }
