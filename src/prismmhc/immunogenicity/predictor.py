"""PrismMHC-IMM scoring from frozen member logits or prepared feature tensors."""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys

import numpy as np
from scipy.special import expit

def read_spec(path):
    path = Path(path).resolve()
    spec = json.loads(path.read_text())
    members = spec["members"]
    weights = np.asarray([m["weight"] for m in members], dtype=np.float64)
    if len(members) != 6 or len({m["id"] for m in members}) != 6:
        raise ValueError("The specification must identify six distinct members")
    if not np.isfinite(weights).all() or (weights < 0).any() or not np.isclose(weights.sum(), 1, atol=1e-12, rtol=0):
        raise ValueError("Member weights must be finite, non-negative and sum to one")
    if spec["pair_aggregation"] != "weighted_sigmoid_probability" or spec["patient_aggregation"] != "max_after_pair_ensemble":
        raise ValueError("Unsupported aggregation rule")
    return path.parent, spec

def combine_logits(logits, spec):
    """Columns follow the member order in the specification; return pair probabilities."""
    values = np.asarray(logits, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != len(spec["members"]) or not np.isfinite(values).all():
        raise ValueError("Expected a finite pair-by-member logit matrix")
    score = np.zeros(len(values), dtype=np.float64)
    for j, member in enumerate(spec["members"]):
        score += member["weight"] * expit(values[:, j])
    return score

def aggregate_patients(assignments, pairs, pair_scores):
    """Maximize completed pair-ensemble scores over each patient's assigned HLAs."""
    keys = ["peptide", "allele"]
    if pairs.duplicated(keys).any():
        raise ValueError("Pair scores contain duplicate peptide-HLA keys")
    if assignments.duplicated(["patient", *keys]).any():
        raise ValueError("Patient assignments contain duplicate keys")
    if assignments.groupby(["patient", "peptide"]).label.nunique().gt(1).any():
        raise ValueError("Conflicting labels for a patient-peptide candidate")
    values = np.asarray(pair_scores, dtype=np.float64)
    if values.shape != (len(pairs),) or not np.isfinite(values).all():
        raise ValueError("Pair scores must be finite and match the pair table")
    scored = assignments.merge(pairs[keys].assign(score=values), on=keys, how="left", validate="many_to_one")
    if scored.score.isna().any():
        raise ValueError("A supplied patient HLA assignment has no pair score")
    return scored.groupby(["patient", "peptide"], sort=False).agg(label=("label", "first"), score=("score", "max")).reset_index()

def load_members(config_path, device="cpu"):
    """Load verified weights. Inputs must use the supplied, fitted preprocessing."""
    import torch

    root, spec = read_spec(config_path)
    from .fusion import FreeFusion as fusion
    from .residual import configure
    models = []
    for member in spec["members"]:
        path = root / member["checkpoint"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != member["sha256"]:
            raise ValueError(f"Weight checksum mismatch: {member['id']}")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        model = fusion("full_bias", member["dims"], member["anchor_names"], 8,
                       graph_width=member["graph_width"], graph_depth=member["graph_depth"], resid_cap=member["residual_cap"])
        if member["residual"] == "softsign":
            model = configure(model, "softsign", "frozen")
        elif member["residual"] != "tanh":
            raise ValueError("Unknown residual function")
        model.load_state_dict(checkpoint["state"], strict=True)
        models.append(model.to(device).eval().requires_grad_(False))
    return spec, models

def score_features(batch, spec, models):

    import torch

    with torch.inference_mode():
        logits = np.column_stack([model(batch)[0].detach().cpu().numpy() for model in models])
    return combine_logits(logits, spec), logits
