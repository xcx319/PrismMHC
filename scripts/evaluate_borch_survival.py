"""Reproduce external Borch/IMPROVE 2024 clinical survival validation (Extended Data Fig. 7).

Implements exact Mantel-Haenszel two-sided log-rank tests, Kaplan-Meier median survival
estimates, and univariate Cox proportional-hazards regression (Efron tie handling) using
NumPy, pandas and SciPy alone.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import chi2

MODEL_SPECS = [
    ("PrismMHC-IMM", "PrismMHC_IMM", True, "PrismMHC_IMM"),
    ("MHCflurry-2.2", "MHCflurry22_pres", True, "MHCflurry22_pres"),
    ("MHCnuggets-2.4", "MHCnuggets24_ba", True, "MHCnuggets24_ba"),
    ("NetMHCpan-4.1 EL", "nmp_score_el", True, "nmp_score_el"),
    ("BigMHC-EL", "BigMHC_EL", True, "BigMHC_EL"),
    ("BigMHC-IM", "BigMHC_IM", True, "BigMHC_IM"),
    ("BigMHC-ELIM", "BigMHC_ELIM", True, "BigMHC_ELIM"),
    ("PRIME-2.1", "prime_score", True, "prime_raw_score"),
]

TUMOUR_PREFIX = {
    "Neye": "MM",
    "BC": "mUC",
    "RH": "RH",
}


def logrank_test_two_sided(durations: np.ndarray, events: np.ndarray, group: np.ndarray) -> tuple[float, float]:
    """Two-sided Mantel-Haenszel log-rank test between group==1 and group==0."""
    durations = np.asarray(durations, dtype=np.float64)
    events = np.asarray(events, dtype=np.int64)
    group = np.asarray(group, dtype=np.int64)
    event_times = np.sort(np.unique(durations[events == 1]))
    o1 = e1 = var = 0.0
    for t in event_times:
        at_risk = durations >= t
        n1 = float(np.sum(at_risk & (group == 1)))
        n0 = float(np.sum(at_risk & (group == 0)))
        n = n1 + n0
        if n <= 1.0:
            continue
        ev = (durations == t) & (events == 1)
        d1 = float(np.sum(ev & (group == 1)))
        d = float(np.sum(ev))
        o1 += d1
        e1 += d * (n1 / n)
        var += (n1 * n0 * d * (n - d)) / (n * n * (n - 1.0))
    if var <= 0.0:
        return 0.0, 1.0
    stat = (o1 - e1) ** 2 / var
    return float(stat), float(chi2.sf(stat, 1))


def cox_ph_univariate(durations: np.ndarray, events: np.ndarray, x: np.ndarray) -> dict[str, float]:
    """Univariate Cox proportional-hazards HR and 95% Wald CI with Efron tie handling."""
    durations = np.asarray(durations, dtype=np.float64)
    events = np.asarray(events, dtype=np.int64)
    x = np.asarray(x, dtype=np.float64)
    order = np.argsort(durations, kind="mergesort")
    durations, events, x = durations[order], events[order], x[order]
    event_times = np.unique(durations[events == 1])

    def neg_loglik(beta_arr: np.ndarray) -> float:
        b = float(beta_arr[0])
        ex = np.exp(np.clip(b * x, -50.0, 50.0))
        ll = 0.0
        for t in event_times:
            ev = (durations == t) & (events == 1)
            d = int(np.sum(ev))
            risk_sum = float(np.sum(ex[durations >= t]))
            ev_ex_sum = float(np.sum(ex[ev]))
            ll += b * float(np.sum(x[ev]))
            for j in range(d):
                denom = risk_sum - (j / d) * ev_ex_sum
                ll -= np.log(max(denom, 1e-300))
        return -ll

    res = minimize(neg_loglik, np.array([0.0]), method="BFGS")
    b = float(res.x[0])
    eps = 1e-5
    hess = (neg_loglik(np.array([b + eps])) - 2.0 * neg_loglik(np.array([b])) + neg_loglik(np.array([b - eps]))) / (
        eps * eps
    )
    se = 1.0 / np.sqrt(max(hess, 1e-12))
    return {
        "hr": float(np.exp(b)),
        "ci95_low": float(np.exp(b - 1.96 * se)),
        "ci95_high": float(np.exp(b + 1.96 * se)),
        "log_hr": b,
        "se": float(se),
    }


def km_median(durations: np.ndarray, events: np.ndarray) -> float | None:
    """Kaplan-Meier median survival time (returns None if survival stays above 0.5)."""
    durations = np.asarray(durations, dtype=np.float64)
    events = np.asarray(events, dtype=np.int64)
    order = np.argsort(durations, kind="mergesort")
    durations, events = durations[order], events[order]
    surv = 1.0
    for t in np.unique(durations[events == 1]):
        n_risk = float(np.sum(durations >= t))
        d = float(np.sum((durations == t) & (events == 1)))
        surv *= 1.0 - d / n_risk
        if surv <= 0.5:
            return float(t)
    return None


def _evaluate_split(df: pd.DataFrame, score_col: str) -> dict:
    median_val = float(df[score_col].median())
    group = (df[score_col] > median_val).astype(np.int64).to_numpy()
    out = {
        "n_patients": int(len(df)),
        "n_high": int(group.sum()),
        "n_low": int((1 - group).sum()),
    }
    for ep in ("OS", "PFS"):
        t = df[f"{ep}.Time"].to_numpy(dtype=np.float64)
        e = df[f"{ep}.Event"].to_numpy(dtype=np.int64)
        stat, pval = logrank_test_two_sided(t, e, group)
        cox = cox_ph_univariate(t, e, group.astype(np.float64))
        out[ep.lower()] = {
            "events": int(e.sum()),
            "hr": cox["hr"],
            "ci95_low": cox["ci95_low"],
            "ci95_high": cox["ci95_high"],
            "logrank_stat": stat,
            "logrank_p": pval,
            "median_high": km_median(t[group == 1], e[group == 1]),
            "median_low": km_median(t[group == 0], e[group == 0]),
        }
    return out


def evaluate_borch(borch_dir: Path) -> dict:
    scores = pd.read_csv(borch_dir / "borch_unique_pairs_scores.csv.gz", float_precision="round_trip")
    clin = pd.read_csv(borch_dir / "borch_clinical_pairs.csv.gz", float_precision="round_trip")
    surv = pd.read_csv(borch_dir / "borch_clinical_survival.csv", float_precision="round_trip")

    assert len(scores) == 29216, f"Expected 29,216 unique pairs, got {len(scores)}"
    assert len(clin) == 29484, f"Expected 29,484 clinical candidate rows, got {len(clin)}"
    assert len(surv) == 70, f"Expected 70 patients, got {len(surv)}"
    assert scores["allele"].nunique() == 23, f"Expected 23 HLA-A/B alleles, got {scores['allele'].nunique()}"

    merged = clin.merge(scores, left_on=["mut_pep", "allele"], right_on=["peptide", "allele"], how="left", validate="many_to_one")
    assert merged["PrismMHC_IMM"].notna().all()

    surv = surv.copy()
    surv["tumour_type"] = surv["Patient"].map(lambda p: TUMOUR_PREFIX.get(str(p).split("-", 1)[0], "Other"))

    allele_rank_results = []
    raw_sum_results = []
    drift_summary = {}

    for label, rank_col, higher_is_better, raw_col in MODEL_SPECS:
        # Cross-allele baseline drift on non-negative raw output scale across 23 alleles
        raw_vals = scores[raw_col].to_numpy(dtype=np.float64)
        if np.all(raw_vals >= 0):
            allele_means = scores.groupby("allele")[raw_col].mean()
            drift_summary[label] = {
                "n_alleles": int(len(allele_means)),
                "min_allele_mean": float(allele_means.min()),
                "max_allele_mean": float(allele_means.max()),
                "max_min_ratio": float(allele_means.max() / max(allele_means.min(), 1e-12)),
            }

        # Protocol 1: within-allele empirical %Rank -> per-peptide max deduplication -> sum per patient
        pct_rank = merged.groupby("allele")[rank_col].rank(pct=True, method="average", ascending=higher_is_better)
        load_rank = (
            merged[["patient_ID", "mut_pep"]]
            .assign(val=pct_rank)
            .groupby(["patient_ID", "mut_pep"], as_index=False)["val"]
            .max()
            .groupby("patient_ID", as_index=False)["val"]
            .sum()
        )
        sv_rank = surv.merge(load_rank, left_on="Patient", right_on="patient_ID", how="inner")
        res_rank = {"model": label, **_evaluate_split(sv_rank, "val")}
        allele_rank_results.append(res_rank)

        # Protocol 2: sensitivity analysis — raw non-negative score sum (per-peptide max deduplication)
        load_raw = (
            merged[["patient_ID", "mut_pep", raw_col]]
            .groupby(["patient_ID", "mut_pep"], as_index=False)[raw_col]
            .max()
            .groupby("patient_ID", as_index=False)[raw_col]
            .sum()
        )
        sv_raw = surv.merge(load_raw, left_on="Patient", right_on="patient_ID", how="inner")
        res_raw = {"model": label, **_evaluate_split(sv_raw, raw_col)}
        raw_sum_results.append(res_raw)

    # TMB baseline
    tmb_res = {"model": "TMB (mut_load)", **_evaluate_split(surv, "mut_load")}

    # Tumour-type stratified PrismMHC-IMM (%Rank)
    pct_imm = merged.groupby("allele")["PrismMHC_IMM"].rank(pct=True, method="average", ascending=True)
    imm_load = (
        merged[["patient_ID", "mut_pep"]]
        .assign(val=pct_imm)
        .groupby(["patient_ID", "mut_pep"], as_index=False)["val"]
        .max()
        .groupby("patient_ID", as_index=False)["val"]
        .sum()
    )
    sv_imm = surv.merge(imm_load, left_on="Patient", right_on="patient_ID", how="inner")
    tumour_strata = {}
    for code in ("MM", "mUC", "RH"):
        sub = sv_imm.loc[sv_imm["tumour_type"].eq(code)].copy()
        tumour_strata[code] = _evaluate_split(sub, "val")

    return {
        "cohort": {
            "patients": int(len(surv)),
            "candidate_pmhcs": int(len(clin)),
            "unique_pairs": int(len(scores)),
            "alleles": int(scores["allele"].nunique()),
            "os_events": int(surv["OS.Event"].sum()),
            "pfs_events": int(surv["PFS.Event"].sum()),
        },
        "allele_rank_protocol": allele_rank_results,
        "raw_sum_protocol": raw_sum_results,
        "tmb": tmb_res,
        "cross_allele_drift": drift_summary,
        "prismmhc_imm_tumour_strata": tumour_strata,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--borch-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data/supplementary_data/nmi_update_20261210/borch_survival",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = evaluate_borch(args.borch_dir.resolve())
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
