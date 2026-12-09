"""Recompute main and Extended Data benchmark summaries from published fixed predictions."""
from pathlib import Path
import argparse
import importlib.util
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr, wilcoxon
from sklearn.metrics import average_precision_score, mean_absolute_error, roc_auc_score

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from evaluate_borch_survival import evaluate_borch  # noqa: E402


def read(path: Path, **kwargs) -> pd.DataFrame:
    return pd.read_csv(path, float_precision="round_trip", **kwargs)


def classification(labels: np.ndarray, scores: np.ndarray) -> dict[str, float]:
    return {
        "auc": float(roc_auc_score(labels, scores)),
        "ap": float(average_precision_score(labels, scores)),
    }


def el_results(root: Path) -> list[dict]:
    directory = root / "Data_2/EL/pooled_tests_20261109"
    frame = read(directory / "hla63_scores.csv.gz")
    clean = frame.loc[frame.pair_clean.eq(True)].copy()
    assert len(clean) == 168086 and clean.label.sum() == 6146 and clean.mhc.nunique() == 63
    reference = read(directory / "pooled_common_metrics.csv")
    models = reference.model.tolist()
    common = clean.loc[clean[models].notna().all(axis=1)]
    assert len(common) == 143546 and common.label.sum() == 5277 and common.mhc.nunique() == 55
    rows = []
    for scope, population in [("source_clean_supported", clean), ("common_55", common)]:
        for model in models:
            matched = population.loc[population[model].notna()]
            labels = matched.label.to_numpy()
            scores = matched[model].to_numpy()
            metrics = classification(labels, scores)
            order = np.argsort(-scores, kind="stable")
            metrics["ppvn"] = float(labels[order[: int(labels.sum())]].mean())
            per_hla_ap = [
                float(average_precision_score(g.label.to_numpy(), g[model].to_numpy()))
                for _, g in matched.groupby("mhc", sort=False)
                if g.label.nunique() == 2
            ]
            row = dict(
                scope=scope,
                model=model,
                n=len(matched),
                positive=int(labels.sum()),
                n_hla=int(matched.mhc.nunique()),
                mean_allele_ap=float(np.mean(per_hla_ap)),
                median_allele_ap=float(np.median(per_hla_ap)),
                **metrics,
            )
            if scope == "common_55":
                expected = reference.loc[reference.model.eq(model)].iloc[0]
                for metric in metrics:
                    np.testing.assert_allclose(row[metric], expected[metric], atol=1e-12, rtol=0)
            rows.append(row)
    return rows


def ba_results(root: Path) -> list[dict]:
    directory = root / "Data_2/current_figure/ba"
    frame = read(directory / "predictions1541.csv")
    assert len(frame) == 1541 and frame.mhc.nunique() == 32
    reference = read(directory / "pooled_three_metrics_ci95.csv")
    threshold = 1 - np.log(500) / np.log(50000)
    binders = frame.affinity.ge(threshold)
    assert binders.sum() == 580
    rows = []
    for model in frame.columns[3:]:
        scores = frame[model]
        row = {
            "model": model,
            "n": len(frame),
            "binders": int(binders.sum()),
            "pearson": float(pearsonr(frame.affinity, scores).statistic),
            "spearman": float(spearmanr(frame.affinity, scores).statistic),
            "mae": float(mean_absolute_error(frame.affinity, scores)),
            **classification(binders.to_numpy(), scores.to_numpy()),
        }
        for metric in ["pearson", "spearman"]:
            expected = reference.loc[reference.model.eq(model) & reference.metric.eq(metric), "estimate"].item()
            np.testing.assert_allclose(row[metric], expected, atol=1e-12, rtol=0)
        rows.append(row)
    return rows


def structure_v5cf_results(root: Path) -> dict:
    """Recompute latest Joint-A2 v5 clash-free PrismMHC-AA full-complex metrics and timings."""
    directory = root / "nmi_update_20261210/structure_v5cf"
    model_files = [
        ("PrismMHC-AA", "per_complex_v5_clashfree.jsonl"),
        ("AlphaFold3", "per_complex_af3.jsonl"),
        ("MHC-Fine", "per_complex_mhcfine.jsonl"),
        ("AF2-finetune", "per_complex_af2ft.jsonl"),
        ("tFold-pMHC", "per_complex_tfold.jsonl"),
        ("PANDORA", "per_complex_pandora.jsonl"),
    ]
    parsed = {}
    post2021_rows = []
    for label, filename in model_files:
        records = [json.loads(line) for line in (directory / filename).read_text(encoding="utf-8").splitlines() if line.strip()]
        p37 = [r for r in records if "post_af3" in r.get("cohorts", []) and r["pdb_id"] not in ("8ESA", "8ESB")]
        assert len(p37) == 37, f"{label}: expected 37 post-2021 complexes, got {len(p37)}"
        parsed[label] = {r["pdb_id"]: r for r in p37}
        clash_free = [(r["if20"] == 0 and r["pep20"] == 0) for r in p37]
        joint_acc = [(r["ca"] < 1.0 and r["if20"] == 0 and r["pep20"] == 0) for r in p37]
        entry = {
            "model": label,
            "n": 37,
            "ca_median": float(np.median([r["ca"] for r in p37])),
            "heavy_median": float(np.median([r["hv"] for r in p37])),
            "irmsd_median": float(np.median([r["irmsd"] for r in p37])),
            "dockq_pep_median": float(np.median([r["dockq_pep"] for r in p37])),
            "dockq_pep_mean": float(np.mean([r["dockq_pep"] for r in p37])),
            "ilddt_median": float(np.median([r["ilddt"] for r in p37])),
            "ilddt_mean": float(np.mean([r["ilddt"] for r in p37])),
            "mhc_bb180_median": float(np.median([r["mbb_180"] for r in p37])),
            "mhc_sc_median": float(np.median([r["msc_sym"] for r in p37])),
            "ca_lt1_zero_clash_pct": float(100.0 * np.mean(joint_acc)),
            "clash_free_pct": float(100.0 * np.mean(clash_free)),
        }
        if label == "PrismMHC-AA":
            cf179 = sum(1 for r in records if r["if20"] == 0 and r["pep20"] == 0)
            assert len(records) == 179 and cf179 == 179
            held165 = [r for r in records if "held_out" in r.get("cohorts", []) and r["pdb_id"] not in ("8ESA", "8ESB")]
            assert len(held165) == 165
            entry["union_179_clash_free"] = f"{cf179}/{len(records)}"
            entry["heldout_165_mhc_bb180_median"] = float(np.median([r["mbb_180"] for r in held165]))
            entry["heldout_165_mhc_sc_median"] = float(np.median([r["msc_sym"] for r in held165]))
            entry["heldout_165_pocket_chi1_pct"] = float(
                100.0 * sum(r["m_all_ok"] for r in held165) / sum(r["m_all_tot"] for r in held165)
            )
        post2021_rows.append(entry)

    # Paired Wilcoxon tests vs PrismMHC-AA across the 37 post-2021 complexes
    ours = parsed["PrismMHC-AA"]
    pdbs = sorted(ours)
    paired_vs_ours = {}
    for label in [m for m, _ in model_files if m != "PrismMHC-AA"]:
        other = parsed[label]
        paired_vs_ours[label] = {
            metric: float(wilcoxon([ours[p][metric] - other[p][metric] for p in pdbs], alternative="two-sided").pvalue)
            for metric in ("ca", "hv", "irmsd", "mbb_180", "dockq_pep", "ilddt")
        }

    # Check held-out 165 win count vs AlphaFold3 on 180-residue MHC groove backbone
    ours_all = {r["pdb_id"]: r for r in (json.loads(l) for l in (directory / "per_complex_v5_clashfree.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    af3_all = {r["pdb_id"]: r for r in (json.loads(l) for l in (directory / "per_complex_af3.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    held_ids = sorted(p for p, r in ours_all.items() if "held_out" in r.get("cohorts", []) and p not in ("8ESA", "8ESB"))
    groove_wins_vs_af3 = sum(1 for p in held_ids if ours_all[p]["mbb_180"] < af3_all[p]["mbb_180"])
    assert groove_wins_vs_af3 == 158

    # L40S warm runtime summary
    timing = json.loads((directory / "timing/V5_FAST_LATENCY_L40S.json").read_text(encoding="utf-8"))
    b1 = timing["end_to_end_by_batch_size"]["1"]
    b8 = timing["end_to_end_by_batch_size"]["8"]
    runtime = {
        "gpu": timing["gpu"],
        "af3_reference_s": timing["af3_l40s_reference_s"],
        "b1_e2e_median_s": b1["e2e_median_s"],
        "b1_speedup_vs_af3": b1["speedup_e2e_median_vs_af3_30_956s"],
        "b8_e2e_per_complex_s": b8["e2e_per_complex_s"],
        "b8_speedup_vs_af3": b8["speedup_e2e_vs_af3_30_956s"],
        "b8_peak_vram_gb": b8["peak_vram_gb"],
    }

    # ProLIF pH 7.4 backbone H-bond F1 on post-2021 cohort
    prolif = json.loads((directory / "prolif/PROLIF_SUMMARY.json").read_text(encoding="utf-8"))
    prolif_stats = json.loads((directory / "prolif/PROLIF_PAIRED_STATS.json").read_text(encoding="utf-8"))
    prolif_post = prolif["summary"]["post2021_37"]
    prolif_paired_bb = prolif_stats["post2021_37"]["v5cf_vs_af3"]["hbond_bb"]
    prolif_ours_f1 = float(prolif_post["v5cf_joint"]["hbond_bb"]["f1"])
    prolif_af3_f1 = float(prolif_post["af3"]["hbond_bb"]["f1"])
    prolif_p = float(prolif_paired_bb["p"])
    assert abs(prolif_ours_f1 - 0.7678) < 1e-4
    assert abs(prolif_af3_f1 - 0.7030) < 1e-4
    assert abs(prolif_p - 0.00984) < 1e-4

    return {
        "post2021_37": post2021_rows,
        "paired_wilcoxon_vs_ours_post2021_37": paired_vs_ours,
        "heldout_165_groove_wins_vs_af3": f"{groove_wins_vs_af3}/165",
        "runtime_l40s": runtime,
        "prolif_post2021_backbone_hb_f1": {
            "PrismMHC-AA_micro_f1": prolif_ours_f1,
            "AlphaFold3_micro_f1": prolif_af3_f1,
            "PrismMHC-AA_per_complex_mean_f1": float(prolif_paired_bb["v5cf_mean"]),
            "AlphaFold3_per_complex_mean_f1": float(prolif_paired_bb["cmp_mean"]),
            "paired_wilcoxon_p": prolif_p,
        },
    }


def structure_legacy_results(root: Path) -> list[dict]:
    """Archived S250 peptide-only benchmark verification from Data_3 (manuscript-2026-11-16)."""
    directory = root / "Data_3/current_figure/analysis"
    frame = read(directory / "paired_target_measurements.csv")
    reference = read(directory / "paired_comparisons.csv")
    ours = frame.loc[frame.model.eq("ours")].set_index("pdb_id").sort_index()
    assert len(ours) == 37
    rows = []
    for model, records in frame.groupby("model", sort=False):
        paired = records.set_index("pdb_id").reindex(ours.index)
        assert len(records) == 37 and paired[["ca", "allatom", "seconds"]].notna().all().all()
        row = {"model": model, "n": 37}
        for metric in ["ca", "allatom", "seconds"]:
            row[metric + "_median"] = float(paired[metric].median())
            if model != "ours":
                p = float(wilcoxon(ours[metric] - paired[metric], alternative="two-sided").pvalue)
                expected = reference.loc[reference.model.eq(model) & reference.metric.eq(metric), "paired_wilcoxon_p"].item()
                np.testing.assert_allclose(p, expected, atol=1e-12, rtol=0)
                row[metric + "_paired_wilcoxon_p"] = p
        row["median_target_paired_speedup"] = float((paired.seconds / ours.seconds).median())
        rows.append(row)
    return rows


def contact_timing_results(root: Path) -> dict:
    """Verify end-to-end NVIDIA L40S FP16 and FP32/TF32 Contact throughput records."""
    path = root / "nmi_update_20261210/contact_timing/timing_e2e_l40s_tf32_fp16.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    fp16_b8 = data["fp16"]["atlas_batch_scaling_10backbones"]["8"]["groove34"]
    fp16_b8_full = data["fp16"]["atlas_batch_scaling_10backbones"]["8"]["full180"]
    fp32_b8 = data["fp32_tf32"]["atlas_batch_scaling_10backbones"]["8"]["groove34"]
    assert abs(fp16_b8["ms_per_complex"] - 52.00636442191353) < 1e-6
    return {
        "gpu": data["fp16"]["gpu"],
        "fp16_b8_groove34_ms_per_complex": fp16_b8["ms_per_complex"],
        "fp16_b8_groove34_speedup_vs_af3": fp16_b8["speedup_vs_af3_30_956s"],
        "fp16_b8_peak_vram_gb": fp16_b8["peak_vram_gb"],
        "fp16_b8_full180_ms_per_complex": fp16_b8_full["ms_per_complex"],
        "fp32_tf32_b8_groove34_ms_per_complex": fp32_b8["ms_per_complex"],
        "fp16_replay_union_fp_ap": data["fp16"]["replay_109_structures"]["ap_fresh"]["Union_FP"],
        "fp16_replay_heavy45_ap": data["fp16"]["replay_109_structures"]["ap_fresh"]["Heavy45"],
    }


def imm_results(root: Path) -> dict:
    directory = root / "Data_6"
    reproduction = directory / "reproduction"
    spec = importlib.util.spec_from_file_location("prism_released_imm", reproduction / "imm_ensemble.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _, ensemble = module.read_spec(directory / "ensemble.json")
    result = {"cohorts": [], "patient_metrics": {}}
    for cohort in ["Mix", "P", "Patients"]:
        pairs = read(reproduction / f"{cohort}_pairs.csv.gz")
        scores = module.combine_logits(np.load(reproduction / f"{cohort}_member_logits.npy"), ensemble)
        if cohort == "Patients":
            assignments = read(reproduction / "Patients_assignments.csv.gz", dtype={"patient": str})
            scored = module.aggregate_patients(assignments, pairs, scores)
            keys = ["patient", "peptide"]
        else:
            scored = pairs.assign(score=scores)
            keys = ["peptide", "allele"]
        reference = read(directory / f"application/{cohort}_scores.csv.gz", dtype={"patient": str})
        joined = reference[keys + ["label", "PrismMHC-IMM"]].merge(
            scored[keys + ["score"]], on=keys, how="left", validate="one_to_one", sort=False
        )
        assert len(scored) == len(reference) and joined.score.notna().all()
        maximum_error = float(np.max(np.abs(joined.score - joined["PrismMHC-IMM"])))
        assert maximum_error < 1e-12
        result["cohorts"].append(
            {
                "cohort": cohort,
                "n": len(joined),
                "positive": int(joined.label.sum()),
                "maximum_score_error": maximum_error,
                **classification(joined.label.to_numpy(), joined.score.to_numpy()),
            }
        )
        if cohort == "Patients":
            assert len(joined) == 243764 and joined.label.sum() == 100 and joined.patient.nunique() == 70
            per_patient = []
            top20_evaluated = 0
            for patient, group in joined.groupby("patient", sort=False):
                ranked = group.sort_values("score", ascending=False, kind="stable")
                positive = int(group.label.sum())
                top20_evaluated += min(20, len(ranked))
                row = {
                    "patient": patient,
                    "positive": positive,
                    "ap": float(average_precision_score(group.label, group.score)) if positive else None,
                    "top1_hit": int(ranked.iloc[0].label) if positive else 0,
                }
                for k in [20, 34, 50, 100]:
                    row[f"hits{k}"] = int(ranked.iloc[:k].label.sum())
                per_patient.append(row)
            patient_frame = pd.DataFrame(per_patient)
            positive_frame = patient_frame.loc[patient_frame.positive.gt(0)]
            multi_frame = patient_frame.loc[patient_frame.positive.ge(2)]
            assert len(positive_frame) == 53 and len(multi_frame) == 20
            metrics = {
                "patients": 70,
                "positive_patients": 53,
                "multi_neoantigen_patients": 20,
                "mean_ap": float(positive_frame.ap.mean()),
                "median_ap": float(positive_frame.ap.median()),
                "top1_capture_count": int(positive_frame.top1_hit.sum()),
                "top1_capture_pct": float(100.0 * positive_frame.top1_hit.mean()),
                "nns20": float(top20_evaluated / patient_frame["hits20"].sum()),
                "success34": int(positive_frame["hits34"].gt(0).sum()),
                "success34_pct": float(100.0 * positive_frame["hits34"].gt(0).mean()),
                "polyspecific_2hit_at_100": int(multi_frame["hits100"].ge(2).sum()),
            }
            for k, expected in [(20, 53), (50, 73), (100, 86)]:
                metrics[f"hits{k}"] = int(patient_frame[f"hits{k}"].sum())
                metrics[f"success{k}"] = int(positive_frame[f"hits{k}"].gt(0).sum())
                assert metrics[f"hits{k}"] == expected
            np.testing.assert_allclose(metrics["mean_ap"], 0.2667157655467254, atol=1e-12, rtol=0)
            result["patient_metrics"] = metrics
    return result


def borch_survival_results(root: Path) -> dict:
    borch_dir = root / "nmi_update_20261210/borch_survival"
    res = evaluate_borch(borch_dir)
    imm_rank = next(r for r in res["allele_rank_protocol"] if r["model"] == "PrismMHC-IMM")
    assert abs(imm_rank["os"]["hr"] - 0.5457) < 1e-3
    assert abs(imm_rank["os"]["logrank_p"] - 0.0398) < 1e-3
    assert abs(imm_rank["pfs"]["hr"] - 0.4965) < 1e-3
    assert abs(imm_rank["pfs"]["logrank_p"] - 0.0108) < 1e-3
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data/supplementary_data")
    parser.add_argument(
        "--section",
        choices=["all", "el", "ba", "structure", "structure_legacy", "contact_timing", "imm", "borch_survival"],
        default="all",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    data_root = args.data_dir.resolve()
    has_nmi = (data_root / "nmi_update_20261210").is_dir()

    if args.section == "all":
        selected = {
            "el": el_results,
            "ba": ba_results,
            "structure": structure_v5cf_results if has_nmi else structure_legacy_results,
            "imm": imm_results,
        }
        if has_nmi:
            selected["contact_timing"] = contact_timing_results
            selected["borch_survival"] = borch_survival_results
    else:
        dispatch = {
            "el": el_results,
            "ba": ba_results,
            "structure": structure_v5cf_results if has_nmi else structure_legacy_results,
            "structure_legacy": structure_legacy_results,
            "contact_timing": contact_timing_results,
            "imm": imm_results,
            "borch_survival": borch_survival_results,
        }
        selected = {args.section: dispatch[args.section]}

    result = {"status": "PASS", "sections": {name: fn(data_root) for name, fn in selected.items()}}
    content = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content, encoding="utf-8")
    print(content)


if __name__ == "__main__":
    main()
