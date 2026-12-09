# Reproducing the Manuscript Results

This repository supports full CPU numerical reproduction of the published main, Extended Data and Supplementary benchmark tables from fixed predictions and stored member logits, without downloading large upstream ESM-C/ESM-2 checkpoints or running a GPU.

## 1. Environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-reproduction.txt
```

Core reproduction uses Python 3.11 with `numpy`, `pandas`, `scipy` and `scikit-learn`.

## 2. Download and Verify Release Data

```bash
python scripts/fetch_release_data.py
python scripts/verify_data.py
```

By default, `fetch_release_data.py` downloads, verifies archive SHA256 checksums, and unpacks both versioned releases beneath `data/supplementary_data/`:

- `manuscript-2026-11-16`: Supplementary Data 1–6 (`1,353` files verified by `data/RELEASE_MANIFEST.json`).
- `manuscript-2026-12-10`: NMI manuscript update bundle (`50` files verified by `data/RELEASE_MANIFEST_20261210.json`), containing Joint-A2 v5 clash-free structure/timing/ProLIF evaluations, Contact FP16 L40S timings, AS4.3 HLA-B\*27:05/B\*27:09 (D116H) reports/PDBs, Borch/IMPROVE 70-patient survival data, and ablation summaries.

To fetch a single release explicitly:

```bash
python scripts/fetch_release_data.py --tag manuscript-2026-11-16
python scripts/fetch_release_data.py --tag manuscript-2026-12-10
```

## 3. Main & Extended Data Numerical Verification

Run all CPU checks in one command:

```bash
python scripts/reproduce_results.py --output outputs/results.json
```

Or run individual sections:

```bash
python scripts/reproduce_results.py --section el
python scripts/reproduce_results.py --section ba
python scripts/reproduce_results.py --section structure
python scripts/reproduce_results.py --section contact_timing
python scripts/reproduce_results.py --section imm
python scripts/reproduce_results.py --section borch_survival
python scripts/reproduce_results.py --section structure_legacy
```

### Verified populations and checks

- **`el` (Fig. 2; Extended Data Table 1)**: Recomputes pooled AUROC, AP, PPV@n, mean allele AP and median allele AP on the source-clean 63-allele benchmark (`168,086` pairs, `6,146` ligands; PrismMHC-EL AUROC `0.926`, pooled AP `0.627`, PPV@n `0.616`, mean allele AP `0.657`, median allele AP `0.638`) and checks the matched 55-allele common subset (`143,546` pairs, `5,277` ligands) against `Data_2/EL/pooled_tests_20261109/pooled_common_metrics.csv` within `1e-12`.
- **`ba` (Extended Data Fig. 1; Supplementary Table 8)**: Recomputes Pearson *r*, Spearman ρ, MAE, AUROC@500 nM and AP@500 nM on the 1,541-pair, 32-allele common held-out IEDB benchmark (`580` binders at IC50 ≤ 500 nM; PrismMHC-BA Pearson `0.660`, Spearman `0.654`, AP@500 nM `0.749`) and checks every comparator against the stored table within `1e-12`.
- **`structure` (Fig. 4; Extended Data Fig. 5; Extended Data Table 2b; Supplementary Tables 13–17)**: Recomputes all six structural models on the 37 post-2021 crystal complexes (`nmi_update_20261210/structure_v5cf/`): PrismMHC-AA median Cα `0.682 Å`, heavy L-RMSD `1.629 Å`, CAPRI iRMSD `0.495 Å` (*P* = `0.013` vs AlphaFold3 `0.620 Å`), DockQ-pep `0.826` (mean `0.777`), iLDDT `0.836` (mean `0.824`), 180-residue MHC groove BB-180 `0.391 Å` (vs AF3 `0.528 Å`), pocket MHC SC `0.975 Å`, `64.9%` Cα < 1 Å with 0 clashes (`100%` clash-free); verifies `179/179` clash-free union, `158/165` held-out groove wins vs AF3 (`0.375` vs `0.530 Å`), L40S warm runtime `0.876 s` (`B=1`, `35.4×`) and `0.424 s` (`B=8`, `2.68 GB` VRAM, `73.1×`), and ProLIF pH 7.4 backbone H-bond F1 (`0.768` vs AF3 `0.703`, *P* = `0.0098`).
- **`structure_legacy`**: Preserves exact verification of the archived `Data_3` S250 peptide-only tables shipped in `manuscript-2026-11-16`.
- **`contact_timing` (Fig. 5d; Supplementary Section 5.2)**: Verifies end-to-end NVIDIA L40S FP16 batched throughput (`52.0 ms/complex` at `B=8` across all 11 backbones and 30 heads, `595×` faster than AF3 GPU, `9.23 GB` VRAM) and FP32/TF32 replay metrics.
- **`imm` (Figs. 6–7; Extended Data Table 3; Supplementary Tables 21–25)**: Replays six-member weighted probability aggregation from stored logits on Mix (`49,393` pairs, `2,471` positives, AP `0.438`), EL+ presented ligands (`2,005` pairs, `401` positives, AP `0.299`) and harmonized NCI/TESLA/HiTIDE patients (`243,764` candidates, `100` validated neoantigens, `70` patients, `53` positive-bearing patients; mean patient AP `0.267`, median `0.127`, Hits@20/50/100 `53/73/86`, Success@20/34/50/100 `34/37/44/47`, Top-1 capture `24.5%` [`13/53`], NNS@20 `25.6`, poly-specific ≥2-hit at 100 `20/20`), checking max score error `< 1e-12`.
- **`borch_survival` (Extended Data Fig. 7)**: Recomputes external survival stratification on the 70-patient Borch/IMPROVE ICB cohort (`29,484` candidate pMHCs, `29,216` unique pairs, `23` HLA-A/B alleles) using within-allele `%Rank` and per-peptide max deduplication (`OS HR = 0.546`, log-rank *P* = `0.0398`, median `22.8` vs `8.5` months; `PFS HR = 0.497`, log-rank *P* = `0.0108`, median `5.8` vs `3.1` months; cross-allele drift `1.79×` vs up to `74.2×` external), plus raw-sum sensitivity, tumour-type strata (`MM`, `mUC`, `RH`) and TMB.

Standalone Borch/IMPROVE command:

```bash
python scripts/evaluate_borch_survival.py --output outputs/borch_survival.json
```

## 4. Detailed Bootstrap, Contact & IMM Interval Replays

```bash
# Contact 84/83-complex metrics and 1,000-resample query-cluster CIs (auto-compiles C++17 cluster_metrics.cpp)
python data/supplementary_data/Data_4/reproduction/verify_current.py

# IMM frozen six-member reproduction and 168-patient interval / permutation replay
python data/supplementary_data/Data_6/reproduction/reproduce.py
python data/supplementary_data/Data_6/expert_revision_20261116/replay_intervals.py
```

Full pooled bootstrap regeneration options for IMM (`5,000` current / `10,000` historical draws):

```bash
python data/supplementary_data/Data_6/expert_revision_20261116/replay_intervals.py --regenerate-current
python data/supplementary_data/Data_6/expert_revision_20261116/replay_intervals.py --regenerate-historical
```

| Detailed uncertainty / provenance analysis | Location under `data/supplementary_data/` |
|---|---|
| EL paired peptide-cluster bootstrap & ablations | `Data_2/EL/pooled_tests_20261109/`, `nmi_update_20261210/ablations/` |
| BA pooled correlation CIs & Hamming exclusions | `Data_2/current_figure/ba/` |
| Joint-A2 v5 clash-free structure, timing, ProLIF & 165/179 audits | `nmi_update_20261210/structure_v5cf/` (archived S250 in `Data_3/`) |
| Contact metrics, paired query-cluster CIs & FP16 timing | `Data_4/reproduction/verify_current.py`, `nmi_update_20261210/contact_timing/` |
| pMHC atlas, TCR DBSCAN clustering, AS4.3 D116H & Voronota-LT attention | `Data_5/`, `nmi_update_20261210/as43_b2709/` |
| IMM, patient prioritization & Borch/IMPROVE survival | `Data_6/expert_revision_20261116/`, `nmi_update_20261210/borch_survival/` |

## 5. Unit Tests

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

Package configuration, API/web helpers, archive safety, manifest verification and survival math tests run immediately without checkpoints; checkpoint fixture tests automatically skip when optional large weights under `assets/` are not installed.
