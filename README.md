# PrismMHC

Official source code, inference pipelines and benchmark reproduction suite for:

> **Antigen presentation supervision enables cross-scale representation learning for peptide–MHC modelling and multimodal neoantigen prioritization**  
> Chuanxi Xu<sup>1,#</sup>, Guanqiao Zhang<sup>1,#</sup>, Yuxuan Yang<sup>1</sup>, Yangwei Jiang<sup>1</sup>, Yue Wang<sup>1</sup> and Ruhong Zhou<sup>1,2,3,4,\*</sup>  
> <sup>1</sup>College of Physics, Institute of Quantitative Biology, and College of Life Sciences, Zhejiang University, Hangzhou, China  
> <sup>2</sup>Zhejiang Key Laboratory of Cell and Molecular Intelligent Design and Development, Zhejiang University, Hangzhou, China  
> <sup>3</sup>The First Affiliated Hospital, School of Medicine, Zhejiang University, Hangzhou, China  
> <sup>4</sup>Department of Chemistry, Columbia University, New York, NY, USA  
> <sup>#</sup>Equal contribution · <sup>\*</sup>Correspondence: `rhzhou@zju.edu.cn`

---

## Overview

**PrismMHC** (*Presentation-guided Representation for Interaction, Structure and Multimodal immunogenicity of MHC-I epitopes*) performs full-backbone adaptation of pretrained ESM-C protein language models (supplemented by ESM-2-35M in sequence ensembles) on **40,464,223 single-allele** and **339,828 multi-allele** peptide–MHC-I records spanning **192 sequence-resolved HLA-I alleles** (62 HLA-A, 100 HLA-B, 28 HLA-C and 2 HLA-E). Freezing these adapted representations enables five cross-scale modules:

| Module | Task | Key Reported Performance |
|---|---|---|
| **PrismMHC-EL** | Pan-allele eluted-ligand presentation (5-member ensemble, RSAP + focal/BCE) | 63 HLA-I alleles: **0.926** AUROC, **0.627** pooled AP, **0.616** PPV@n, **0.657** mean allele AP (**0.691** on 22 low-count alleles; **0.576** AP at Hamming > 3) |
| **PrismMHC-BA** | Quantitative IC50 binding affinity (6-member ensemble on `1 − ln(IC50)/ln(50,000)`) | 1,541 held-out IEDB pairs (32 alleles, 580 binders): **0.660** Pearson *r*, **0.654** Spearman ρ, **0.749** AP@500 nM (**0.693** *r* at Hamming > 3) |
| **PrismMHC-AA** | Sub-second, MSA-free joint all-atom pMHC-I complex modelling (peptide + 180-residue α1–α2 groove + 59 pocket side chains, clash-free torsion resolution) | 37 post-2021 crystals: **0.682 Å** Cα, **1.629 Å** heavy L-RMSD, **0.495 Å** CAPRI iRMSD (*P* = 0.013 vs AF3), **0.826** DockQ-pep, **0.836** iLDDT, **0.391 Å** MHC BB-180, **179/179 (100%)** clash-free, **0/11,121** covalent outliers; **0.876 s** (`B=1`, **35.4×** AF3) and **0.424 s** (`B=8`, **2.68 GB** VRAM, **73.1×** AF3) on NVIDIA L40S |
| **PrismMHC-Contact** | Coordinate-free residue-pair chemical interaction decoding (6 channels from adapted attention + descriptors) | 84/83 crystal complexes: **0.934** heavy-atom AP, **0.890** ProLIF union-fingerprint AP (**+0.118** vs AF3), **91.6%** complexes AP ≥ 0.80, groove map Spearman ρ = **0.93**; **52.0 ms/complex** (`B=8` FP16, **595×** AF3 GPU) |
| **PrismMHC-IMM** | Prior-guided bounded-residual (`|r| ≤ 0.5`) 6-view multimodal immunogenicity & clinical prioritization | Screening AP **0.438** (81 alleles), EL+ AP **0.299** (16 alleles); 70-patient NCI/TESLA/HiTIDE mean patient AP **0.267**, **53%** top-20 / **86%** top-100 recovery, **24.5%** Top-1 capture, NNS@20 **25.6**; Borch/IMPROVE external survival **OS HR = 0.55** (*P* = 0.040), **PFS HR = 0.50** (*P* = 0.011), **1.8×** cross-allele drift |

---

## Quickstart: Reproduce All Reported Benchmarks (CPU)

Full numerical verification of EL, BA, Joint-A2 v5 clash-free PrismMHC-AA structure/timing/ProLIF, Contact FP16 timing, IMM/patient prioritization, and Borch/IMPROVE external survival requires only Python 3.11 and CPU packages (`numpy`, `pandas`, `scipy`, `scikit-learn`):

```bash
python -m pip install -r requirements-reproduction.txt
python scripts/fetch_release_data.py
python scripts/verify_data.py
python scripts/reproduce_results.py --output outputs/results.json
```

`scripts/fetch_release_data.py` downloads, SHA256-verifies and installs both versioned data releases under `data/supplementary_data/`:
- [`manuscript-2026-11-16`](https://github.com/xcx319/PrismMHC/releases/tag/manuscript-2026-11-16): Supplementary Data 1–6, fixed predictions, Contact decoder checkpoints, six-member IMM weights and fitted preprocessing (`1,353` verified files).
- [`manuscript-2026-12-10`](https://github.com/xcx319/PrismMHC/releases/tag/manuscript-2026-12-10): Supplemental NMI manuscript update bundle containing Joint-A2 v5 clash-free 179-complex evaluations, L40S batch-scaling timings, pH 7.4 ProLIF summaries, showcase PDBs, Contact FP16 L40S timings, AS4.3 HLA-B\*27:05/B\*27:09 (D116H) reports/PDBs, Borch/IMPROVE 70-patient survival tables, and ablation summaries (`50` verified files).

See [REPRODUCTION.md](REPRODUCTION.md) for section-specific commands, Contact C++17 bootstrap replay, 168-patient IMM interval/permutation replay, and standalone Borch/IMPROVE survival scripts.

---

## Installation & Modular Inference CLI / Web Workbench

Install the `prismmhc` Python package together with model inference and optional local Web/HTTP dependencies:

```bash
python -m pip install -e ".[models,web]"
```

Once packaged model assets are placed under `assets/` (or pointed to via `PRISMMHC_ASSETS`), run CLI or local Web inference:

```bash
python -m prismmhc check
python -m prismmhc alleles --output results/alleles.txt
python -m prismmhc binding --input examples/pairs.csv --output results/binding.csv --device cuda:0
python -m prismmhc structure --input examples/pairs.csv --output results/structure.pdb --device cuda:0
python -m prismmhc contacts --input <contacts_features.npz> --output results/contacts.csv --device cpu
python -m prismmhc imm --input <imm_features.npz> --output results/imm.csv --device cpu
python -m prismmhc web --host 127.0.0.1 --port 8848 --device cuda:0
```

To build the C++17 IEEE-FP64 sparse-Hessian geometry solver (`libfastgeom.so`) used by the accelerated Joint-A2 v5 PrismMHC-AA engine (`structure_joint/prismmhc_fast_engine.py`):

```bash
cd structure_joint && make
```

Availability and external checkpoint registries for each module are detailed in [MODEL_AVAILABILITY.md](MODEL_AVAILABILITY.md).

---

## Repository Structure

```text
PrismMHC/
├── src/prismmhc/               # Installable 5-module inference package (CLI, Python API, FastAPI/3Dmol Web UI)
│   ├── binding/                # 5-member EL & 6-member BA sequence ensemble inference
│   ├── structure/              # Modular PrismMHC-AA flow, side-chain & geometry primitives
│   ├── contacts/               # 10-backbone / 30-head gated MLP interaction decoder
│   ├── immunogenicity/         # 6-member bounded-residual (|r| <= 0.5) multi-view IMM ensemble
│   └── static/                 # Local interactive Web workbench (3Dmol.js viewer)
├── structure_joint/            # Latest PrismMHC-AA Joint-A2 v5 clash-free pipeline + C++ FP64 geometry solver
│   ├── model_a2.py             # Joint 180-residue groove + peptide Pair/IPA & conditional flow matching
│   ├── stage2_joint*.py        # Coupled MHC groove/59-pocket side-chain & AR peptide side-chain refinement
│   ├── stage3_pippack_v3.py    # Batched de novo + masked PIPPack K=33 & calibrated gain network
│   ├── resolve_iface_clashes_torsion.py  # Pure torsion-space zero-clash resolver (<2.0 A)
│   ├── fast_geom_cpp.cpp       # C++17 FP64 sparse-Hessian damped Gauss-Newton solver (+ Makefile)
│   ├── prismmhc_fast_engine.py # Accelerated B=1..32 NVIDIA L40S inference engine (0.424 s/complex at B=8)
│   └── bench_*.py              # Full-complex 179-structure, ProLIF pH 7.4 and L40S throughput benchmarks
├── pmhcuni/                    # Sequence backbone training, RSAP pooling, focal loss & mechanistic interpretability
├── training.py / training_v2.py / predict.py / evaluate.py / explain.py  # Sequence training & saliency CLIs
├── config/models.json          # Exact 10-backbone EL (5) & BA (6) ensemble weights (Supplementary Table 2)
├── scripts/
│   ├── fetch_release_data.py   # Versioned GitHub Release downloader with SHA256 verification
│   ├── verify_data.py          # Manifest checksum verifier for installed scientific data
│   ├── reproduce_results.py    # End-to-end CPU reproduction of main & Extended Data benchmarks
│   ├── evaluate_borch_survival.py   # Borch/IMPROVE 70-patient KM, log-rank & Cox survival analysis
│   ├── score_borch_shard.py    # GPU inference pipeline for Borch/IMPROVE cohort scoring
│   ├── benchmark_contact_e2e_l40s.py # L40S FP32/TF32 & FP16 Contact throughput benchmark (52 ms/complex)
│   └── as43_b2709/             # AS4.3 HLA-B*27:05 / HLA-B*27:09 (D116H) cross-scale analysis scripts
├── tests/                      # Unit tests for package config, web helpers, archive safety & survival stats
├── validation/                 # Verified CPU reproduction reports and environment records
├── REPRODUCTION.md             # Detailed benchmark, bootstrap & survival reproduction guide
├── MODEL_AVAILABILITY.md       # Per-module artifacts, ensemble specs and checkpoint registries
├── FIGURES.md                  # Manuscript Main/Extended Data figure map & archived figure bundle guide
├── THIRD_PARTY.md              # Third-party software, model & dataset provenance
└── LICENSE                     # MIT License
```

---

## Data, Figures and Versioned Releases

- **Supplementary Data 1–6 & lightweight weights**: [`manuscript-2026-11-16`](https://github.com/xcx319/PrismMHC/releases/tag/manuscript-2026-11-16)
- **Supplemental NMI benchmark update (Joint-A2 v5, Borch/IMPROVE, AS4.3, Contact FP16, ablations)**: [`manuscript-2026-12-10`](https://github.com/xcx319/PrismMHC/releases/tag/manuscript-2026-12-10)
- **Archived figure source bundle**: [`figures-2026-11-16`](https://github.com/xcx319/PrismMHC/releases/tag/figures-2026-11-16) (see [FIGURES.md](FIGURES.md) for the NMI 7 Main + 7 Extended Data figure mapping)

---

## Citation

If you use PrismMHC in your research, please cite:

```bibtex
@article{xu2026prismmhc,
  title   = {Antigen presentation supervision enables cross-scale representation learning for peptide--MHC modelling and multimodal neoantigen prioritization},
  author  = {Xu, Chuanxi and Zhang, Guanqiao and Yang, Yuxuan and Jiang, Yangwei and Wang, Yue and Zhou, Ruhong},
  year    = {2026},
  note    = {Code and data available at https://github.com/xcx319/PrismMHC}
}
```

---

## Licence

PrismMHC source code in this repository is released under the [MIT License](LICENSE). Upstream foundation models, third-party packages and external benchmark datasets retain the licences of their respective providers; see [THIRD_PARTY.md](THIRD_PARTY.md).
