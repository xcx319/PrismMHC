# PrismMHC-AA Joint All-Atom Structure Modelling (`structure_joint/`)

This directory contains the latest **PrismMHC-AA** joint peptide–MHC-I all-atom complex modelling implementation reported in the manuscript (Joint-A2 v5 clash-free pipeline):

- **Stage 1 (`model_a2.py`, `losses_a2.py`, `dataset_a2.py`, `dataset_a2_v2.py`)**: 16 pair + 6 IPA blocks (4 recycles) and 4-block conditional flow matching (8 conformers, 16 Heun + 1 Euler integration steps, Cα medoid selection) conditioned on a learned softmax mixture of the last four frozen adapted ESM-C-300M blocks and a canonical 180-residue HLA-I α1–α2 scaffold (nearest-medoid transfer for out-of-library alleles).
- **Stage 2 (`stage2_joint*.py`, `stage2_ar_ensemble.py`, `stage2_v5_extractor.py`, `train_unified_adapter_v5.py`)**: Coupled MHC refinement module predicting 180-residue groove backbone shifts and 59 peptide-contacting MHC side chains, paired with an autoregressive peptide side-chain ensemble, a bounded SE(3)/torsion adapter, and a 32-iteration damped Gauss–Newton geometry solver.
- **Stage 3 (`stage3_pippack_v3.py`, `stage3_train_v3_calibrated.py`, `stage3_v5_fusion_eval.py`, `resolve_iface_clashes_torsion.py`)**: Batched de novo and site-masked frozen PIPPack ensembles combined with a calibrated gain-prediction network over 33 discrete side-chain χ orientations, followed by pure torsion-space local clash resolution (<2.0 Å) guaranteeing zero covalent geometry outliers and 100% clash-free complexes (179/179 curated complexes).
- **Accelerated Inference & FP64 C++ Geometry Solver (`prismmhc_fast_engine.py`, `fast_geometry_solvers.py`, `fast_geom_cpp.cpp`, `Makefile`)**: Mathematically equivalent (<1e-4 Å) single-complex (`B=1`, 0.876 s, 35.4× vs AlphaFold3 GPU) and batched (`B=8`, 0.424 s/complex in 2.68 GB VRAM, 73.1× vs AlphaFold3 GPU) NVIDIA L40S inference engine.
- **Benchmarks (`bench_complex_full_v5.py`, `bench_prolif_v5.py`, `bench_v5_fast_l40s.py`)**: Full-complex evaluation (peptide Cα/L-RMSD, CAPRI iRMSD, DockQ-pep, iLDDT, 180-residue groove BB-180, 59-residue pocket SC, PoseBusters-style validity, pH 7.4 ProLIF interaction F1, and warm L40S batch-scaling throughput).

## Building the C++ FP64 geometry library

```bash
cd structure_joint
make
```

This compiles `fast_geom_cpp.cpp` into `libfastgeom.so` using `g++ -O3 -shared -fPIC -std=c++17`.

## Environment variables

Set the following environment variables when running full GPU inference or benchmarks against locally staged checkpoints and datasets:

- `PRISMMHC_JOINT_ROOT`: directory containing Stage 1–3 model checkpoints (`runs/`), packed scaffold/test inputs, and `checkpoints/pippack_weights/`.
- `PRISMMHC_PIPPACK_WEIGHTS`: optional override path for official PIPPack weights.
- `PRISMMHC_BASELINES_ROOT` / `PRISMMHC_BASELINES_MANIFEST`: optional paths to external baseline PDB/mmCIF predictions (`AlphaFold3`, `MHC-Fine`, `AF2-finetune`, `tFold-pMHC`, `PANDORA`) for `bench_complex_full_v5.py`.
