# Third-Party Software, Models and Scientific Data Provenance

PrismMHC source code in this repository is licensed under the [MIT License](LICENSE). All upstream foundation models, third-party libraries, benchmark comparators and public scientific datasets retain the licences and terms of their respective providers.

## Software and Model Dependencies

- **Protein language models**: ESM-C (`esmc_300m`, `esmc_600m`, EvolutionaryScale) and ESM-2 (`esm2_t12_35M_UR50D`, Meta FAIR). Upstream model weights and `esm` library usage remain subject to EvolutionaryScale and Meta licence terms.
- **Side-chain packing**: PIPPack (Randolph & Kuhlman, *Proteins* 2024) is referenced as an external frozen encoder dependency in PrismMHC-AA Stage 3 (`structure_joint/stage3_pippack_v3.py`, `structure_joint/prismmhc_fast_engine.py`).
- **Core Python & C++ scientific stack**: PyTorch, PyTorch Lightning, TorchMetrics, NumPy, pandas, SciPy, scikit-learn, Biopython, Transformers, PyYAML, FastAPI, Uvicorn, Pydantic, ProLIF (chemical interaction fingerprints), Voronota-LT (interfacial apolar contact area tessellation), and PDB2PQR (electrostatic preparation).
- **Web 3D visualization**: `src/prismmhc/static/vendor/3Dmol-min.js` bundles 3Dmol.js (BSD-3-Clause, Nicholas Rego & David Koes, University of Pittsburgh).
- **External benchmark comparators**: NetMHCpan-4.1, MHCflurry-2.0/2.2, MixMHCpred-3.0, MuNIS, TransPHLA, BigMHC, MHCnuggets-2.4, ImmuneApp-EL/BA/Neo, PRIME-2.1, IEDB-Calis, ImmunoStruct, AlphaFold3, Boltz-2, MHC-Fine, AF2-finetune, tFold-pMHC, PANDORA and PepBridge. Comparator predictions are included solely as frozen evaluation records under matched public benchmark protocols.

## Scientific Datasets

- **Training & benchmark sources**: Protein Data Bank (PDB), Immune Epitope Database (IEDB), SysteMHC Atlas, VDJdb, McPAS-TCR, NetMHCpan public datasets, MuNIS benchmark, MHC-Bench, ImmunoStruct benchmark, harmonized NCI / TESLA / HiTIDE clinical neoantigen cohorts, and the public Borch/IMPROVE 2024 immune-checkpoint blockade survival cohort (as distributed with Borch et al., *Front Immunol* 2024 and Givechian et al., *Nat Mach Intell* 2026).
- **Provenance & patient identifiers**: All clinical tables retain only the de-identified public cohort identifiers supplied by the originating studies. Dataset-specific provenance, overlap filtering rules and checksums are archived in Supplementary Data 1–6 (`manuscript-2026-11-16`) and the supplemental update bundle (`manuscript-2026-12-10`).
