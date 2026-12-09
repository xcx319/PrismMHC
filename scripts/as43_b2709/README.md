# AS4.3 HLA-B*27:05 / HLA-B*27:09 (D116H) Cross-Scale Analysis

Analysis and inference scripts supporting Extended Data Fig. 3 and Supplementary Table 11 (cross-scale resolution of the ankylosing spondylitis-associated AS4.3 TCR switch across RNASEH2B [P9-Arg], PRPF3 [P9-Lys] and YEIH [P9-Phe] on HLA-B*27:05 and HLA-B*27:09):

- `run_as43_v5cf.py`: runs PrismMHC-AA (Joint-A2 v5 clash-free) on all six peptide–HLA-B*27 complexes.
- `analyze_multiseed.py`: evaluates five-seed paired HLA-B*27:05 -> HLA-B*27:09 ΔCα backbone remodelling (median 1.35 Å on RNASEH2B vs 0.43 Å on PRPF3 and YEIH).
- `compare_6models_common.py`, `compare_6models_geom.py`: crystal accuracy on PDB 7N2P, 7N2R, 7N2Q and 8CX4 (common MHC Cα 1–179 alignment) and paired D116H structural shifts and clash audits (<2.0 Å).
- `compare_6models_prolif.py`: ProLIF pH 7.4 F-pocket interaction analysis (Arg9–Asp116 salt bridge -> cation–π with total H-bonds 7 -> 4 in RNASEH2B; Lys9–His116 3.00 Å H-bond retained in PRPF3).
- `compare_6models_elec.py`: PDB2PQR electrostatic surface preparation for F-pocket comparison.

Set `PRISMMHC_JOINT_ROOT`, `PRISMMHC_AS43_OUT`, `PRISMMHC_PDB_DIR` and (optionally) `PDB2PQR_BIN` before running end-to-end structural inference or comparator audits. Frozen audit summaries and predicted PrismMHC-AA PDBs are archived in the `manuscript-2026-12-10` release under `supplementary_data/nmi_update_20261210/as43_b2709/`.
