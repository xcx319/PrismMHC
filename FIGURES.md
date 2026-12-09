# Manuscript Figures, Extended Data and Source Data Map

The current manuscript (*Nature Machine Intelligence* submission format) is organized into **7 Main Figures**, **7 Extended Data Figures**, **3 Extended Data Tables**, **6 Supplementary Figures** and **25 Supplementary Tables**.

## Main Figures (Figs. 1–7)

| Figure | Topic | Primary Source Data Location |
|---|---|---|
| **Fig. 1** | Overview of the PrismMHC cross-scale framework (adaptation, RSAP, AA/Contact decoders, bounded-residual IMM) | `Data_1/training_coverage_20261106/`, `nmi_update_20261210/structure_v5cf/showcase_pdbs_v5cf/7MKB_*` |
| **Fig. 2** | Antigen presentation performance of PrismMHC-EL (55- & 63-HLA pooled, per-HLA, loci, low-count, lengths, Hamming exclusions) | `Data_2/EL/pooled_tests_20261109/`, `Data_2/current_figure/` |
| **Fig. 3** | Adapted ESM-C representations (8,346-complex UMAP, DBSCAN TCR consolidation) and convergent groove attention across AS4.3 ligands | `Data_5/atlas_corrected_20261106/`, `Data_5/terminology_fig3c_20261109/` |
| **Fig. 4** | Sub-second all-atom pMHC-I complex modelling with PrismMHC-AA (37 post-2021 accuracy, groove BB-180, CAPRI iRMSD/iLDDT, L40S runtime Pareto, PDB 7MKB & 8SBK) | `nmi_update_20261210/structure_v5cf/` (`per_complex_*.jsonl`, `timing/V5_FAST_LATENCY_L40S.json`, `showcase_pdbs_v5cf/`) |
| **Fig. 5** | Direct attention decoding of physical contacts and typed ProLIF chemical fingerprints (84/83 crystals, groove maps, PR frontier, 52 ms FP16 Pareto, PDB 7MKB tracks) | `Data_4/contact/`, `Data_4/figure/`, `nmi_update_20261210/contact_timing/` |
| **Fig. 6** | Immunogenicity screening with PrismMHC-IMM (49,393-pair mixed screening across 81 alleles & 2,005 EL+ presented ligands across 16 alleles) | `Data_6/application/`, `Data_6/expert_revision_20261116/` |
| **Fig. 7** | In silico personalized neoantigen vaccine trial (70 NCI/TESLA/HiTIDE patients, NeoVax k=20 & mRNA-4157 k=34 coverage, cumulative recovery, NNS@20, Top-1 capture, stratified & per-patient AP) | `Data_6/application/`, `Data_6/expert_revision_20261116/` |

## Extended Data Figures & Tables

| Item | Topic | Primary Source Data Location |
|---|---|---|
| **Extended Data Fig. 1** | Quantitative pMHC-I binding-affinity evaluation on 1,541 held-out IEDB measurements (32 HLA-I alleles, per-HLA 18 alleles, Hamming exclusions) | `Data_2/current_figure/ba/` |
| **Extended Data Fig. 2** | Controlled cross-scale ablations across all PrismMHC modules (Frozen → LoRA-top2 → LoRA-top6 → Full-FT, EL components, AA adaptation, Contact attention, IMM `r = 0` prior) | `Data_2/displays/`, `nmi_update_20261210/ablations/`, `Data_3/`, `Data_4/`, `Data_6/` |
| **Extended Data Fig. 3** | Cross-scale resolution of the HLA-B\*27:09 (D116H) switch in AS4.3 (attention conservation, EL/BA collapse, Joint-A2 v5 5-seed ΔCα, F-pocket ProLIF) | `nmi_update_20261210/as43_b2709/`, `scripts/as43_b2709/` |
| **Extended Data Fig. 4** | Raw peptide-to-HLA attention heads tracking Voronota-LT hydrophobic groove contact areas (PDB 4K7F, 11 contacts, Spearman ρ up to 0.87) | `Data_5/terminology_fig3c_20261109/` |
| **Extended Data Fig. 5** | Structural fidelity, pocket side-chain recovery, PoseBusters-style stereochemistry (179-complex 100% clash-free) and ProLIF pH 7.4 F1 of PrismMHC-AA | `nmi_update_20261210/structure_v5cf/` (`per_complex_*.jsonl`, `COMPLEX_BENCH_REPORT.json`, `prolif/`) |
| **Extended Data Fig. 6** | Stratified neoantigen prioritization across NCI, HiTIDE, single-hit and multi-hit clinical subgroups | `Data_6/expert_revision_20261116/` |
| **Extended Data Fig. 7** | External immunotherapy survival validation on the 70-patient Borch/IMPROVE ICB cohort (KM OS/PFS, Cox HRs, cross-HLA drift, tumour types) | `nmi_update_20261210/borch_survival/`, `scripts/evaluate_borch_survival.py` |
| **Extended Data Table 1** | 63-allele HLA-I presentation benchmark and stratification by locus and ligand count | `Data_2/EL/pooled_tests_20261109/` |
| **Extended Data Table 2** | UMAP/DBSCAN TCR-group clustering (a) and 37 post-2021 full-complex structural benchmark & L40S runtime (b) | `Data_5/`, `nmi_update_20261210/structure_v5cf/` |
| **Extended Data Table 3** | Patient-level neoantigen prioritization across 70 NCI/TESLA/HiTIDE patients (mean/median AP, Hits@20/50/100, `r = 0` prior control) | `Data_6/application/`, `Data_6/expert_revision_20261116/` |

## Archived `figures-2026-11-16` Source Bundle

The earlier 10-figure vector/SVG source bundle cited in Data availability remains archived unchanged at [`figures-2026-11-16`](https://github.com/xcx319/PrismMHC/releases/tag/figures-2026-11-16) for full provenance:

```bash
gh release download figures-2026-11-16 --repo xcx319/PrismMHC \
  --pattern PrismMHC_figures_20261116.zip --pattern FIGURE_BUNDLE_SHA256.txt
sha256sum -c FIGURE_BUNDLE_SHA256.txt
unzip PrismMHC_figures_20261116.zip
cd PrismMHC_figures_20261116
python -m pip install -r requirements.txt
python render_all.py
```

All underlying scientific benchmark tables are available across [`manuscript-2026-11-16`](https://github.com/xcx319/PrismMHC/releases/tag/manuscript-2026-11-16) and [`manuscript-2026-12-10`](https://github.com/xcx319/PrismMHC/releases/tag/manuscript-2026-12-10).
