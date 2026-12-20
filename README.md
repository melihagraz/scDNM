# scDNM: An Interpretable Dendritic Neural Network for Single-Cell Type Annotation via Learnable Gene Expression Thresholds

**Authors:** Deniz Karapınar, Gaurav Choudhary, and Melih Agraz  
**Corresponding Author:** Melih Agraz (`melih_agraz@brown.edu`)

This repository contains the analysis scripts, fold-level results, and cell-level predictions accompanying the manuscript:

> *scDNM: An Interpretable Dendritic Neural Network for Single-Cell Type Annotation via Learnable Gene Expression Thresholds*

## Repository Structure

- **Core scDNM & Nested CV Scripts**
  - `scdnm_v2.py`, `scdnm_v4.py`, `common.py` — scDNM model implementation (synapse, additive dendrite, membrane/soma, supervised gene pool, and staged residual training) and preprocessing utilities.
  - `final_eval.py` — Leakage-free nested cross-validation benchmark across the six binary tasks (`Paul15`, `PBMC3k`, `Nestorowa`).
  - `ablation.py`, `ablation_fix.py` — Ablation experiments evaluating the contribution of dendrites, the synapse layer, the global linear pathway, the supervised gene pool, and ensemble averaging.
  - `summarize.py`, `build_table.py` — Result aggregation and summary table generation.

- **Multiclass PBMC3k Annotation & Official Package Comparisons**
  - `multiclass_pbmc_benchmark.py`, `multiclass_pbmc_baselines.py` — Six-class PBMC3k one-versus-rest (OvR) scDNM and conventional baseline evaluations (`Random Forest`, `Logistic Regression`, `XGBoost`, `SVM`).
  - `export_pbmc_for_official_r.py`, `prepare_pbmc3k_counts.py` — Input matrix export for R-based annotation packages.
  - `run_official_singler.R` — Official Bioconductor `SingleR` (v2.14.2) 5-fold evaluation.
  - `run_official_garnett.R`, `run_garnett_pretrained_pbmc.R`, `rerun_garnett_thresholds.R` — Official `Garnett` (v0.1.24) scripts and `hsPBMC_markers.txt`.
  - `run_garnett_corrected.R`, `evaluate_garnett_corrected.py` — Reproducible `Garnett` (v0.1.24) evaluation with an in-memory post-processing fix for the `glmnet 5.1` `.lambda.min` class-name suffix, plus fine-grained (6-class) and coarse (5-class, CD4/CD8 collapsed to T cells) metrics.
  - `official_annotation_results/` — SingleR and summary CSV outputs.
  - `official_annotation_results_corrected/` — Corrected Garnett 5-fold and pretrained `hsPBMC` metrics, confusion matrices, and technical report (`GARNETT_CORRECTION_REPORT.md`).

- **Synaptic Threshold Interpretability**
  - `interpretability_pbmc_cd4_cd8.py` — Training-fold dendritic synaptic contribution and inflection-threshold extraction on PBMC3k CD4 T vs. CD8 T cells.
  - `interpretability_pbmc_cd4_cd8.csv` — Fold-level synaptic importance and threshold values.

## Datasets

All datasets are publicly available:
- **Paul15:** `scanpy.datasets.paul15`
- **PBMC3k:** Scanpy tutorial dataset (`scanpy.datasets.pbmc3k_processed` / 10x Genomics)
- **Nestorowa:** Open Problems single-cell benchmark resource (Nestorowa et al., *Blood*, 2016)

## Installation

### Python Environment
```bash
pip install -r requirements.txt
```

### R Environment (for SingleR & Garnett Comparisons)
```r
source("install_official_annotation_packages.R")
source("install_official_garnett.R")
```

## Reproducing Key Analyses

```bash
# 1. Six binary tasks (nested cross-validation)
python final_eval.py

# 2. Six-class PBMC3k benchmark (scDNM OvR + baselines)
python multiclass_pbmc_benchmark.py
python multiclass_pbmc_baselines.py

# 3. Official SingleR and Garnett (with glmnet >= 5.1 compatibility patch)
Rscript run_official_singler.R
Rscript run_garnett_corrected.R
python evaluate_garnett_corrected.py

# 4. Synaptic threshold interpretability (PBMC3k CD4 T vs. CD8 T)
python interpretability_pbmc_cd4_cd8.py
```

## License

This project is released under the [MIT License](LICENSE).
