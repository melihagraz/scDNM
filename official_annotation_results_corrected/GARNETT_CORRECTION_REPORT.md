# Garnett 0.1.24 + glmnet 5.1 Correction & Reproducibility Report

## 1. Environment & Package Versions
- **OS / R:** Windows (`ucrt`), `R version 4.6.1 (2026-06-24 ucrt)` (`tools/R-4.6.1/bin/Rscript.exe`)
- **R Library:** `tools/R-library` (`garnett 0.1.24`, `glmnet 5.1`, `monocle`, `Matrix`, `Biobase`, `igraph`, `org.Hs.eg.db`)
- **Python (metrics evaluation):** `scikit-learn` / `pandas` / `numpy`

### Why `glmnet 4.x` Pinning Was Not Possible
- `bioconductor-garnett` is not available in conda `win-64`/`noarch` channels.
- `r-glmnet 4.x` in `conda-forge` is built only for older R versions (`3.6`–`4.1`), and no `Rtools` (`gcc` toolchain) is installed on this Windows host to compile `glmnet 4.x` from source for R 4.6.1.

## 2. Root Cause & Minimal Modification
- **Root Cause:** In `glmnet 5.1`, `predict.cv.glmnet(..., s = "lambda.min", type = "response")` names the 3rd array dimension `"lambda.min"`, so `as.data.frame()` produces class column names such as `"T cells.lambda.min"` and `"B cells.lambda.min"`. Garnett 0.1.24's `garnett:::make_predictions()` only strips `".1"` (from `glmnet 3.x/4.x`), leaving `".lambda.min"` intact. Consequently:
  1. During `classify_cells()`, predicted class names fail to match tree node names, converting all 2,623 cells to `"Unknown"`.
  2. During `train_cell_classifier()`, internal `make_predictions(..., rank_prob_ratio = 1.1)` fails to match `"T cells"`, skipping training of the `T cells` child classifier (`CD4 T cells` vs `CD8 T cells`).
- **Modification:** In [`run_garnett_corrected.R`](file:///C:/research/Deniz%20Hoca-phd/scdnm_v2_analiz/run_garnett_corrected.R), `garnett:::make_predictions()` is patched **in-memory only** via `utils::assignInNamespace()` to strip a terminal `".lambda.min"` suffix (`sub("\\.lambda\\.min$", "", assignments$cell_type)`). Probabilities, thresholds, truth labels, folds, `tools/R-library`, the manuscript, and `official_annotation_results/` were not modified.

## 3. Commands Executed
```powershell
& "C:\research\Deniz Hoca-phd\tools\R-4.6.1\bin\Rscript.exe" "c:\research\Deniz Hoca-phd\scdnm_v2_analiz\run_garnett_corrected.R"
python scdnm_v2_analiz\evaluate_garnett_corrected.py
```

## 4. Gene Overlap, Warnings & Child Classifier Verification
- **Gene Overlap:**
  - Fold-trained `root` candidate genes: `5,669` (fold 1; `5,669/5,669` present in test set), `5,828` (fold 2), `7,082` (fold 3), `6,088` (fold 4), `5,768` (fold 5).
  - Fold-trained `T cells` child candidate genes: `3,501` (fold 1), `3,342` (fold 2), `3,360` (fold 3), `3,438` (fold 4), `3,385` (fold 5).
  - Pretrained `hsPBMC_20191017` (`ENSEMBL`): `4,991 / 5,209` candidate genes matched at `root` (`218` missing); `1,644` candidate genes at `T cells` node.
- **Warnings Observed:**
  - Marker genes absent from dataset during fold training: `CD209`, `CD34`, `THY1`, `KIT`, `PROM1` (resulting in `CD34+` dropped due to `< 8` training cells: `2`–`4` cells per fold).
  - Pretrained `hsPBMC_20191017`: 8 classifier genes absent from input CDS (`ENSG00000164032`, `ENSG00000113648`, `ENSG00000197061`, `ENSG00000105968`, `ENSG00000174059`, `ENSG00000007062`, `ENSG00000157404`, `ENSG00000204983`), plus `igraph::upgrade_graph()` notice.
  - `Matrix` deprecation warning: `'as(<dgTMatrix>, "dgCMatrix")' is deprecated`.
- **Child Classifiers (`CD4 T cells` / `CD8 T cells`):**
  - In the original broken run, `node=T cells` had `model_null=TRUE` because `train_cell_classifier` called `make_predictions` internally and received `"T cells.lambda.min"`.
  - After the patch, **all 5 fold-trained classifiers** (and `hsPBMC_20191017`) have `model_null=FALSE` at both `root` and `T cells` (`CD4 T cells|CD8 T cells|Unknown`). Leaf nodes (`CD4 T cells`, `CD8 T cells`, `B cells`, `NK cells`, `Monocytes`, `Dendritic cells`, `CD34+`) have `model_null=TRUE` by design because Garnett stores subtype classifiers on the parent internal node (`T cells`).

## 5. Evaluation Summary (`N = 2,623` cells)

- **Fine-grained evaluation:** Exact match against 6 ground-truth labels (`B cells`, `CD4 T cells`, `CD8 T cells`, `Dendritic cells`, `Monocytes`, `NK cells`). Predictions of `"T cells"`, `"CD34+"`, or `"Unknown"` are counted as incorrect.
- **Coarse evaluation:** `"CD4 T cells"` and `"CD8 T cells"` are collapsed to `"T cells"` in both `truth` and `prediction` (5 ground-truth classes).

| Model | Eval | Coverage | Acc (All) | Acc (Assigned) | Macro-F1 (All) | MCC (All) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Garnett 0.1.24 (`r=1.50`) | Fine | 0.8395 | 0.4258 | 0.5073 | 0.5572 | 0.4143 |
| Garnett 0.1.24 (`r=1.50`) | Coarse | 0.8395 | 0.7644 | 0.9105 | 0.7177 | 0.6790 |
| Garnett 0.1.24 (`r=1.10`) | Fine | 0.8856 | 0.5044 | 0.5695 | 0.5893 | 0.4629 |
| Garnett 0.1.24 (`r=1.10`) | Coarse | 0.8856 | 0.7907 | 0.8928 | 0.7178 | 0.7026 |
| Garnett 0.1.24 (`r=1.01`) | Fine | 0.8963 | 0.5425 | 0.6053 | 0.6039 | 0.4874 |
| Garnett 0.1.24 (`r=1.01`) | Coarse | 0.8963 | 0.7964 | 0.8886 | 0.7186 | 0.7081 |
| Pretrained hsPBMC (`r=1.50`) | Fine | 0.7724 | 0.5170 | 0.6693 | 0.5644 | 0.4726 |
| Pretrained hsPBMC (`r=1.50`) | Coarse | 0.7724 | 0.6584 | 0.8524 | 0.6670 | 0.5958 |
| Pretrained hsPBMC (`r=1.10`) | Fine | 0.8048 | 0.5318 | 0.6608 | 0.5746 | 0.4800 |
| Pretrained hsPBMC (`r=1.10`) | Coarse | 0.8048 | 0.6832 | 0.8489 | 0.6793 | 0.6128 |
| Pretrained hsPBMC (`r=1.01`) | Fine | 0.8132 | 0.5356 | 0.6587 | 0.5741 | 0.4823 |
| Pretrained hsPBMC (`r=1.01`) | Coarse | 0.8132 | 0.6893 | 0.8476 | 0.6785 | 0.6169 |

## 6. Generated Output Files
All corrected outputs are saved under `scdnm_v2_analiz/official_annotation_results_corrected/`:
- `garnett_classifier_fold1.rds` .. `garnett_classifier_fold5.rds`
- `garnett_predictions.csv`, `garnett_threshold_predictions.csv`, `garnett_pretrained_predictions.csv`
- `garnett_timings.csv`, `classifier_node_status.csv`
- `summary_metrics.csv`, `fold_metrics.csv`, `confusion_matrices_fine.csv`, `confusion_matrices_coarse.csv`
