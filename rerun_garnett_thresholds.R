options(stringsAsFactors = FALSE)

root <- "C:/research/Deniz Hoca-phd"
lib_dir <- file.path(root, "tools", "R-library")
.libPaths(c(lib_dir, .libPaths()))

suppressPackageStartupMessages({
  library(Matrix)
  library(Biobase)
  library(monocle)
  library(garnett)
})

input_dir <- file.path(root, "scdnm_v2_analiz", "official_annotation_input")
output_dir <- file.path(root, "scdnm_v2_analiz", "official_annotation_results")

counts <- as(readMM(file.path(input_dir, "counts_genes_by_cells.mtx")), "dgCMatrix")
genes <- read.delim(file.path(input_dir, "genes.tsv"), check.names = FALSE)
cells <- read.delim(file.path(input_dir, "cells.tsv"), check.names = FALSE)
rownames(counts) <- genes$gene
colnames(counts) <- cells$cell

make_cds <- function(matrix, cell_names) {
  pdata <- data.frame(row.names = cell_names, stringsAsFactors = FALSE)
  fdata <- data.frame(
    gene_short_name = rownames(matrix),
    row.names = rownames(matrix),
    stringsAsFactors = FALSE
  )
  cds <- suppressWarnings(newCellDataSet(
    matrix,
    phenoData = new("AnnotatedDataFrame", data = pdata),
    featureData = new("AnnotatedDataFrame", data = fdata),
    expressionFamily = negbinomial.size()
  ))
  estimateSizeFactors(cds)
}

# 1.50 is Garnett's documented default.  Lower values are official Garnett
# confidence settings and are reported as a sensitivity analysis.
thresholds <- c(1.50, 1.10, 1.01)
all_predictions <- list()
row_index <- 1L

for (fold in 1:5) {
  test_idx <- which(cells$fold == fold)
  classifier_path <- file.path(
    output_dir, paste0("garnett_classifier_fold", fold, ".rds")
  )
  if (!file.exists(classifier_path)) {
    stop("Missing trained classifier: ", classifier_path)
  }
  classifier <- readRDS(classifier_path)
  test_cds <- make_cds(counts[, test_idx, drop = FALSE], cells$cell[test_idx])

  for (threshold in thresholds) {
    classified <- classify_cells(
      cds = test_cds,
      classifier = classifier,
      db = "none",
      cds_gene_id_type = "SYMBOL",
      rank_prob_ratio = threshold,
      cluster_extend = FALSE
    )
    predicted <- as.character(pData(classified)$cell_type)
    model_name <- sprintf("Garnett 0.1.24 (r=%.2f)", threshold)
    all_predictions[[row_index]] <- data.frame(
      fold = fold,
      cell = cells$cell[test_idx],
      model = model_name,
      truth = cells$truth[test_idx],
      prediction = predicted,
      stringsAsFactors = FALSE
    )
    row_index <- row_index + 1L
    message(
      "fold=", fold,
      " threshold=", threshold,
      " coverage=", round(mean(predicted != "Unknown"), 4)
    )
  }
}

predictions <- do.call(rbind, all_predictions)
write.csv(
  predictions,
  file.path(output_dir, "garnett_threshold_predictions.csv"),
  row.names = FALSE
)
message("Garnett threshold sensitivity run complete")
