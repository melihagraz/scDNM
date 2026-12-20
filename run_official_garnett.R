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
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

counts <- as(readMM(file.path(input_dir, "counts_genes_by_cells.mtx")), "dgCMatrix")
genes <- read.delim(file.path(input_dir, "genes.tsv"), check.names = FALSE)
cells <- read.delim(file.path(input_dir, "cells.tsv"), check.names = FALSE)
rownames(counts) <- genes$gene
colnames(counts) <- cells$cell

# Garnett's parser requires LF-only marker files on Windows.  This is an exact
# line-ending-normalized copy of the official hsPBMC marker definition.
marker_source <- file.path(root, "scdnm_v2_analiz", "hsPBMC_markers.txt")
marker_lf <- file.path(input_dir, "hsPBMC_markers_lf.txt")
writeLines(readLines(marker_source, warn = FALSE), marker_lf, sep = "\n", useBytes = TRUE)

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

all_predictions <- vector("list", 5)
all_timings <- vector("list", 5)

for (fold in 1:5) {
  set.seed(2026 + fold)
  test_idx <- which(cells$fold == fold)
  train_idx <- which(cells$fold != fold)
  started <- proc.time()[["elapsed"]]

  train_cds <- make_cds(counts[, train_idx, drop = FALSE], cells$cell[train_idx])
  classifier <- train_cell_classifier(
    cds = train_cds,
    marker_file = marker_lf,
    db = "none",
    cds_gene_id_type = "SYMBOL",
    marker_file_gene_id_type = "SYMBOL",
    classifier_gene_id_type = "SYMBOL",
    min_observations = 8,
    max_training_samples = 500,
    num_unknown = min(500L, length(train_idx)),
    cores = 1
  )

  test_cds <- make_cds(counts[, test_idx, drop = FALSE], cells$cell[test_idx])
  classified <- classify_cells(
    cds = test_cds,
    classifier = classifier,
    db = "none",
    cluster_extend = FALSE,
    cds_gene_id_type = "SYMBOL"
  )

  predicted <- as.character(pData(classified)$cell_type)
  elapsed <- proc.time()[["elapsed"]] - started
  all_predictions[[fold]] <- data.frame(
    fold = fold,
    cell = cells$cell[test_idx],
    model = "Garnett 0.1.24 (official)",
    truth = cells$truth[test_idx],
    prediction = predicted,
    stringsAsFactors = FALSE
  )
  all_timings[[fold]] <- data.frame(fold = fold, seconds = elapsed)

  write.csv(
    do.call(rbind, all_predictions[seq_len(fold)]),
    file.path(output_dir, "garnett_predictions_partial.csv"),
    row.names = FALSE
  )
  saveRDS(classifier, file.path(output_dir, paste0("garnett_classifier_fold", fold, ".rds")))
  message("Garnett fold ", fold, "/5 completed in ", round(elapsed, 2), " s")
}

write.csv(
  do.call(rbind, all_predictions),
  file.path(output_dir, "garnett_predictions.csv"),
  row.names = FALSE
)
write.csv(
  do.call(rbind, all_timings),
  file.path(output_dir, "garnett_timings.csv"),
  row.names = FALSE
)
message("Official Garnett run complete: ", output_dir)
