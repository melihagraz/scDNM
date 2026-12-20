options(stringsAsFactors = FALSE)

root <- "C:/research/Deniz Hoca-phd"
lib_dir <- file.path(root, "tools", "R-library")
.libPaths(c(lib_dir, .libPaths()))

suppressPackageStartupMessages({
  library(Matrix)
  library(SingleR)
})

input_dir <- file.path(root, "scdnm_v2_analiz", "official_annotation_input")
output_dir <- file.path(root, "scdnm_v2_analiz", "official_annotation_results")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

counts <- readMM(file.path(input_dir, "counts_genes_by_cells.mtx"))
genes <- read.delim(file.path(input_dir, "genes.tsv"), check.names = FALSE)
cells <- read.delim(file.path(input_dir, "cells.tsv"), check.names = FALSE)
rownames(counts) <- genes$gene
colnames(counts) <- cells$cell

# Per-cell library-size normalization is independent across cells and therefore
# does not leak information between the reference and test partitions.
size_factors <- Matrix::colSums(counts)
logcounts <- log1p(t(t(counts) / pmax(size_factors, 1)) * 10000)

all_predictions <- vector("list", 5)
all_timings <- vector("list", 5)

for (fold in 1:5) {
  test_idx <- which(cells$fold == fold)
  train_idx <- which(cells$fold != fold)
  started <- proc.time()[["elapsed"]]

  result <- SingleR(
    test = logcounts[, test_idx, drop = FALSE],
    ref = logcounts[, train_idx, drop = FALSE],
    labels = cells$truth[train_idx],
    de.method = "classic",
    fine.tune = TRUE,
    prune = TRUE
  )

  elapsed <- proc.time()[["elapsed"]] - started
  predicted <- ifelse(is.na(result$pruned.labels), result$labels, result$pruned.labels)
  all_predictions[[fold]] <- data.frame(
    fold = fold,
    cell = cells$cell[test_idx],
    model = "SingleR 2.14.2 (official)",
    truth = cells$truth[test_idx],
    prediction = predicted,
    raw_label = result$labels,
    pruned_label = ifelse(is.na(result$pruned.labels), "", result$pruned.labels),
    stringsAsFactors = FALSE
  )
  all_timings[[fold]] <- data.frame(fold = fold, seconds = elapsed)

  write.csv(
    do.call(rbind, all_predictions[seq_len(fold)]),
    file.path(output_dir, "singler_predictions_partial.csv"),
    row.names = FALSE
  )
  message("SingleR fold ", fold, "/5 completed in ", round(elapsed, 2), " s")
}

write.csv(
  do.call(rbind, all_predictions),
  file.path(output_dir, "singler_predictions.csv"),
  row.names = FALSE
)
write.csv(
  do.call(rbind, all_timings),
  file.path(output_dir, "singler_timings.csv"),
  row.names = FALSE
)

message("Official SingleR run complete: ", output_dir)
