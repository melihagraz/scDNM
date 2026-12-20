options(stringsAsFactors = FALSE)

root <- "C:/research/Deniz Hoca-phd"
lib_dir <- file.path(root, "tools", "R-library")
.libPaths(c(lib_dir, .libPaths()))

suppressPackageStartupMessages({
  library(Matrix)
  library(Biobase)
  library(monocle)
  library(garnett)
  library(glmnet)
  library(igraph)
  library(org.Hs.eg.db)
})

# Minimal post-processing patch for glmnet >= 5.1 compatibility:
# glmnet 5.1 appends ".lambda.min" to multinomial probability column names when
# s = "lambda.min", whereas Garnett 0.1.24 only strips ".1" (glmnet 3.x/4.x).
# Strip terminal ".lambda.min" without altering probabilities, thresholds,
# truth labels, folds, or model predictions.
patch_garnett_make_predictions <- function() {
  ns <- asNamespace("garnett")
  fn <- get("make_predictions", envir = ns)
  txt <- deparse(fn, width.cutoff = 500L)
  idx <- grep("str_replace_all\\(assignments\\$cell_type", txt)
  if (length(idx) != 1L) {
    stop("Could not locate target line in garnett:::make_predictions")
  }
  txt[idx] <- paste0(
    txt[idx],
    '\n            assignments$cell_type <- sub("\\\\.lambda\\\\.min$", "", assignments$cell_type)'
  )
  patched_fn <- eval(parse(text = paste(txt, collapse = "\n")), envir = ns)
  environment(patched_fn) <- ns
  utils::assignInNamespace("make_predictions", patched_fn, ns = "garnett")
  invisible(TRUE)
}

patch_garnett_make_predictions()
message("Applied in-memory Garnett post-processing patch (strip terminal .lambda.min)")

input_dir <- file.path(root, "scdnm_v2_analiz", "official_annotation_input")
orig_output_dir <- file.path(root, "scdnm_v2_analiz", "official_annotation_results")
output_dir <- file.path(root, "scdnm_v2_analiz", "official_annotation_results_corrected")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

counts <- as(readMM(file.path(input_dir, "counts_genes_by_cells.mtx")), "dgCMatrix")
genes <- read.delim(file.path(input_dir, "genes.tsv"), check.names = FALSE)
cells <- read.delim(file.path(input_dir, "cells.tsv"), check.names = FALSE)
rownames(counts) <- genes$gene
colnames(counts) <- cells$cell

marker_lf <- file.path(input_dir, "hsPBMC_markers_lf.txt")
if (!file.exists(marker_lf)) {
  marker_source <- file.path(root, "scdnm_v2_analiz", "hsPBMC_markers.txt")
  writeLines(readLines(marker_source, warn = FALSE), marker_lf, sep = "\n", useBytes = TRUE)
}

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

inspect_tree_nodes <- function(classifier, model_label) {
  graph <- classifier@classification_tree
  rows <- vector("list", length(V(graph)))
  for (i in seq_along(V(graph))) {
    v <- V(graph)[i]
    m <- v$model[[1]]
    if (is.null(m)) {
      rows[[i]] <- data.frame(
        classifier = model_label,
        node = v$name,
        model_null = TRUE,
        lambda_min = NA_real_,
        classes = NA_character_,
        candidate_genes = NA_integer_,
        stringsAsFactors = FALSE
      )
    } else {
      coefs <- coef(m, s = "lambda.min")
      cand <- m$glmnet.fit$beta[[1]]@Dimnames[[1]]
      rows[[i]] <- data.frame(
        classifier = model_label,
        node = v$name,
        model_null = FALSE,
        lambda_min = as.numeric(m$lambda.min),
        classes = paste(names(coefs), collapse = "|"),
        candidate_genes = length(cand),
        stringsAsFactors = FALSE
      )
    }
  }
  do.call(rbind, rows)
}

thresholds <- c(1.50, 1.10, 1.01)

# 1. Five-fold trained Garnett classifiers
all_default_preds <- vector("list", 5)
all_thresh_preds <- list()
thresh_idx <- 1L
all_timings <- vector("list", 5)
node_status_list <- list()
node_idx <- 1L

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
  train_elapsed <- proc.time()[["elapsed"]] - started

  saveRDS(classifier, file.path(output_dir, paste0("garnett_classifier_fold", fold, ".rds")))
  node_status_list[[node_idx]] <- inspect_tree_nodes(classifier, paste0("fold", fold))
  node_idx <- node_idx + 1L

  test_cds <- make_cds(counts[, test_idx, drop = FALSE], cells$cell[test_idx])

  for (threshold in thresholds) {
    classified <- classify_cells(
      cds = test_cds,
      classifier = classifier,
      db = "none",
      cluster_extend = FALSE,
      cds_gene_id_type = "SYMBOL",
      rank_prob_ratio = threshold
    )
    predicted <- as.character(pData(classified)$cell_type)
    df <- data.frame(
      fold = fold,
      cell = cells$cell[test_idx],
      model = sprintf("Garnett 0.1.24 (r=%.2f)", threshold),
      truth = cells$truth[test_idx],
      prediction = predicted,
      stringsAsFactors = FALSE
    )
    all_thresh_preds[[thresh_idx]] <- df
    thresh_idx <- thresh_idx + 1L

    if (abs(threshold - 1.50) < 1e-9) {
      df_def <- df
      df_def$model <- "Garnett 0.1.24 (official)"
      all_default_preds[[fold]] <- df_def
    }
    message(sprintf(
      "Fold %d/5 r=%.2f coverage=%.4f",
      fold, threshold, mean(predicted != "Unknown")
    ))
  }

  all_timings[[fold]] <- data.frame(fold = fold, seconds = train_elapsed)
  message("Garnett fold ", fold, "/5 training completed in ", round(train_elapsed, 2), " s")
}

write.csv(
  do.call(rbind, all_default_preds),
  file.path(output_dir, "garnett_predictions.csv"),
  row.names = FALSE
)
write.csv(
  do.call(rbind, all_thresh_preds),
  file.path(output_dir, "garnett_threshold_predictions.csv"),
  row.names = FALSE
)
write.csv(
  do.call(rbind, all_timings),
  file.path(output_dir, "garnett_timings.csv"),
  row.names = FALSE
)

# 2. Official pretrained hsPBMC classifier
pretrained_path <- file.path(orig_output_dir, "hsPBMC_20191017.RDS")
if (!file.exists(pretrained_path)) {
  pretrained_path <- file.path(output_dir, "hsPBMC_20191017.RDS")
  download.file(
    "https://cole-trapnell-lab.github.io/garnett/classifiers/hsPBMC_20191017.RDS",
    pretrained_path,
    mode = "wb"
  )
}
pretrained_clf <- readRDS(pretrained_path)
node_status_list[[node_idx]] <- inspect_tree_nodes(pretrained_clf, "pretrained_hsPBMC")

full_cds <- make_cds(counts, cells$cell)
pretrained_frames <- vector("list", length(thresholds))
for (i in seq_along(thresholds)) {
  threshold <- thresholds[[i]]
  classified <- classify_cells(
    cds = full_cds,
    classifier = pretrained_clf,
    db = org.Hs.eg.db,
    cds_gene_id_type = "SYMBOL",
    rank_prob_ratio = threshold,
    cluster_extend = FALSE,
    verbose = TRUE
  )
  predicted <- as.character(pData(classified)$cell_type)
  pretrained_frames[[i]] <- data.frame(
    fold = cells$fold,
    cell = cells$cell,
    model = sprintf("Garnett pretrained hsPBMC (r=%.2f)", threshold),
    truth = cells$truth,
    prediction = predicted,
    stringsAsFactors = FALSE
  )
  message(sprintf(
    "Pretrained hsPBMC r=%.2f coverage=%.4f",
    threshold, mean(predicted != "Unknown")
  ))
}

write.csv(
  do.call(rbind, pretrained_frames),
  file.path(output_dir, "garnett_pretrained_predictions.csv"),
  row.names = FALSE
)
write.csv(
  do.call(rbind, node_status_list),
  file.path(output_dir, "classifier_node_status.csv"),
  row.names = FALSE
)

message("Corrected Garnett run complete: ", output_dir)
