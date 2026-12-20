options(stringsAsFactors = FALSE)
root <- "C:/research/Deniz Hoca-phd"
.libPaths(c(file.path(root, "tools", "R-library"), .libPaths()))
suppressPackageStartupMessages({
  library(Matrix)
  library(Biobase)
  library(monocle)
  library(garnett)
  library(glmnet)
  library(org.Hs.eg.db)
})

input_dir <- file.path(root, "scdnm_v2_analiz", "official_annotation_input")
result_dir <- file.path(root, "scdnm_v2_analiz", "official_annotation_results")
counts <- as(readMM(file.path(input_dir, "counts_genes_by_cells.mtx")), "dgCMatrix")
genes <- read.delim(file.path(input_dir, "genes.tsv"), check.names = FALSE)
cells <- read.delim(file.path(input_dir, "cells.tsv"), check.names = FALSE)
rownames(counts) <- genes$gene
colnames(counts) <- cells$cell

make_cds <- function(matrix, cell_names) {
  pdata <- data.frame(row.names = cell_names)
  fdata <- data.frame(gene_short_name = rownames(matrix), row.names = rownames(matrix))
  cds <- suppressWarnings(newCellDataSet(
    matrix,
    phenoData = new("AnnotatedDataFrame", data = pdata),
    featureData = new("AnnotatedDataFrame", data = fdata),
    expressionFamily = negbinomial.size()
  ))
  estimateSizeFactors(cds)
}

inspect_classifier <- function(classifier, cds, label, convert_symbols = FALSE) {
  new_cell_totals <- Matrix::colSums(exprs(cds))
  pData(cds)$num_genes_expressed <- Matrix::colSums(as(exprs(cds), "lMatrix"))
  sfs <- new_cell_totals / (classifier@cell_totals * stats::median(pData(cds)$num_genes_expressed))
  sfs[is.na(sfs)] <- 1
  temp <- exprs(cds)
  temp@x <- temp@x / rep.int(sfs, diff(temp@p))

  if (convert_symbols) {
    pd <- new("AnnotatedDataFrame", data = pData(cds))
    fd <- new("AnnotatedDataFrame", data = fData(cds))
    norm_cds <- suppressWarnings(newCellDataSet(temp, phenoData = pd, featureData = fd))
    norm_cds <- garnett:::cds_to_other_id(
      norm_cds, db = org.Hs.eg.db,
      input_file_gene_id_type = "SYMBOL", new_gene_id_type = "ENSEMBL", verbose = FALSE
    )
    temp <- exprs(norm_cds)
  }

  model <- igraph::V(classifier@classification_tree)[1]$model[[1]]
  candidate <- model$glmnet.fit$beta[[1]]@Dimnames[[1]]
  overlap <- intersect(rownames(temp), candidate)
  x <- Matrix::t(temp[overlap, , drop = FALSE])
  extra <- as(matrix(0, nrow = nrow(x), ncol = length(setdiff(candidate, colnames(x)))), "sparseMatrix")
  rownames(extra) <- rownames(x)
  colnames(extra) <- setdiff(candidate, colnames(x))
  x <- cbind(x, extra)[, candidate, drop = FALSE]
  probs <- predict(model, newx = x, s = "lambda.min", type = "response")
  probs <- as.matrix(as.data.frame(probs))
  ord <- t(apply(probs, 1, sort, decreasing = TRUE))
  odds <- ord[, 1] / ord[, 2]
  winners <- colnames(probs)[max.col(probs, ties.method = "first")]

  cat("\n", label, "\n", sep = "")
  cat("classifier_gene_id_type=", if (methods::.hasSlot(classifier, "gene_id_type")) classifier@gene_id_type else "legacy/ENSEMBL", "\n", sep = "")
  cat("candidate_genes=", length(candidate), " overlap=", length(overlap), " missing=", length(setdiff(candidate, overlap)), "\n", sep = "")
  cat("missing_examples=", paste(head(setdiff(candidate, overlap), 20), collapse = ","), "\n", sep = "")
  cat("probability_range=", paste(signif(range(probs, na.rm = TRUE), 6), collapse = ".."), "\n", sep = "")
  cat("odds_quantiles=", paste(signif(quantile(odds, c(0, .25, .5, .75, .9, .99, 1), na.rm = TRUE), 6), collapse = ","), "\n", sep = "")
  cat("odds_gt_1.000001=", sum(odds > 1.000001, na.rm = TRUE), " odds_gt_1.01=", sum(odds > 1.01, na.rm = TRUE), "\n", sep = "")
  print(sort(table(winners), decreasing = TRUE))
}

fold <- 1
idx <- which(cells$fold == fold)
fold_cds <- make_cds(counts[, idx, drop = FALSE], cells$cell[idx])
fold_classifier <- readRDS(file.path(result_dir, "garnett_classifier_fold1.rds"))
inspect_classifier(fold_classifier, fold_cds, "Fold-trained classifier, fold 1 test")

pretrained_cds <- make_cds(counts, cells$cell)
pretrained <- readRDS(file.path(result_dir, "hsPBMC_20191017.RDS"))
inspect_classifier(pretrained, pretrained_cds, "Pretrained hsPBMC classifier", convert_symbols = TRUE)
