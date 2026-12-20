options(stringsAsFactors = FALSE)

root <- "C:/research/Deniz Hoca-phd"
lib_dir <- file.path(root, "tools", "R-library")
.libPaths(c(lib_dir, .libPaths()))

suppressPackageStartupMessages({
  library(Matrix)
  library(Biobase)
  library(monocle)
  library(garnett)
  library(org.Hs.eg.db)
})

input_dir <- file.path(root, "scdnm_v2_analiz", "official_annotation_input")
output_dir <- file.path(root, "scdnm_v2_analiz", "official_annotation_results")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

# Official PBMC classifier published by the Garnett developers.
classifier_url <- paste0(
  "https://cole-trapnell-lab.github.io/garnett/classifiers/",
  "hsPBMC_20191017.RDS"
)
classifier_path <- file.path(output_dir, "hsPBMC_20191017.RDS")
if (!file.exists(classifier_path)) {
  download.file(classifier_url, classifier_path, mode = "wb")
}
classifier <- readRDS(classifier_path)

counts <- as(readMM(file.path(input_dir, "counts_genes_by_cells.mtx")), "dgCMatrix")
genes <- read.delim(file.path(input_dir, "genes.tsv"), check.names = FALSE)
cells <- read.delim(file.path(input_dir, "cells.tsv"), check.names = FALSE)
rownames(counts) <- genes$gene
colnames(counts) <- cells$cell

pdata <- data.frame(row.names = cells$cell, stringsAsFactors = FALSE)
fdata <- data.frame(
  gene_short_name = genes$gene,
  row.names = genes$gene,
  stringsAsFactors = FALSE
)
cds <- suppressWarnings(newCellDataSet(
  counts,
  phenoData = new("AnnotatedDataFrame", data = pdata),
  featureData = new("AnnotatedDataFrame", data = fdata),
  expressionFamily = negbinomial.size()
))
cds <- estimateSizeFactors(cds)

thresholds <- c(1.50, 1.10, 1.01)
prediction_frames <- vector("list", length(thresholds))

for (i in seq_along(thresholds)) {
  threshold <- thresholds[[i]]
  classified <- classify_cells(
    cds = cds,
    classifier = classifier,
    db = org.Hs.eg.db,
    cds_gene_id_type = "SYMBOL",
    rank_prob_ratio = threshold,
    cluster_extend = FALSE,
    verbose = TRUE
  )
  predicted <- as.character(pData(classified)$cell_type)
  prediction_frames[[i]] <- data.frame(
    fold = cells$fold,
    cell = cells$cell,
    model = sprintf("Garnett pretrained hsPBMC (r=%.2f)", threshold),
    truth = cells$truth,
    prediction = predicted,
    stringsAsFactors = FALSE
  )
  message(
    "threshold=", threshold,
    " assigned_coverage=", round(mean(predicted != "Unknown"), 4)
  )
  print(sort(table(predicted), decreasing = TRUE))
}

write.csv(
  do.call(rbind, prediction_frames),
  file.path(output_dir, "garnett_pretrained_predictions.csv"),
  row.names = FALSE
)
message("Official pretrained Garnett PBMC run complete")
