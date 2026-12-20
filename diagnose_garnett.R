options(stringsAsFactors = FALSE)
root <- "C:/research/Deniz Hoca-phd"
.libPaths(c(file.path(root, "tools", "R-library"), .libPaths()))
suppressPackageStartupMessages({
  library(garnett)
  library(igraph)
  library(glmnet)
})

for (fold in 1:5) {
  path <- file.path(root, "scdnm_v2_analiz", "official_annotation_results",
                    paste0("garnett_classifier_fold", fold, ".rds"))
  classifier <- readRDS(path)
  graph <- classifier@classification_tree
  cat("\nFOLD", fold, "\n")
  for (node_index in seq_along(V(graph))) {
    node <- V(graph)[node_index]
    model <- node$model[[1]]
    cat("node=", node$name, " model_null=", is.null(model), sep = "")
    if (!is.null(model)) {
      coefficients <- coef(model, s = "lambda.min")
      nonzero <- vapply(coefficients, function(z) sum(z[-1, , drop = FALSE] != 0), integer(1))
      cat(" lambda.min=", model$lambda.min,
          " classes=", paste(names(coefficients), collapse = "|"),
          " nonzero=", paste(nonzero, collapse = "|"), sep = "")
    }
    cat("\n")
  }
}
