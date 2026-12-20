options(repos = c(CRAN = "https://cloud.r-project.org"))

library_dir <- file.path("C:/research/Deniz Hoca-phd", "tools", "R-library")
dir.create(library_dir, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(library_dir, .libPaths()))

if (!requireNamespace("BiocManager", quietly = TRUE)) {
  install.packages("BiocManager", lib = library_dir)
}

BiocManager::install(
  "SingleR",
  lib = library_dir,
  ask = FALSE,
  update = FALSE
)

message("SingleR version: ", as.character(packageVersion("SingleR")))
