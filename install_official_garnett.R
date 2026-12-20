options(repos = c(CRAN = "https://cloud.r-project.org"))

library_dir <- file.path("C:/research/Deniz Hoca-phd", "tools", "R-library")
dir.create(library_dir, recursive = TRUE, showWarnings = FALSE)
.libPaths(c(library_dir, .libPaths()))

if (!requireNamespace("BiocManager", quietly = TRUE)) {
  install.packages("BiocManager", lib = library_dir)
}

# Dependencies listed by the official Garnett installation documentation.
BiocManager::install(
  c("monocle", "DelayedArray", "DelayedMatrixStats", "org.Hs.eg.db", "org.Mm.eg.db"),
  lib = library_dir,
  ask = FALSE,
  update = FALSE
)

if (!requireNamespace("remotes", quietly = TRUE)) {
  install.packages("remotes", lib = library_dir)
}

remotes::install_github(
  "cole-trapnell-lab/garnett",
  lib = library_dir,
  dependencies = TRUE,
  upgrade = "never"
)

message("Garnett version: ", as.character(packageVersion("garnett")))
