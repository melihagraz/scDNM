"""Export the fixed PBMC3k folds for official R annotation packages.

This file contains no classifier implementation.  It only fixes the shared
taxonomy and exports the count matrix, labels, and outer-fold assignments.
"""
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.io import mmwrite
from sklearn.model_selection import StratifiedKFold


ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data" / "pbmc" / "pbmc3k_counts.h5ad"
OUT = Path(__file__).resolve().parent / "official_annotation_input"
SEED = 2026


def main():
    adata = ad.read_h5ad(SOURCE)
    labels = adata.obs["louvain"].astype(str).to_numpy()
    labels = np.where(
        np.isin(labels, ["CD14+ Monocytes", "FCGR3A+ Monocytes"]),
        "Monocytes",
        labels,
    )
    keep = labels != "Megakaryocytes"
    adata = adata[keep].copy()
    labels = labels[keep]

    folds = np.zeros(adata.n_obs, dtype=np.int64)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for fold, (_, test_idx) in enumerate(cv.split(np.zeros(len(labels)), labels), 1):
        folds[test_idx] = fold

    counts = adata.X
    if not sparse.issparse(counts):
        counts = sparse.csr_matrix(counts)
    counts = counts.astype(np.float64)

    OUT.mkdir(parents=True, exist_ok=True)
    # R packages expect genes x cells.
    mmwrite(OUT / "counts_genes_by_cells.mtx", counts.T.tocoo())
    pd.DataFrame({"gene": adata.var_names.astype(str)}).to_csv(
        OUT / "genes.tsv", sep="\t", index=False
    )
    pd.DataFrame(
        {
            "cell": adata.obs_names.astype(str),
            "truth": labels,
            "fold": folds,
        }
    ).to_csv(OUT / "cells.tsv", sep="\t", index=False)

    print(f"output={OUT}")
    print(f"matrix_genes_by_cells={adata.n_vars}x{adata.n_obs}")
    print(pd.crosstab(labels, folds).to_string())


if __name__ == "__main__":
    main()
