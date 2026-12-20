"""Reconstruct integer PBMC3k counts from Scanpy's processed tutorial object.

The object's ``.raw`` stores log1p(count / library_size * 1e4).  For each cell,
the smallest positive expm1 value corresponds to one UMI, so division by that
value recovers the original integer counts.  The script validates this against
the stored per-cell library sizes before writing the analysis object.
"""
from pathlib import Path

import numpy as np
import anndata as ad
from scipy import sparse


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "pbmc" / "pbmc3k_counts.h5ad"


def main():
    src = ad.read_h5ad(ROOT / "data" / "pbmc3k_processed.h5ad")
    logx = src.raw.X.tocsr().astype(np.float64)
    rows = []
    max_integer_error = 0.0
    for i in range(logx.shape[0]):
        row = logx.getrow(i).copy()
        values = np.expm1(row.data)
        one_umi = values.min()
        recovered = values / one_umi
        rounded = np.rint(recovered)
        max_integer_error = max(max_integer_error, float(np.max(np.abs(recovered - rounded))))
        row.data = rounded
        rows.append(row)
    counts = sparse.vstack(rows, format="csr").astype(np.float32)
    library_sizes = np.asarray(counts.sum(axis=1)).ravel()
    stored_sizes = src.obs["n_counts"].to_numpy()
    if not np.array_equal(library_sizes.astype(np.int64), stored_sizes.astype(np.int64)):
        raise RuntimeError("Reconstructed library sizes do not match Scanpy n_counts")
    out = ad.AnnData(counts, obs=src.obs.copy(), var=src.raw.var.copy())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.write_h5ad(OUT, compression="gzip")
    print(f"wrote={OUT}")
    print(f"shape={out.shape}")
    print(f"max_integer_error={max_integer_error:.8g}")
    print(out.obs["louvain"].value_counts().to_string())


if __name__ == "__main__":
    main()
