"""Shared, leakage-safe data loading + per-split preprocessing cache."""
import hashlib
import pickle
import sys
from pathlib import Path

import numpy as np
import scanpy as sc
from sklearn.preprocessing import LabelEncoder, StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                      # project root (contains data/ and the original scripts)
sys.path.insert(0, str(ROOT))           # so the original scdnm_*.py modules import
CACHE = HERE / "cache"; CACHE.mkdir(exist_ok=True)
sc.settings.datasetdir = ROOT / "data"


def load(name):
    if name == "paul15":
        a = sc.datasets.paul15()
        a = a[a.obs["paul15_clusters"].isin(["7MEP", "10GMP"])].copy()
        y = LabelEncoder().fit_transform(a.obs["paul15_clusters"])  # 7MEP=1
        return a, y
    if name == "nestorowa":
        a = sc.read_h5ad(ROOT / "data" / "nestorowa2016.h5ad")
        a = a[a.obs["cell_type_label"].isin(["HSPC", "Prog"])].copy()
        a.X = a.layers["counts"].copy(); a.layers.clear()
        for k in list(a.obsm): del a.obsm[k]
        for k in list(a.obsp): del a.obsp[k]
        for k in list(a.varm): del a.varm[k]
        # drop all-zero genes (does not use labels; harmless and speeds up HVG)
        sc.pp.filter_genes(a, min_cells=1)
        y = (a.obs["cell_type_label"].astype(str).to_numpy() == "Prog").astype(int)
        return a, y
    if name in PAIRS:
        src, col, pos, neg = PAIRS[name]
        if src == "paul15":
            a = sc.datasets.paul15()
        elif src == "pbmc3k":
            # counts recovered exactly from the log-normalised .raw of the standard
            # scanpy PBMC3k tutorial object (see make_pbmc3k_counts in REPORT)
            a = sc.read_h5ad(ROOT / "data" / "pbmc" / "pbmc3k_counts.h5ad")
        a = a[a.obs[col].isin([pos, neg])].copy()
        sc.pp.filter_genes(a, min_cells=1)
        y = (a.obs[col].astype(str).to_numpy() == pos).astype(int)
        return a, y
    raise ValueError(name)


# name: (source, label column, positive class, negative class)
PAIRS = {
    "paul15_mo_baso": ("paul15", "paul15_clusters", "14Mo", "13Baso"),
    "paul15_ery_neu": ("paul15", "paul15_clusters", "3Ery", "16Neu"),
    "pbmc_cd4_cd8": ("pbmc3k", "louvain", "CD8 T cells", "CD4 T cells"),
    "pbmc_cd4_mono": ("pbmc3k", "louvain", "CD14+ Monocytes", "CD4 T cells"),
}


def preprocess(adata, tr, te, n_genes):
    """Identical to the project's preprocess_fold, but cached on disk."""
    tag = f"{adata.n_obs}_{adata.n_vars}_{adata.obs_names[0]}_{adata.obs_names[-1]}"
    key = hashlib.md5(np.concatenate([tr, [-1], te, [n_genes, adata.n_obs]]).tobytes() + tag.encode()).hexdigest()
    f = CACHE / f"{key}.pkl"
    if f.exists():
        return pickle.loads(f.read_bytes())
    train = adata[tr].copy(); test = adata[te].copy()
    n_genes = min(n_genes, int((np.asarray((train.X > 0).sum(0)).ravel() > 0).sum()))
    sc.pp.highly_variable_genes(train, n_top_genes=n_genes, flavor="seurat_v3")
    genes = train.var_names[train.var["highly_variable"]]
    train = train[:, genes].copy(); test = test[:, genes].copy()
    for part in (train, test):
        sc.pp.normalize_total(part, target_sum=1e4)
        sc.pp.log1p(part)
    Xtr = train.X.toarray() if hasattr(train.X, "toarray") else np.asarray(train.X)
    Xte = test.X.toarray() if hasattr(test.X, "toarray") else np.asarray(test.X)
    s = StandardScaler().fit(Xtr)
    out = (s.transform(Xtr).astype(np.float64), s.transform(Xte).astype(np.float64), list(genes))
    f.write_bytes(pickle.dumps(out))
    return out
