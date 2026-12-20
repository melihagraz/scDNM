"""Leakage-safe PBMC3k multiclass benchmark for scDNM and reference labeling.

Primary comparison uses the six labels shared by the PBMC3k annotation and the
published Garnett hsPBMC marker taxonomy. CD14+ and FCGR3A+ monocytes are merged;
megakaryocytes are excluded because the published marker file has no definition.

The scDNM model is extended by one-vs-rest fitting without changing its binary
learner. The SingleR-compatible baseline follows the custom-reference idea:
pairwise markers are selected inside each outer training fold, Spearman
correlations are computed against training reference cells, and each label is
scored by the 0.8 quantile of its reference-cell correlations.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import sparse
from scipy.stats import rankdata
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler

from scdnm_v4 import ScDNM4


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
OUT = HERE / "multiclass_pbmc"
OUT.mkdir(exist_ok=True)
SEED = 2026
N_HVG = 2000


def load_shared_taxonomy():
    a = ad.read_h5ad(ROOT / "data" / "pbmc" / "pbmc3k_counts.h5ad")
    labels = a.obs["louvain"].astype(str).to_numpy()
    labels = np.where(np.isin(labels, ["CD14+ Monocytes", "FCGR3A+ Monocytes"]), "Monocytes", labels)
    keep = labels != "Megakaryocytes"
    return a[keep].copy(), labels[keep]


def fold_preprocess(a, tr, te, n_hvg=N_HVG):
    train = a[tr].copy()
    test = a[te].copy()
    sc.pp.highly_variable_genes(train, n_top_genes=n_hvg, flavor="seurat_v3")
    genes = train.var_names[train.var["highly_variable"]]
    train = train[:, genes].copy()
    test = test[:, genes].copy()
    for part in (train, test):
        matrix = part.X.tocsr().astype(np.float64)
        totals = np.asarray(matrix.sum(axis=1)).ravel()
        matrix = sparse.diags(1e4 / np.maximum(totals, 1.0)) @ matrix
        matrix.data = np.log1p(matrix.data)
        part.X = matrix
    xtr_log = train.X.toarray() if sparse.issparse(train.X) else np.asarray(train.X)
    xte_log = test.X.toarray() if sparse.issparse(test.X) else np.asarray(test.X)
    scaler = StandardScaler().fit(xtr_log)
    return (
        scaler.transform(xtr_log).astype(np.float64),
        scaler.transform(xte_log).astype(np.float64),
        xtr_log.astype(np.float32),
        xte_log.astype(np.float32),
        np.asarray(genes),
    )


def fit_scdnm_ovr(xtr, ytr, xte, n_classes, seed):
    scores = np.zeros((xte.shape[0], n_classes), dtype=np.float64)
    for cls in range(n_classes):
        model = ScDNM4(
            K=16,
            frac=0.2,
            k=4.0,
            wd=1e-3,
            wd_global=1e-2,
            lr=1e-2,
            drop=0.1,
            epochs=300,
            patience=25,
            batch=128,
            val_frac=0.15,
            n_models=5,
            seed=seed * 100 + cls,
            mode="staged",
            pool=1000,
        )
        model.fit(xtr, (ytr == cls).astype(int))
        scores[:, cls] = model.predict_proba(xte)
    return scores


def pairwise_marker_indices(x, y, n_classes, top_per_direction=50):
    selected = set()
    for left in range(n_classes):
        left_mean = x[y == left].mean(axis=0)
        for right in range(left + 1, n_classes):
            delta = left_mean - x[y == right].mean(axis=0)
            n = min(top_per_direction, len(delta))
            selected.update(np.argpartition(delta, -n)[-n:])
            selected.update(np.argpartition(delta, n - 1)[:n])
    return np.array(sorted(selected), dtype=int)


def row_rank_z(x):
    ranks = rankdata(x, axis=1, method="average").astype(np.float32)
    ranks -= ranks.mean(axis=1, keepdims=True)
    ranks /= ranks.std(axis=1, keepdims=True) + 1e-8
    return ranks


def predict_singler_compatible(xtr_log, ytr, xte_log, n_classes):
    markers = pairwise_marker_indices(xtr_log, ytr, n_classes)
    ref = row_rank_z(xtr_log[:, markers])
    query = row_rank_z(xte_log[:, markers])
    correlations = query @ ref.T / len(markers)
    scores = np.column_stack([
        np.quantile(correlations[:, ytr == cls], 0.8, axis=1)
        for cls in range(n_classes)
    ])
    return scores, len(markers)


def metric_row(fold, model, truth, pred, seconds, marker_count=None):
    return {
        "fold": fold,
        "model": model,
        "accuracy": accuracy_score(truth, pred),
        "balanced_accuracy": balanced_accuracy_score(truth, pred),
        "macro_f1": f1_score(truth, pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(truth, pred, average="weighted", zero_division=0),
        "seconds": seconds,
        "marker_count": marker_count,
    }


def main():
    a, labels = load_shared_taxonomy()
    encoder = LabelEncoder().fit(labels)
    y = encoder.transform(labels)
    classes = encoder.classes_.tolist()
    (OUT / "design.json").write_text(json.dumps({
        "dataset": "Scanpy PBMC3k processed tutorial object; integer counts reconstructed from .raw",
        "outer_cv": "Stratified 5-fold",
        "seed": SEED,
        "hvg": N_HVG,
        "classes": classes,
        "counts": pd.Series(labels).value_counts().to_dict(),
        "scdnm": "one-vs-rest scDNM-v4, K=16, k=4, P=1000, m=0.2P, B=5",
        "singler": "custom-reference compatible reproduction; pairwise fold-train markers, Spearman, 0.8 quantile",
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    metrics_partial = OUT / "fold_metrics_partial.csv"
    predictions_partial = OUT / "predictions_partial.csv"
    rows = pd.read_csv(metrics_partial).to_dict("records") if metrics_partial.exists() else []
    predictions = pd.read_csv(predictions_partial).to_dict("records") if predictions_partial.exists() else []
    completed = {
        int(fold) for fold, group in pd.DataFrame(rows).groupby("fold")
        if set(group["model"]) == {"SingleR-compatible", "scDNM-v4 OvR"}
    } if rows else set()
    if completed:
        print(f"resuming_after_completed_folds={sorted(completed)}", flush=True)
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    for fold, (tr, te) in enumerate(cv.split(np.zeros(len(y)), y), 1):
        if fold in completed:
            continue
        print(f"fold={fold} preprocessing", flush=True)
        xtr, xte, xtr_log, xte_log, genes = fold_preprocess(a, tr, te)

        start = time.time()
        single_scores, marker_count = predict_singler_compatible(xtr_log, y[tr], xte_log, len(classes))
        single_pred = single_scores.argmax(axis=1)
        rows.append(metric_row(fold, "SingleR-compatible", y[te], single_pred, time.time() - start, marker_count))
        for idx, true, pred in zip(te, y[te], single_pred):
            predictions.append({"fold": fold, "cell": a.obs_names[idx], "model": "SingleR-compatible",
                                "truth": classes[true], "prediction": classes[pred]})
        print(f"fold={fold} SingleR-compatible done", flush=True)

        start = time.time()
        scdnm_scores = fit_scdnm_ovr(xtr, y[tr], xte, len(classes), SEED + fold)
        scdnm_pred = scdnm_scores.argmax(axis=1)
        rows.append(metric_row(fold, "scDNM-v4 OvR", y[te], scdnm_pred, time.time() - start))
        for idx, true, pred in zip(te, y[te], scdnm_pred):
            predictions.append({"fold": fold, "cell": a.obs_names[idx], "model": "scDNM-v4 OvR",
                                "truth": classes[true], "prediction": classes[pred]})

        pd.DataFrame(rows).to_csv(metrics_partial, index=False)
        pd.DataFrame(predictions).to_csv(predictions_partial, index=False)
        print(f"fold={fold} scDNM done", flush=True)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / "fold_metrics.csv", index=False)
    pd.DataFrame(predictions).to_csv(OUT / "predictions.csv", index=False)
    summary = metrics.groupby("model").agg(
        folds=("fold", "count"),
        accuracy_mean=("accuracy", "mean"),
        accuracy_sd=("accuracy", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        balanced_accuracy_sd=("balanced_accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_sd=("macro_f1", "std"),
        weighted_f1_mean=("weighted_f1", "mean"),
        seconds_total=("seconds", "sum"),
    ).reset_index()
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
