"""Evaluate conventional multiclass classifiers on the exact 5 PBMC3k folds.

Uses the same six-class taxonomy, stratified five-fold split (seed=2026), and
fold-level preprocessing (2,000 HVGs) as multiclass_pbmc_benchmark.py.
"""
import os
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("NUMBA_CACHE_DIR", str(HERE / "cache" / "numba"))
os.environ.setdefault("MPLCONFIGDIR", str(HERE / "cache" / "mpl"))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from xgboost import XGBClassifier

import multiclass_pbmc_benchmark as mpb

OUT = HERE / "multiclass_pbmc"


def main():
    adata, labels = mpb.load_shared_taxonomy()
    enc = LabelEncoder().fit(labels)
    y = enc.transform(labels)
    cv = StratifiedKFold(5, shuffle=True, random_state=mpb.SEED)

    models = {
        "Random Forest": lambda s: RandomForestClassifier(
            300, max_features=0.2, n_jobs=1, random_state=s
        ),
        "Logistic Regression": lambda s: LogisticRegression(C=0.01, max_iter=5000),
        "XGBoost": lambda s: XGBClassifier(
            n_estimators=300, max_depth=3, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, n_jobs=1, random_state=s
        ),
        "SVM (RBF)": lambda s: SVC(C=5.0, gamma="scale", random_state=s),
    }

    rows = []
    for fold, (tr, te) in enumerate(cv.split(np.zeros(len(y)), y), 1):
        xtr, xte, _, _, _ = mpb.fold_preprocess(adata, tr, te, n_hvg=mpb.N_HVG)
        for name, factory in models.items():
            t0 = time.time()
            m = factory(mpb.SEED + fold).fit(xtr, y[tr])
            pred = m.predict(xte)
            dt = time.time() - t0
            rows.append(dict(
                fold=fold,
                model=name,
                accuracy=accuracy_score(y[te], pred),
                balanced_accuracy=balanced_accuracy_score(y[te], pred),
                macro_f1=f1_score(y[te], pred, average="macro", zero_division=0),
                weighted_f1=f1_score(y[te], pred, average="weighted", zero_division=0),
                seconds=dt,
            ))

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "baselines_fold_metrics.csv", index=False)
    summary = df.groupby("model", sort=False).agg(
        folds=("fold", "count"),
        accuracy_mean=("accuracy", "mean"),
        accuracy_sd=("accuracy", "std"),
        balanced_accuracy_mean=("balanced_accuracy", "mean"),
        balanced_accuracy_sd=("balanced_accuracy", "std"),
        macro_f1_mean=("macro_f1", "mean"),
        macro_f1_sd=("macro_f1", "std"),
        weighted_f1_mean=("weighted_f1", "mean"),
        weighted_f1_sd=("weighted_f1", "std"),
        seconds_mean=("seconds", "mean"),
    ).reset_index()
    summary.to_csv(OUT / "baselines_summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
