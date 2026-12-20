"""Development check on TRAINING data only (outer test folds never touched).
Uses outer-train of fold 1 (seed 42) split 75/25 into dev-train/dev-val.
"""
import common  # noqa: F401  (sets sys.path / data paths)
import sys, time
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier
from common import load, preprocess
from scdnm_v2 import ScDNM2, make_mask
from scdnm_improved_experiment import ScDNM, make_index_mask

ds = sys.argv[1]
adata, y = load(ds)
tr, _ = next(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
dtr, dva = train_test_split(tr, test_size=0.25, stratify=y[tr], random_state=99)
rows = []
for NG in (500, 1000, 2000):
    Xt, Xv, _ = preprocess(adata, dtr, dva, NG); yt, yv = y[dtr], y[dva]
    def rec(name, p, extra=None):
        rows.append(dict(HVG=NG, model=name, acc=accuracy_score(yv, p >= .5), auc=roc_auc_score(yv, p), **(extra or {})))
    rec("XGB d3", XGBClassifier(n_estimators=250, max_depth=3, learning_rate=0.05, subsample=.8,
                                colsample_bytree=.8, n_jobs=2, random_state=0).fit(Xt, yt).predict_proba(Xv)[:, 1])
    for C in (0.003, 0.01, 0.1):
        rec(f"LR C={C}", LogisticRegression(C=C, max_iter=5000).fit(Xt, yt).predict_proba(Xv)[:, 1])
    rec("scDNM orig K=3", ScDNM(NG, make_index_mask(NG, 3), seed=1, lr=.01, l2=0).fit_staged(Xt, yt, 1500).predict_proba(Xv))
    for K in (4, 8, 16):
        for mk in ("index", "random"):
            for l2d in (1e-3, 1e-2):
                for l2g in (1e-2, 1e-1):
                    t = time.time()
                    m = ScDNM2(make_mask(mk, Xt, yt, K, seed=1), l2_global=l2g, l2_dend=l2d, seed=1).fit(Xt, yt)
                    rec(f"v2 K={K} {mk} l2d={l2d} l2g={l2g}", m.predict_proba(Xv),
                        dict(share=m.dendrite_share(Xv), lg=m.loss_global_, ld=m.loss_dend_, lj=m.loss_joint_, sec=time.time() - t))
    print(NG, flush=True)
df = pd.DataFrame(rows)
df.to_csv(f"out_dev_{ds}.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 300)
print(df.round(4).to_string())
