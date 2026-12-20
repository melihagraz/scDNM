"""Fresh, fully nested evaluation (outer folds never used during development).

Outer: stratified 5-fold, NEW seeds (not 42, on which the project iterated).
Inner: stratified 3-fold CV inside each outer-train; criterion = mean inner
       log-loss (smooth, less noisy than accuracy on a single split).
Threshold: fixed 0.5 for every model (classes are balanced).
HVG grid {500, 1000, 2000} for every model (equal search budget idea).
"""
import common  # noqa: F401  (sets sys.path / data paths)
import sys, time, json
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, log_loss, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
from common import load, preprocess
from scdnm_v2 import ScDNM2, ScDNM3, make_mask
from scdnm_v4 import ScDNM4
from scdnm_improved_experiment import ScDNM, make_index_mask

ds = sys.argv[1]; seeds = [int(s) for s in sys.argv[2].split(",")]
models_arg = sys.argv[3].split(",") if len(sys.argv) > 3 else None
HVG = tuple(int(h) for h in sys.argv[4].split(",")) if len(sys.argv) > 4 else (500, 1000, 2000)


class OrigWrap:  # original scDNM, original training, only protocol changed
    def __init__(self, K, seed): self.K, self.seed = K, seed
    def fit(self, X, y):
        self.m = ScDNM(X.shape[1], make_index_mask(X.shape[1], self.K), seed=self.seed, lr=0.01, l2=0.0).fit_staged(X, y, 1500); return self
    def predict_proba(self, X): return self.m.predict_proba(X)


class V3Wrap:
    def __init__(self, K, l2g, seed, cls=ScDNM3): self.K, self.l2g, self.seed, self.cls = K, l2g, seed, cls
    def fit(self, X, y):
        self.m = self.cls(make_mask("random", X, y, self.K, seed=self.seed), l2_global=self.l2g,
                          l2_dend=1e-2, seed=self.seed).fit(X, y); return self
    def predict_proba(self, X): return self.m.predict_proba(X)


GRID = {
    "scDNM (orijinal)": [dict(K=k) for k in (2, 3)],
    "scDNM-v2 (residual)": [dict(K=8, l2g=l, cls=ScDNM2) for l in (0.03, 0.1)],
    "scDNM-v3 (residual+sinaps)": [dict(K=8, l2g=l) for l in (0.03, 0.1)],
    "scDNM-v4 (sinaptik DNM)": [dict(frac=0.1), dict(pool=1000, frac=0.2)],
    "Logistic Regression": [dict(C=c) for c in (0.003, 0.01, 0.1)],
    "Random Forest": [dict(max_features=f, min_samples_leaf=l) for f, l in (("sqrt", 1), ("sqrt", 3), (0.2, 1))],
    "XGBoost": [dict(max_depth=d, learning_rate=lr) for d, lr in ((2, 0.05), (3, 0.05), (4, 0.05))],
    "SVM (RBF)": [dict(C=c) for c in (0.5, 1.0, 5.0)],
    "Neural Network (MLP)": [dict(hidden=h, alpha=a) for h, a in (((100,), 1e-3), ((100,), 1e-1), ((50, 25), 1e-2))],
}
import os
if os.environ.get("SMALL"):
    GRID["Logistic Regression"] = [dict(C=0.003), dict(C=0.01)]
    GRID["Random Forest"] = [dict(max_features="sqrt", min_samples_leaf=1), dict(max_features=0.2, min_samples_leaf=1)]
    GRID["XGBoost"] = [dict(max_depth=3, learning_rate=0.05), dict(max_depth=4, learning_rate=0.05)]
    GRID["SVM (RBF)"] = [dict(C=1.0), dict(C=5.0)]
if models_arg: GRID = {k: v for k, v in GRID.items() if k in models_arg}


def build(name, c, seed):
    if name == "scDNM (orijinal)": return OrigWrap(c["K"], seed)
    if name.startswith("scDNM-v4"): return ScDNM4(mode="staged", seed=seed, **c)
    if name.startswith("scDNM-v"): return V3Wrap(seed=seed, **c)
    if name == "Logistic Regression": return LogisticRegression(C=c["C"], max_iter=5000)
    if name == "Random Forest": return RandomForestClassifier(300, max_features=c["max_features"], min_samples_leaf=c["min_samples_leaf"], n_jobs=1, random_state=seed)
    if name == "XGBoost": return XGBClassifier(n_estimators=300, max_depth=c["max_depth"], learning_rate=c["learning_rate"], subsample=.8, colsample_bytree=.8, n_jobs=1, random_state=seed)
    if name == "SVM (RBF)": return SVC(C=c["C"], gamma="scale", probability=True, random_state=seed)
    if name == "Neural Network (MLP)": return MLPClassifier(c["hidden"], alpha=c["alpha"], max_iter=1500, early_stopping=True, n_iter_no_change=40, random_state=seed)


def proba(m, X):
    p = m.predict_proba(X); p = p[:, 1] if p.ndim == 2 else p
    return np.clip(p, 1e-6, 1 - 1e-6)


adata, y = load(ds)
rows = []
OUTF = f"final_{ds}_{sys.argv[2].replace(',', '-')}{'_' + str(len(GRID)) if models_arg else ''}{'_hvg' + sys.argv[4].replace(',', '-') if len(sys.argv) > 4 else ''}.csv"
import os as _os
if _os.environ.get('FOLDS'): OUTF = OUTF.replace('.csv', '_folds' + _os.environ['FOLDS'].replace(',', '') + '.csv')
_FOLDS = [int(f) for f in _os.environ['FOLDS'].split(',')] if _os.environ.get('FOLDS') else None
if _os.path.exists(OUTF):  # resume
    rows = pd.read_csv(OUTF).to_dict("records")
done = {(r["Repeat"], r["Fold"], r["Model"]) for r in rows}
for rep in seeds:
    outer = StratifiedKFold(5, shuffle=True, random_state=rep)
    for fold, (otr, ote) in enumerate(outer.split(np.zeros(len(y)), y), 1):
        inner = list(StratifiedKFold(3, shuffle=True, random_state=rep * 10 + fold).split(np.zeros(len(otr)), y[otr]))
        for name, configs in GRID.items():
            if _FOLDS and fold not in _FOLDS:
                continue
            if (rep, fold, name) in done:
                continue
            t0 = time.time(); scores = []
            for ng in HVG:
                for ci, c in enumerate(configs):
                    ll = []
                    for itr, iva in inner:
                        Xa, Xb, _ = preprocess(adata, otr[itr], otr[iva], ng)
                        m = build(name, c, 100 * fold + ci).fit(Xa, y[otr[itr]])
                        ll.append(log_loss(y[otr[iva]], proba(m, Xb), labels=[0, 1]))
                    scores.append((np.mean(ll), ng, ci))
            best_ll, ng, ci = min(scores)
            Xtr, Xte, _ = preprocess(adata, otr, ote, ng)
            m = build(name, configs[ci], 100 * fold + ci).fit(Xtr, y[otr])
            p = proba(m, Xte); pred = (p >= .5).astype(int); yt = y[ote]
            share = (m.dendrite_share(Xte) if hasattr(m, "dendrite_share") else m.m.dendrite_share(Xte) if hasattr(m, "m") and hasattr(m.m, "dendrite_share") else np.nan)
            rows.append(dict(Repeat=rep, Fold=fold, Model=name, HVG=ng, Config=json.dumps(configs[ci], default=str),
                             Inner_LogLoss=best_ll, Accuracy=accuracy_score(yt, pred), AUC=roc_auc_score(yt, p),
                             F1=f1_score(yt, pred), Precision=precision_score(yt, pred), Recall=recall_score(yt, pred),
                             Test_LogLoss=log_loss(yt, p), Dendrite_share=share, sec=time.time() - t0))
            print(f"rep={rep} fold={fold} {name:28s} hvg={ng} cfg={configs[ci]} acc={rows[-1]['Accuracy']:.4f} auc={rows[-1]['AUC']:.4f} ({time.time()-t0:.0f}s)", flush=True)
            pd.DataFrame(rows).to_csv(OUTF, index=False)
