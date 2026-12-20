"""Diagnostics 1: what does the staged scDNM actually learn?
Fixed config per dataset, 5 outer folds (seed 42, identical to project).
"""
import common  # noqa: F401  (sets sys.path / data paths)
import sys
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, log_loss
from sklearn.model_selection import StratifiedKFold
from common import load, preprocess
from scdnm_improved_experiment import ScDNM, make_index_mask

ds = sys.argv[1]; NG = int(sys.argv[2]) if len(sys.argv) > 2 else 500
adata, y = load(ds)
cv = StratifiedKFold(5, shuffle=True, random_state=42)
rows = []
for fold, (tr, te) in enumerate(cv.split(np.zeros(len(y)), y), 1):
    Xtr, Xte, _ = preprocess(adata, tr, te, NG)
    ytr, yte = y[tr], y[te]
    for K in (2, 3, 10):
        mask = make_index_mask(Xtr.shape[1], K)
        m = ScDNM(Xtr.shape[1], mask, seed=12000 + fold, lr=0.01, l2=0.0)
        # stage 1 only
        half = 750
        for _ in range(half):
            g = m._grads(Xtr, ytr, train_global=False, train_dendrites=True)
            for k in ("Wd", "bd", "V"):
                m.params[k] -= m.lr * g[k]
            m.params["V"] = np.clip(m.params["V"], 0.01, 2.0)
        p1_tr = m.predict_proba(Xtr); p1_te = m.predict_proba(Xte)
        Wd0 = m.params["Wd"].copy()
        logit_d_tr = (m.forward(Xtr)[1] @ m.params["V"]).ravel()
        # stage 2
        for _ in range(750):
            g = m._grads(Xtr, ytr, train_global=True, train_dendrites=False)
            for k in ("Wg", "bg"):
                m.params[k] -= m.lr * g[k]
        p_tr = m.predict_proba(Xtr); p_te = m.predict_proba(Xte)
        glog_tr = (Xtr @ m.params["Wg"] + m.params["bg"]).ravel()
        # global-only: same stage-2 GD but dendrite contribution removed
        g_only = ScDNM(Xtr.shape[1], mask, seed=12000 + fold, lr=0.01, l2=0.0)
        g_only.params["V"][:] = 0.0
        for _ in range(750):
            g = g_only._grads(Xtr, ytr, train_global=True, train_dendrites=False)
            for k in ("Wg", "bg"):
                g_only.params[k] -= g_only.lr * g[k]
        pg_te = g_only.predict_proba(Xte)
        rows.append(dict(
            fold=fold, K=K,
            stage1_min_train_prob=p1_tr.min(),
            stage1_frac_pred_pos_train=(p1_tr >= .5).mean(),
            stage1_train_logloss=log_loss(ytr, p1_tr),
            stage1_test_auc=roc_auc_score(yte, p1_te),
            V_final=np.round(m.params["V"].ravel(), 3).tolist(),
            sd_dendrite_logit=logit_d_tr.std(), sd_global_logit=glog_tr.std(),
            full_train_acc=accuracy_score(ytr, p_tr >= .5),
            full_train_logloss=log_loss(ytr, p_tr),
            full_test_acc=accuracy_score(yte, p_te >= .5),
            full_test_auc=roc_auc_score(yte, p_te),
            globalonly_test_acc=accuracy_score(yte, pg_te >= .5),
            globalonly_test_auc=roc_auc_score(yte, pg_te),
        ))
    # converged reference models
    for C in (0.01, 0.1, 1.0):
        lr = LogisticRegression(C=C, max_iter=5000).fit(Xtr, ytr)
        p = lr.predict_proba(Xte)[:, 1]
        rows.append(dict(fold=fold, K=f"LR C={C}", full_test_acc=accuracy_score(yte, p >= .5),
                         full_test_auc=roc_auc_score(yte, p),
                         full_train_acc=lr.score(Xtr, ytr)))
    print(fold, flush=True)

df = pd.DataFrame(rows)
df.to_csv(f"out_diag1_{ds}_{NG}.csv", index=False)
num = df.drop(columns=["V_final"]).groupby("K").mean(numeric_only=True).drop(columns="fold")
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(num.T.round(4))
print(df[df.K.isin([2, 3, 10])][["fold", "K", "V_final"]].to_string())
