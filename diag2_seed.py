"""Re-run the project's exact adaptive scDNM protocol (scdnm_dendrite_tuning.py)
on Paul15 with new outer seeds, to see how much of 95.63% was split-specific."""
import common  # noqa: F401  (sets sys.path / data paths)
import sys, numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from common import load, preprocess
from scdnm_dendrite_tuning import build_mask, HVG_OPTIONS, DENDRITE_OPTIONS, MASK_OPTIONS
from scdnm_hvg_tuning import best_threshold
from scdnm_improved_experiment import ScDNM
adata, y = load("paul15"); rows = []
for seed in [int(s) for s in sys.argv[1].split(",")]:
    cv = StratifiedKFold(5, shuffle=True, random_state=seed)
    for fold, (otr, ote) in enumerate(cv.split(np.zeros(len(y)), y), 1):
        a, b = train_test_split(np.arange(len(otr)), test_size=.2, stratify=y[otr], random_state=seed + fold)
        itr, iva = otr[a], otr[b]; ch = []
        for ng in HVG_OPTIONS:
            Xi, Xv, _ = preprocess(adata, itr, iva, ng)
            for K in DENDRITE_OPTIONS:
                for mk in MASK_OPTIONS:
                    m = ScDNM(ng, build_mask(mk, Xi, y[itr], K), seed=12000 + fold, lr=.01, l2=0).fit_staged(Xi, y[itr], 1500)
                    p = m.predict_proba(Xv); acc, f1, th = best_threshold(y[iva], p)
                    ch.append((acc, f1, roc_auc_score(y[iva], p), ng, K, mk, th))
        acc_i, _, _, ng, K, mk, th = max(ch, key=lambda t: (t[0], t[1], t[2]))
        Xtr, Xte, _ = preprocess(adata, otr, ote, ng)
        m = ScDNM(ng, build_mask(mk, Xtr, y[otr], K), seed=12000 + fold, lr=.01, l2=0).fit_staged(Xtr, y[otr], 1500)
        p = m.predict_proba(Xte)
        rows.append(dict(seed=seed, fold=fold, HVG=ng, K=K, mask=mk, thr=th, inner_acc=acc_i,
                         acc=accuracy_score(y[ote], p >= th), acc_at_05=accuracy_score(y[ote], p >= .5), auc=roc_auc_score(y[ote], p)))
        print(rows[-1], flush=True)
df = pd.DataFrame(rows); df.to_csv("out_diag2_seed.csv", index=False)
print(df.groupby("seed")[["inner_acc", "acc", "acc_at_05", "auc"]].mean())
print(df[["inner_acc", "acc", "acc_at_05", "auc"]].agg(["mean", "std"]))
