"""Re-run the 'no dendrites' ablation with a smaller learning rate (1e-3) for the global path:
at lr=1e-2 the linear-only model overfits in the first epoch on the imbalanced CD4-CD8 task, early
stopping keeps the all-zero initial weights and every cell gets p=0.5 (accuracy 21.6%, AUC 0.5)."""
import common  # noqa
import sys, time, numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from sklearn.model_selection import StratifiedKFold
from common import load, preprocess
from scdnm_v4 import ScDNM4
from ablation import TASKS, BASE
task = sys.argv[1]; seed, ng = TASKS[task]
adata, y = load(task); rows = []
for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y), 1):
    Xtr, Xte, _ = preprocess(adata, tr, te, ng); t = time.time()
    m = ScDNM4(seed=100 * fold, **{**BASE, "dendrites": False, "prior_bias": True}).fit(Xtr, y[tr]); p = m.predict_proba(Xte)
    rows.append(dict(Task=task, Fold=fold, Variant="Dendrit yok (yalnız global)", HVG=ng, Accuracy=accuracy_score(y[te], p >= .5),
                     AUC=roc_auc_score(y[te], p), F1=f1_score(y[te], p >= .5), sec=time.time() - t))
d = pd.read_csv(f"ablation_{task}.csv"); d = d[d.Variant != "Dendrit yok (yalnız global)"]
pd.concat([d, pd.DataFrame(rows)]).to_csv(f"ablation_{task}.csv", index=False)
print(task, pd.DataFrame(rows).Accuracy.mean())
