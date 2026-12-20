"""Ablation of scDNM-v4 with a fixed configuration (no inner tuning), same outer folds as the
main comparison (seed 2026; Nestorowa seed 11). HVG = the value v4 selected most often per task."""
import common  # noqa
import sys, time, json, numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score
from sklearn.model_selection import StratifiedKFold
from common import load, preprocess
from scdnm_v4 import ScDNM4
TASKS = {"paul15": (2026, 2000), "paul15_mo_baso": (2026, 4000), "paul15_ery_neu": (2026, 2000),
         "pbmc_cd4_cd8": (2026, 4000), "pbmc_cd4_mono": (2026, 1000), "nestorowa": (11, 8000)}
BASE = dict(mode="staged", pool=1000, frac=0.2)
VARIANTS = {
    "Tam model": {},
    "Global yol yok": dict(mode="dnm"),
    "Dendrit yok (yalnız global)": dict(dendrites=False),
    "Sinaps katmanı yok": dict(synapse=False),
    "Gözetimli gen havuzu yok": dict(pool=None, frac=0.1),
    "Tek ağ (ensemble yok)": dict(n_models=1),
}
if __name__ == "__main__":
  task = sys.argv[1]; seed, ng = TASKS[task]
  adata, y = load(task); rows = []
  out = f"ablation_{task}.csv"
  for fold, (tr, te) in enumerate(StratifiedKFold(5, shuffle=True, random_state=seed).split(np.zeros(len(y)), y), 1):
      Xtr, Xte, _ = preprocess(adata, tr, te, ng)
      for name, v in VARIANTS.items():
          t = time.time()
          m = ScDNM4(seed=100 * fold, **{**BASE, **v}).fit(Xtr, y[tr]); p = m.predict_proba(Xte)
          rows.append(dict(Task=task, Fold=fold, Variant=name, HVG=ng, Accuracy=accuracy_score(y[te], p >= .5),
                           AUC=roc_auc_score(y[te], p), F1=f1_score(y[te], p >= .5), sec=time.time() - t))
          print(rows[-1], flush=True)
          pd.DataFrame(rows).to_csv(out, index=False)
