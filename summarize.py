import glob
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

pd.set_option("display.width", 250)
out = []
for ds, files in (("Paul15 7MEP-10GMP", ["final_paul15_2026-7-123.csv"]),
                  ("Nestorowa HSPC-Prog", sorted(glob.glob("final_nestorowa_*.csv")))):
    d = pd.concat([pd.read_csv(f) for f in files])
    d = d.drop_duplicates(["Repeat", "Fold", "Model"])
    n_rep = d.groupby("Model").Repeat.nunique()
    s = (d.groupby("Model")[["Accuracy", "AUC", "F1"]].agg(["mean", "std"])
         .sort_values(("Accuracy", "mean"), ascending=False))
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s["n_folds"] = d.groupby("Model").size(); s["HVG_mode"] = d.groupby("Model").HVG.agg(lambda x: x.mode()[0])
    s.insert(0, "Dataset", ds)
    out.append(s.reset_index())
    print("\n==", ds, files); print(s.round(4).to_string())
    # paired tests on the folds every model shares
    ref = "scDNM (orijinal)"
    common = d.groupby(["Repeat", "Fold"]).Model.nunique()
    for other in [m for m in d.Model.unique() if m != ref]:
        a = d[d.Model == ref].set_index(["Repeat", "Fold"]); b = d[d.Model == other].set_index(["Repeat", "Fold"])
        idx = a.index.intersection(b.index)
        for met in ("Accuracy", "AUC"):
            diff = b.loc[idx, met] - a.loc[idx, met]
            p = wilcoxon(diff).pvalue if (diff != 0).any() else 1.0
            print(f"  {other:28s} - scDNM(orij) {met}: {diff.mean()*100:+.2f} pp (n={len(idx)}, p={p:.3f})")
pd.concat(out).to_csv("final_summary.csv", index=False)
