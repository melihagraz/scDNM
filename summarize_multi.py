import glob, numpy as np, pandas as pd
from scipy.stats import wilcoxon
pd.set_option("display.width", 220)
files = {"Paul15 7MEP–10GMP": ["final_paul15_2026-7-123.csv", "final_paul15_2026_1_hvg500-1000-2000.csv", "final_paul15_7_1_hvg500-1000-2000.csv", "final_paul15_123_1_hvg500-1000-2000.csv"],
         "Nestorowa HSPC–Prog": glob.glob("final_nestorowa_*_5_hvg4000-8000.csv")}
for t in ["paul15_mo_baso", "paul15_ery_neu", "pbmc_cd4_cd8", "pbmc_cd4_mono"]:
    files[t] = glob.glob(f"final_{t}_2026_6_hvg*.csv")
keep = ["scDNM-v4 (sinaptik DNM)", "XGBoost", "Random Forest", "SVM (RBF)", "Logistic Regression", "Neural Network (MLP)"]
rows = []
for task, fs in files.items():
    fs = [f for f in fs if glob.glob(f)]
    if not fs: continue
    d = pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates(["Repeat", "Fold", "Model"])
    d = d[d.Model.isin(keep)]
    # use only folds where v4 exists
    v = d[d.Model == keep[0]].set_index(["Repeat", "Fold"])
    d = d.set_index(["Repeat", "Fold"]).loc[lambda x: x.index.isin(v.index)].reset_index()
    for m, g in d.groupby("Model"):
        r = dict(Task=task, Model=m, n=len(g), Acc=g.Accuracy.mean()*100, Acc_sd=g.Accuracy.std()*100,
                 AUC=g.AUC.mean()*100, F1=g.F1.mean()*100)
        if m != keep[0]:
            o = g.set_index(["Repeat", "Fold"]); i = v.index.intersection(o.index)
            dif = v.loc[i, "Accuracy"] - o.loc[i, "Accuracy"]
            r["v4_minus"] = dif.mean()*100
            r["p"] = wilcoxon(dif).pvalue if (dif != 0).any() else 1.0
        rows.append(r)
R = pd.DataFrame(rows)
R["rank"] = R.groupby("Task").Acc.rank(ascending=False, method="min")
for t, g in R.groupby("Task", sort=False):
    print("\n==", t); print(g.sort_values("Acc", ascending=False).drop(columns="Task").round(3).to_string(index=False))
R.to_csv("multi_summary.csv", index=False)
print("\nv4 rank per task:\n", R[R.Model == keep[0]][["Task", "rank", "Acc", "AUC"]].round(2).to_string(index=False))
