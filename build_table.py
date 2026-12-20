import glob, numpy as np, pandas as pd
from scipy.stats import wilcoxon
T = [  # task label, files, previous result (old scDNM, old protocol), note
 ("Paul15 7MEP–10GMP", ["final_paul15_2026-7-123.csv"] + glob.glob("final_paul15_*_1_hvg500-1000-2000.csv"), 95.63, "makale taslağı, uyarlanabilir scDNM"),
 ("Paul15 14Mo–13Baso", glob.glob("final_paul15_mo_baso_2026_*hvg*.csv"), 75.41, "veri seti raporu, 5-kat CV"),
 ("Paul15 3Ery–16Neu", glob.glob("final_paul15_ery_neu_2026_*hvg*.csv"), 99.68, "veri seti raporu, 5-kat CV"),
 ("PBMC3k CD4 T–CD8 T", glob.glob("final_pbmc_cd4_cd8_2026_*hvg*.csv"), 94.70, "veri seti raporu, 5-kat CV"),
 ("PBMC3k CD4 T–CD14+ Mono", glob.glob("final_pbmc_cd4_mono_2026_*hvg*.csv"), 99.92, "veri seti raporu, 5-kat CV"),
 ("Nestorowa HSPC–Prog", glob.glob("final_nestorowa_*_hvg4000-8000.csv"), 84.51, "Nestorowa deney raporu"),
]
M = ["scDNM (orijinal)", "scDNM-v4 (sinaptik DNM)", "XGBoost", "Random Forest", "Logistic Regression", "SVM (RBF)", "Neural Network (MLP)"]
rows = []
for task, fs, prev, note in T:
    d = pd.concat([pd.read_csv(f) for f in fs]).drop_duplicates(["Repeat", "Fold", "Model"])
    v4 = d[d.Model == M[1]].set_index(["Repeat", "Fold"])
    d = d.set_index(["Repeat", "Fold"]).loc[lambda x: x.index.isin(v4.index)].reset_index()
    r = {"Görev": task, "Kat": len(v4), "Önceki sonuç": prev}
    acc = {}
    for m in M:
        g = d[d.Model == m]
        if len(g) == len(v4):
            acc[m] = g.Accuracy.mean() * 100
            r[m] = f"{g.Accuracy.mean()*100:.2f} ± {g.Accuracy.std()*100:.2f}"
        else:
            r[m] = "–"
    ranked = sorted([m for m in acc if m != M[0]], key=lambda m: -acc[m])
    r["v4 sırası (orijinal hariç)"] = 1 + sum(acc[m] > acc[M[1]] + 1e-9 for m in ranked)
    o = d[d.Model == M[0]].set_index(["Repeat", "Fold"])
    if len(o) == len(v4):
        dif = v4.Accuracy - o.loc[v4.index].Accuracy
        r["v4 − orijinal (puan)"] = f"{dif.mean()*100:+.2f}" + (f" (p={wilcoxon(dif).pvalue:.3f})" if (dif != 0).any() else "")
    r["En iyi"] = max(acc, key=acc.get)
    r["Önceki sonucun kaynağı"] = note
    rows.append(r)
R = pd.DataFrame(rows)
R.to_csv("tablo_tum_gorevler.csv", index=False)
pd.set_option("display.width", 300); pd.set_option("display.max_columns", 30)
print(R.to_string(index=False))
