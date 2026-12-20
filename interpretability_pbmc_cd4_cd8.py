"""5-fold synaptic interpretability analysis on PBMC3k CD4 T vs CD8 T.

Fits scDNM-v4 across the same five stratified outer folds (seed=2026) used in
the main comparison, extracts learned dendritic synaptic contributions and
thresholds strictly from training folds (mapped back to log1p-normalized
expression), saves fold-aggregated gene statistics, and generates Figure 4.
"""
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
os.environ.setdefault("NUMBA_CACHE_DIR", str(HERE / "cache" / "numba"))
os.environ.setdefault("MPLCONFIGDIR", str(HERE / "cache" / "mpl"))

import numpy as np
import pandas as pd
import scanpy as sc
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import common
from scdnm_v4 import ScDNM4

SEED = 2026
N_HVG = 2000
OUT_CSV = HERE / "interpretability_pbmc_cd4_cd8.csv"
OUT_FIG = HERE / "manuscript_revised" / "fig4_interpretability.png"


def preprocess_with_scaler(adata, tr, te, n_genes=N_HVG):
    train = adata[tr].copy()
    test = adata[te].copy()
    sc.pp.highly_variable_genes(train, n_top_genes=n_genes, flavor="seurat_v3")
    genes = np.asarray(train.var_names[train.var["highly_variable"]])
    train = train[:, genes].copy()
    test = test[:, genes].copy()
    for part in (train, test):
        sc.pp.normalize_total(part, target_sum=1e4)
        sc.pp.log1p(part)
    xtr_log = train.X.toarray() if hasattr(train.X, "toarray") else np.asarray(train.X)
    xte_log = test.X.toarray() if hasattr(test.X, "toarray") else np.asarray(test.X)
    scaler = StandardScaler().fit(xtr_log)
    xtr = scaler.transform(xtr_log).astype(np.float64)
    xte = scaler.transform(xte_log).astype(np.float64)
    return xtr, xte, xtr_log, xte_log, genes, scaler


def extract_fold_synapses(model, xtr, xtr_log, ytr, genes, scaler):
    """Return per-gene aggregated synaptic contribution and strongest synapse in one fold."""
    xt = torch.tensor(xtr, dtype=torch.float32)
    recs = {}
    with torch.no_grad():
        for net in model.models_:
            idx = net.idx.numpy()
            w = net.w.detach().numpy()
            q = net.q.detach().numpy()
            a = net.a.detach().numpy()
            v = net.v.detach().numpy()
            xs = xt[:, net.idx]
            s = torch.sigmoid(net.k * (xs * net.w - net.q)).numpy()
            z = torch.sigmoid((torch.tensor(s) * net.a).sum(2) + net.b).numpy()
            dz = (z * (1.0 - z)).mean(axis=0)
            s_diff = s[ytr == 1].mean(axis=0) - s[ytr == 0].mean(axis=0)
            for j in range(idx.shape[0]):
                for m_i in range(idx.shape[1]):
                    gi = int(idx[j, m_i])
                    gname = str(genes[gi])
                    signed_eff = float(v[j] * dz[j] * a[j, m_i] * s_diff[j, m_i])
                    expr_dir = float(v[j] * dz[j] * a[j, m_i] * w[j, m_i])
                    th_std = float(q[j, m_i] / (w[j, m_i] + 1e-12))
                    th_log = float(scaler.mean_[gi] + scaler.scale_[gi] * th_std)
                    r = recs.setdefault(gname, {
                        "abs_eff": 0.0,
                        "expr_dir": 0.0,
                        "n_syn": 0,
                        "best_syn": None,
                        "cd4_mean": float(xtr_log[ytr == 0, gi].mean()),
                        "cd8_mean": float(xtr_log[ytr == 1, gi].mean()),
                    })
                    r["abs_eff"] += abs(signed_eff)
                    r["expr_dir"] += expr_dir
                    r["n_syn"] += 1
                    cand = (abs(signed_eff), th_log, float(w[j, m_i]), float(q[j, m_i]),
                            float(scaler.mean_[gi]), float(scaler.scale_[gi]))
                    if r["best_syn"] is None or cand[0] > r["best_syn"][0]:
                        r["best_syn"] = cand
    return recs


def main():
    import sys
    replot_only = "--replot" in sys.argv
    adata, y = common.load("pbmc_cd4_cd8")  # y=1: CD8 T, y=0: CD4 T
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)

    if replot_only and OUT_CSV.exists():
        agg = pd.read_csv(OUT_CSV)
        tr, te = next(cv.split(np.zeros(len(y)), y))
        xtr, _, xtr_log, _, genes, scaler = preprocess_with_scaler(adata, tr, te, N_HVG)
        model = ScDNM4(
            mode="staged", pool=1000, frac=0.2, K=16, k=4.0,
            n_models=5, seed=100
        ).fit(xtr, y[tr])
        recs = extract_fold_synapses(model, xtr, xtr_log, y[tr], genes, scaler)
        fold1_cache = (xtr_log, y[tr], genes, recs)
    else:
        fold_rows = []
        fold1_cache = None
        accs, aucs, shares = [], [], []

        for fold, (tr, te) in enumerate(cv.split(np.zeros(len(y)), y), 1):
            xtr, xte, xtr_log, _, genes, scaler = preprocess_with_scaler(adata, tr, te, N_HVG)
            model = ScDNM4(
                mode="staged", pool=1000, frac=0.2, K=16, k=4.0,
                n_models=5, seed=100 * fold
            ).fit(xtr, y[tr])
            p = model.predict_proba(xte)
            acc = accuracy_score(y[te], p >= 0.5) * 100
            auc = roc_auc_score(y[te], p)
            share = model.dendrite_share(xte)
            accs.append(acc); aucs.append(auc); shares.append(share)
            print(f"fold={fold} acc={acc:.2f}% auc={auc:.4f} dendrite_share={share:.3f}", flush=True)

            recs = extract_fold_synapses(model, xtr, xtr_log, y[tr], genes, scaler)
            ranked = sorted(recs.items(), key=lambda kv: -kv[1]["abs_eff"])
            rank_map = {g: i for i, (g, _) in enumerate(ranked, 1)}
            for g, r in recs.items():
                _, th_log, w_val, q_val, mu_val, sd_val = r["best_syn"]
                fold_rows.append(dict(
                    fold=fold, gene=g, rank=rank_map[g],
                    abs_eff=r["abs_eff"],
                    dir_cd8=1 if r["expr_dir"] > 0 else -1,
                    n_syn=r["n_syn"],
                    top_th_log=th_log,
                    top_w=w_val, top_q=q_val,
                    mu=mu_val, sd=sd_val,
                    cd4_mean=r["cd4_mean"], cd8_mean=r["cd8_mean"],
                ))
            if fold == 1:
                fold1_cache = (xtr_log, y[tr], genes, recs)

        print(f"\n5-fold summary: acc={np.mean(accs):.2f} +- {np.std(accs, ddof=1):.2f}% | "
              f"AUC={np.mean(aucs):.4f} | dendrite_share={np.mean(shares):.3f}", flush=True)

        df = pd.DataFrame(fold_rows)
        agg = df.groupby("gene").agg(
            folds_present=("fold", "count"),
            folds_top20=("rank", lambda s: int((s <= 20).sum())),
            mean_abs_eff=("abs_eff", "mean"),
            sd_abs_eff=("abs_eff", "std"),
            dir_sum=("dir_cd8", "sum"),
            th_mean=("top_th_log", "mean"),
            th_sd=("top_th_log", "std"),
            cd4_mean=("cd4_mean", "mean"),
            cd8_mean=("cd8_mean", "mean"),
        ).reset_index()
        agg["direction"] = np.where(agg["dir_sum"] >= 0, "CD8 T", "CD4 T")
        agg = agg.sort_values("mean_abs_eff", ascending=False).reset_index(drop=True)
        agg.to_csv(OUT_CSV, index=False)
        print("\nTop 20 genes across 5 folds:")
        print(agg.head(20)[["gene", "folds_top20", "mean_abs_eff", "direction", "th_mean", "th_sd", "cd4_mean", "cd8_mean"]]
              .round(3).to_string(index=False), flush=True)

    # ---- Publication-grade Figure 4 ----
    plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavuserif"})
    fig = plt.figure(figsize=(13.6, 5.7), dpi=200)
    gs = fig.add_gridspec(2, 3, width_ratios=[1.35, 1.0, 1.0], wspace=0.38, hspace=0.46)

    # Panel (a): Top 11 CD8-enriched genes + top CD4-enriched marker (LTB)
    ax_bar = fig.add_subplot(gs[:, 0])
    top12 = agg.head(12).copy()
    cd4_best = agg[agg["direction"] == "CD4 T"].head(1)
    if len(cd4_best) and cd4_best.iloc[0]["gene"] not in set(top12["gene"]):
        plot_df = pd.concat([top12.iloc[:11], cd4_best], ignore_index=True)
    else:
        plot_df = top12
    plot_df = plot_df.iloc[::-1].reset_index(drop=True)

    colors = ["#2c6aad" if d == "CD8 T" else "#c97a1f" for d in plot_df["direction"]]
    y_pos = np.arange(len(plot_df))
    ax_bar.barh(y_pos, plot_df["mean_abs_eff"], xerr=plot_df["sd_abs_eff"].fillna(0),
                color=colors, alpha=0.88, capsize=2.5, error_kw={"lw": 0.9, "ecolor": "#444444"})
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(plot_df["gene"], fontsize=9.5)
    ax_bar.set_xlabel("Mean dendritic synaptic contribution (5 folds)", fontsize=9.2)
    ax_bar.set_title("(a) Top genes by learned synaptic contribution", fontsize=10.5, weight="bold", pad=8)
    ax_bar.legend(
        handles=[Patch(fc="#2c6aad", label="Higher in CD8 T"),
                 Patch(fc="#c97a1f", label="Higher in CD4 T")],
        frameon=False, loc="lower right", fontsize=8.5
    )
    ax_bar.spines["top"].set_visible(False)
    ax_bar.spines["right"].set_visible(False)

    # Panels (b)-(e): NKG7, CCL5, GZMA (CD8 T) + LTB (CD4 T)
    show_genes = ["NKG7", "CCL5", "GZMA", "LTB"]
    xtr_log1, ytr1, genes1, recs1 = fold1_cache
    gene_to_idx = {str(g): i for i, g in enumerate(genes1)}
    positions = [(0, 1), (0, 2), (1, 1), (1, 2)]

    for p_i, (g, (ri, ci)) in enumerate(zip(show_genes, positions)):
        ax = fig.add_subplot(gs[ri, ci])
        gi = gene_to_idx[g]
        x0 = xtr_log1[ytr1 == 0, gi]
        x1 = xtr_log1[ytr1 == 1, gi]
        xmax = max(float(np.percentile(np.r_[x0, x1], 99.5)), 1.5)
        bins = np.linspace(0, xmax, 22)
        ax.hist(x0, bins=bins, density=True, alpha=0.45, color="#c97a1f", label="CD4 T")
        ax.hist(x1, bins=bins, density=True, alpha=0.45, color="#2c6aad", label="CD8 T")

        _, th_f1, w_val, q_val, mu_val, sd_val = recs1[g]["best_syn"]
        row_agg = agg[agg["gene"] == g].iloc[0]
        th_5m = float(row_agg["th_mean"])
        th_5s = float(row_agg["th_sd"]) if pd.notna(row_agg["th_sd"]) else 0.0

        grid_log = np.linspace(0, xmax, 220)
        grid_std = (grid_log - mu_val) / sd_val
        sig = 1.0 / (1.0 + np.exp(-4.0 * (w_val * grid_std - q_val)))
        ax2 = ax.twinx()
        ax2.plot(grid_log, sig, color="#222222", lw=1.9, label="Synapse $s(x)$")
        # Show 5-fold mean +- SD threshold band and fold-1 threshold line
        ax2.axvspan(max(0.0, th_5m - th_5s), min(xmax, th_5m + th_5s), color="#b5432f", alpha=0.14)
        ax2.axvline(th_5m, color="#b5432f", ls="--", lw=1.4)
        tx = th_5m + 0.04 * xmax if th_5m < 0.56 * xmax else th_5m - 0.42 * xmax
        ty = 0.14 if sig[-1] > 0.5 else 0.78
        ax2.text(tx, ty, f"$x^*={th_5m:.2f}\\pm{th_5s:.2f}$",
                 color="#b5432f", fontsize=8.0, weight="bold")
        ax2.set_ylim(-0.05, 1.08)
        if ci == 2:
            ax2.set_ylabel("Synapse $s(x)$", fontsize=8.5)
        else:
            ax2.set_yticklabels([])
        if ci == 1:
            ax.set_ylabel("Density", fontsize=8.5)
        ax.set_xlabel("log1p-normalized expression", fontsize=8.3)
        syn_type = "excitatory" if w_val > 0 else "inhibitory"
        panel_lbl = chr(ord("b") + p_i)
        ax.set_title(f"({panel_lbl}) {g} ({syn_type})", fontsize=9.8, weight="bold")
        if p_i == 0:
            ax.legend(frameon=False, fontsize=7.8, loc="upper right")

    plt.savefig(OUT_FIG, bbox_inches="tight", dpi=300)
    print(f"Saved Figure 4: {OUT_FIG}", flush=True)


if __name__ == "__main__":
    main()
