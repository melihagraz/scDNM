from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, matthews_corrcoef

ROOT = Path(r"C:\research\Deniz Hoca-phd")
OUT_DIR = ROOT / "scdnm_v2_analiz" / "official_annotation_results_corrected"

FOLD_PREDS = OUT_DIR / "garnett_threshold_predictions.csv"
PRETRAINED_PREDS = OUT_DIR / "garnett_pretrained_predictions.csv"


def collapse_t(series: pd.Series) -> pd.Series:
    return series.replace({"CD4 T cells": "T cells", "CD8 T cells": "T cells"})


def compute_metrics(y_true: pd.Series, y_pred: pd.Series, labels_true: list[str]) -> dict:
    n_total = len(y_true)
    assigned_mask = y_pred != "Unknown"
    n_assigned = int(assigned_mask.sum())
    coverage = n_assigned / n_total

    overall_acc = accuracy_score(y_true, y_pred)
    assigned_acc = (
        accuracy_score(y_true[assigned_mask], y_pred[assigned_mask])
        if n_assigned > 0
        else 0.0
    )
    # Macro-F1 over the ground-truth classes (labels=labels_true, zero_division=0)
    macro_f1_all = f1_score(
        y_true, y_pred, labels=labels_true, average="macro", zero_division=0
    )
    macro_f1_assigned = (
        f1_score(
            y_true[assigned_mask],
            y_pred[assigned_mask],
            labels=labels_true,
            average="macro",
            zero_division=0,
        )
        if n_assigned > 0
        else 0.0
    )
    mcc_all = matthews_corrcoef(y_true, y_pred)
    mcc_assigned = (
        matthews_corrcoef(y_true[assigned_mask], y_pred[assigned_mask])
        if n_assigned > 0
        else 0.0
    )

    return {
        "n_total": n_total,
        "n_assigned": n_assigned,
        "n_unknown": n_total - n_assigned,
        "coverage": coverage,
        "accuracy_all": overall_acc,
        "accuracy_assigned": assigned_acc,
        "macro_f1_all": macro_f1_all,
        "macro_f1_assigned": macro_f1_assigned,
        "mcc_all": mcc_all,
        "mcc_assigned": mcc_assigned,
    }


def build_confusion_df(
    y_true: pd.Series, y_pred: pd.Series, model_name: str, eval_type: str
) -> pd.DataFrame:
    ct = pd.crosstab(y_true, y_pred, rownames=["truth"], colnames=["prediction"])
    ct.insert(0, "truth", ct.index)
    ct.insert(0, "eval_type", eval_type)
    ct.insert(0, "model", model_name)
    return ct.reset_index(drop=True)


def main() -> None:
    df_fold = pd.read_csv(FOLD_PREDS)
    df_pre = pd.read_csv(PRETRAINED_PREDS)
    df_all = pd.concat([df_fold, df_pre], ignore_index=True)

    fine_labels = sorted(df_all["truth"].unique().tolist())
    coarse_labels = sorted(collapse_t(df_all["truth"]).unique().tolist())

    summary_rows = []
    fold_rows = []
    fine_cms = []
    coarse_cms = []

    for model_name, sub in df_all.groupby("model", sort=False):
        # Fine-grained
        m_fine = compute_metrics(sub["truth"], sub["prediction"], fine_labels)
        summary_rows.append({"model": model_name, "eval_type": "fine", **m_fine})
        fine_cms.append(build_confusion_df(sub["truth"], sub["prediction"], model_name, "fine"))

        # Coarse (CD4/CD8 collapsed to T cells)
        t_coarse = collapse_t(sub["truth"])
        p_coarse = collapse_t(sub["prediction"])
        m_coarse = compute_metrics(t_coarse, p_coarse, coarse_labels)
        summary_rows.append({"model": model_name, "eval_type": "coarse", **m_coarse})
        coarse_cms.append(build_confusion_df(t_coarse, p_coarse, model_name, "coarse"))

        # Per-fold breakdown
        for fold_id, fsub in sub.groupby("fold"):
            mf = compute_metrics(fsub["truth"], fsub["prediction"], fine_labels)
            fold_rows.append({"model": model_name, "fold": int(fold_id), "eval_type": "fine", **mf})
            mc = compute_metrics(
                collapse_t(fsub["truth"]), collapse_t(fsub["prediction"]), coarse_labels
            )
            fold_rows.append({"model": model_name, "fold": int(fold_id), "eval_type": "coarse", **mc})

    summary_df = pd.DataFrame(summary_rows)
    fold_df = pd.DataFrame(fold_rows)
    fine_cm_df = pd.concat(fine_cms, ignore_index=True).fillna(0)
    coarse_cm_df = pd.concat(coarse_cms, ignore_index=True).fillna(0)

    # Convert count columns in confusion matrices to int
    for cm_df in (fine_cm_df, coarse_cm_df):
        for col in cm_df.columns:
            if col not in ("model", "eval_type", "truth"):
                cm_df[col] = cm_df[col].astype(int)

    summary_df.to_csv(OUT_DIR / "summary_metrics.csv", index=False)
    fold_df.to_csv(OUT_DIR / "fold_metrics.csv", index=False)
    fine_cm_df.to_csv(OUT_DIR / "confusion_matrices_fine.csv", index=False)
    coarse_cm_df.to_csv(OUT_DIR / "confusion_matrices_coarse.csv", index=False)

    pd.set_option("display.max_columns", 20)
    pd.set_option("display.width", 200)
    print("=== SUMMARY METRICS ===")
    print(summary_df.to_string(index=False))
    print("\n=== FINE CONFUSION MATRICES ===")
    print(fine_cm_df.to_string(index=False))
    print("\n=== COARSE CONFUSION MATRICES ===")
    print(coarse_cm_df.to_string(index=False))


if __name__ == "__main__":
    main()
