"""Combine official-package predictions with the completed scDNM run."""
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


HERE = Path(__file__).resolve().parent
OFFICIAL = HERE / "official_annotation_results"
LEGACY = HERE / "multiclass_pbmc"


def metrics(group):
    known = ~group["prediction"].isin(["Unknown", "T cells", "CD34+"])
    return pd.Series(
        {
            "accuracy": accuracy_score(group["truth"], group["prediction"]),
            "balanced_accuracy": balanced_accuracy_score(group["truth"], group["prediction"]),
            "macro_f1": f1_score(
                group["truth"], group["prediction"], average="macro", zero_division=0
            ),
            "weighted_f1": f1_score(
                group["truth"], group["prediction"], average="weighted", zero_division=0
            ),
            "specific_label_coverage": known.mean(),
        }
    )


def main():
    singler = pd.read_csv(OFFICIAL / "singler_predictions.csv")
    old = pd.read_csv(LEGACY / "predictions.csv")
    scdnm = old.loc[old["model"] == "scDNM-v4 OvR"].copy()
    if len(scdnm) != len(singler):
        raise RuntimeError("SingleR and scDNM prediction counts differ")
    scdnm_keys = set(zip(scdnm["fold"], scdnm["cell"], scdnm["truth"]))
    singler_keys = set(zip(singler["fold"], singler["cell"], singler["truth"]))
    if scdnm_keys != singler_keys:
        raise RuntimeError("SingleR and scDNM folds/cells do not match")

    frames = [
        scdnm[["fold", "cell", "model", "truth", "prediction"]],
        singler[["fold", "cell", "model", "truth", "prediction"]],
    ]
    garnett_pretrained_path = OFFICIAL / "garnett_pretrained_predictions.csv"
    garnett_sensitivity_path = OFFICIAL / "garnett_threshold_predictions.csv"
    garnett_path = (
        garnett_pretrained_path
        if garnett_pretrained_path.exists()
        else garnett_sensitivity_path
        if garnett_sensitivity_path.exists()
        else OFFICIAL / "garnett_predictions.csv"
    )
    if garnett_path.exists():
        garnett = pd.read_csv(garnett_path)
        garnett_keys = set(zip(garnett["fold"], garnett["cell"], garnett["truth"]))
        if garnett_keys != singler_keys:
            raise RuntimeError("Garnett and SingleR folds/cells do not match")
        frames.append(garnett[["fold", "cell", "model", "truth", "prediction"]])
    predictions = pd.concat(frames, ignore_index=True)
    fold_metrics = (
        predictions.groupby(["model", "fold"], sort=False)
        .apply(metrics, include_groups=False)
        .reset_index()
    )
    summary = (
        fold_metrics.groupby("model", sort=False)
        .agg(
            folds=("fold", "count"),
            accuracy_mean=("accuracy", "mean"),
            accuracy_sd=("accuracy", "std"),
            balanced_accuracy_mean=("balanced_accuracy", "mean"),
            balanced_accuracy_sd=("balanced_accuracy", "std"),
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_sd=("macro_f1", "std"),
            weighted_f1_mean=("weighted_f1", "mean"),
            weighted_f1_sd=("weighted_f1", "std"),
            specific_label_coverage_mean=("specific_label_coverage", "mean"),
            specific_label_coverage_sd=("specific_label_coverage", "std"),
        )
        .reset_index()
    )
    OFFICIAL.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(OFFICIAL / "predictions_combined.csv", index=False)
    fold_metrics.to_csv(OFFICIAL / "fold_metrics.csv", index=False)
    summary.to_csv(OFFICIAL / "summary.csv", index=False)
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
