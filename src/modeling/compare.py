"""
compare.py — Model Comparison & Multi-Chart Visualisation

Trains all 5 models sequentially and produces:

  Per-model outputs (saved by each model module):
    • outputs/plots/confusion_matrix_<model>.png
    • outputs/plots/feature_importance_<model>.png
    • outputs/reports/metrics_<model>.txt

  Aggregated comparison outputs (produced here):
    • outputs/reports/model_comparison.csv
    • outputs/plots/model_comparison_line.png         ← Line chart (Acc/Prec/Rec/F1/MAE)
    • outputs/plots/model_comparison_area.png         ← Area chart (Acc/Prec/Rec/F1/MAE)
"""

from __future__ import annotations
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker

from sklearn.model_selection import train_test_split

from src.modeling import random_forest, xgboost_model, svm_model, nn_model, lstm_model
from src.modeling.base import ModelResult, TARGET_NAMES, MODEL_COLOURS, CHART_STYLE

BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_FILE = BASE_DIR / "data" / "processed" / "operational_data_clean.csv"
PLOTS_DIR = BASE_DIR / "outputs" / "plots"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"

TARGET_COLUMN = "maintenance_effectiveness"

# Features: all numeric columns except the target and ID
EXCLUDE_COLS = {TARGET_COLUMN, "aircraft_id"}


# ------------------------------------------------------------------
# Data loading & split
# ------------------------------------------------------------------
def load_and_split(processed_file: Path = PROCESSED_FILE):
    """Load cleaned data and return train/test splits + feature names."""
    df = pd.read_csv(processed_file)

    feature_cols = [
        c for c in df.columns
        if c not in EXCLUDE_COLS
        and df[c].dtype in [np.float64, np.int64, np.float32, np.int32]
    ]

    X = df[feature_cols].apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median(numeric_only=True)).values
    y = df[TARGET_COLUMN].astype(int).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=42
    )
    return X_train, X_test, y_train, y_test, feature_cols


# ------------------------------------------------------------------
# Comparison CSV
# ------------------------------------------------------------------
def save_comparison_csv(results: List[ModelResult]) -> pd.DataFrame:
    """Save all model metrics to a single comparison CSV."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for r in results:
        row = {
            "Model": r.name,
            "Accuracy": round(r.accuracy, 4),
            "Precision": round(r.precision, 4),
            "Recall": round(r.recall, 4),
            "F1-Score": round(r.f1, 4),
            "MAE": round(r.mae, 4),
        }
        rows.append(row)

    df = pd.DataFrame(rows)
    out = REPORTS_DIR / "model_comparison.csv"
    df.to_csv(out, index=False)
    print(f"  Saved -> {out.name}")
    return df


# ------------------------------------------------------------------
# Colour helpers
# ------------------------------------------------------------------
def _colours(results):
    return [MODEL_COLOURS.get(r.name.split(" ")[0], "#888888") for r in results]


def _metric_colours():
    return ["#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F"]


# ==================================================================
# Chart 1 — Line Chart
# ==================================================================
def plot_line_chart(results: List[ModelResult]) -> None:
    """
    Line chart: x-axis = model names, one line per metric.
    Metrics shown: Accuracy, Precision, Recall, F1-Score, MAE.
    """
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    metrics = {
        "Accuracy":  [r.accuracy  for r in results],
        "Precision": [r.precision for r in results],
        "Recall":    [r.recall    for r in results],
        "F1-Score":  [r.f1        for r in results],
        "MAE":       [r.mae       for r in results],
    }
    names = [r.name for r in results]
    x = np.arange(len(names))

    colours = ["#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F"]
    markers = ["o", "s", "D", "^", "v"]

    with plt.rc_context(CHART_STYLE):
        fig, ax = plt.subplots(figsize=(14, 7))

        for (metric, vals), colour, marker in zip(metrics.items(), colours, markers):
            ax.plot(
                x, vals,
                marker=marker, linewidth=3.5, markersize=13,
                label=metric, color=colour,
                markerfacecolor="white", markeredgewidth=2.5, zorder=3,
            )
            for xi, v in zip(x, vals):
                ax.annotate(
                    f"{v:.4f}", xy=(xi, v), xytext=(0, 13),
                    textcoords="offset points",
                    ha="center", fontsize=9, color=colour, fontweight="bold",
                )

        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=12, fontweight="bold")
        ax.set_ylabel("Score / Error Value", fontsize=13)
        ax.set_ylim(-0.05, 1.35)
        ax.set_title(
            "Model Performance Comparison — Line Chart\n"
            "(Accuracy · Precision · Recall · F1-Score · MAE)",
            fontsize=14, pad=14, fontweight="bold",
        )
        ax.legend(loc="upper right", fontsize=10, framealpha=0.4)
        ax.grid(axis="both", linewidth=0.7)

        fig.tight_layout(pad=2.5)
        out = PLOTS_DIR / "model_comparison_line.png"
        fig.savefig(out, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
    print(f"  Saved -> {out.name}")


# ==================================================================
# Chart 2 — Area Chart
# ==================================================================
def plot_area_chart(results: List[ModelResult]) -> None:
    """
    Area chart with clearly visible metric lines and light fills.
    Metrics shown: Accuracy, Precision, Recall, F1-Score, MAE.
    """
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    metrics = {
        "Accuracy":  [r.accuracy  for r in results],
        "Precision": [r.precision for r in results],
        "Recall":    [r.recall    for r in results],
        "F1-Score":  [r.f1        for r in results],
        "MAE":       [r.mae       for r in results],
    }
    names = [r.name for r in results]
    x = np.arange(len(names))

    colours = ["#4E79A7", "#F28E2B", "#E15759", "#76B7B2", "#59A14F"]
    markers = ["o", "s", "D", "^", "v"]

    with plt.rc_context(CHART_STYLE):
        fig, ax = plt.subplots(figsize=(14, 7))

        for (metric, vals), colour, marker in zip(metrics.items(), colours, markers):
            ax.fill_between(x, vals, alpha=0.15, color=colour)
            ax.plot(
                x, vals,
                linewidth=3.5, color=colour,
                marker=marker, markersize=13,
                markerfacecolor="white", markeredgewidth=2.5,
                label=metric, zorder=4,
            )
            for xi, v in zip(x, vals):
                ax.annotate(
                    f"{v:.4f}", xy=(xi, v), xytext=(0, 14),
                    textcoords="offset points",
                    ha="center", fontsize=9, color=colour, fontweight="bold",
                )

        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=12, fontweight="bold")
        ax.set_ylabel("Score / Error Value", fontsize=13)
        ax.set_ylim(0, 1.35)
        ax.set_title(
            "Model Performance Comparison — Area Chart\n"
            "(Accuracy · Precision · Recall · F1-Score · MAE)",
            fontsize=14, pad=16, fontweight="bold",
        )
        ax.legend(loc="upper right", fontsize=10, framealpha=0.4)
        ax.grid(axis="y", linewidth=0.7)

        fig.tight_layout(pad=2.5)
        out = PLOTS_DIR / "model_comparison_area.png"
        fig.savefig(out, dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
    print(f"  Saved -> {out.name}")


# ==================================================================
# Master runner
# ==================================================================
def run_all_models(processed_file: Path = PROCESSED_FILE) -> List[ModelResult]:
    """
    Load data, train all 5 models, produce all per-model artefacts
    and all comparison charts.

    Returns
    -------
    List[ModelResult]  Results for every model trained.
    """
    print("\n  Loading and splitting data...")
    X_train, X_test, y_train, y_test, feature_names = load_and_split(processed_file)
    print(f"  Train: {X_train.shape[0]:,}  Test: {X_test.shape[0]:,}  Features: {len(feature_names)}")

    results: List[ModelResult] = []

    models_to_run = [
        ("Random Forest",   random_forest.run),
        ("XGBoost",         xgboost_model.run),
        ("SVM",             svm_model.run),
        ("Neural Network",  nn_model.run),
        ("LSTM",            lstm_model.run),
    ]

    for label, fn in models_to_run:
        print(f"\n  {'-' * 50}")
        print(f"  [{label}]")
        try:
            result = fn(X_train, X_test, y_train, y_test, feature_names)
            results.append(result)
            print(f"  Acc={result.accuracy:.4f}  P={result.precision:.4f}  "
                  f"R={result.recall:.4f}  F1={result.f1:.4f}  MAE={result.mae:.4f}")
        except Exception as exc:
            print(f"  ERROR training {label}: {exc}")

    if not results:
        raise RuntimeError("No models completed successfully.")

    # Aggregate comparison outputs
    print(f"\n  {'-' * 50}")
    print("  Generating comparison outputs...")
    save_comparison_csv(results)
    plot_line_chart(results)
    plot_area_chart(results)

    return results
