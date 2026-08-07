"""
compare.py — Model Comparison & Multi-Chart Visualisation

Trains all 5 models sequentially and produces:

  Per-model outputs (saved by each model module):
    • outputs/plots/confusion_matrix_<model>.png
    • outputs/plots/feature_importance_<model>.png
    • outputs/reports/metrics_<model>.txt

  Aggregated comparison outputs (produced here):
    • outputs/reports/model_comparison.csv
    • outputs/plots/model_comparison_bar.png          ← Grouped bar chart
    • outputs/plots/model_comparison_line.png         ← Line chart
    • outputs/plots/model_comparison_area.png         ← Area chart
    • outputs/plots/model_comparison_candlestick.png  ← Candlestick (CV F1 dist.)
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
            "Training_Time_s": round(r.training_time_s, 2),
        }
        if len(r.cv_scores) > 0:
            row["CV_F1_Mean"] = round(r.cv_scores.mean(), 4)
            row["CV_F1_Std"] = round(r.cv_scores.std(), 4)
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
# Chart 1 — Grouped Bar Chart
# ==================================================================
def plot_bar_chart(results: List[ModelResult]) -> None:
    """
    Grouped bar chart: one group per model, bars for
    Accuracy, Precision, Recall, F1-Score.
    MAE plotted separately on second subplot (different scale).
    """
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score"]
    values = {
        "Accuracy":  [r.accuracy  for r in results],
        "Precision": [r.precision for r in results],
        "Recall":    [r.recall    for r in results],
        "F1-Score":  [r.f1        for r in results],
    }
    mae_vals = [r.mae for r in results]
    time_vals = [r.training_time_s for r in results]
    names = [r.name for r in results]

    x = np.arange(len(names))
    n_metrics = len(metrics)
    width = 0.18
    m_colours = _metric_colours()[:n_metrics]

    with plt.rc_context(CHART_STYLE):
        fig, (ax1, ax2, ax3) = plt.subplots(
            3, 1, figsize=(14, 13),
            gridspec_kw={"height_ratios": [3, 1, 1]},
        )

        # --- top: Accuracy / Precision / Recall / F1 ---
        for i, (metric, colour) in enumerate(zip(metrics, m_colours)):
            offset = (i - n_metrics / 2 + 0.5) * width
            bars = ax1.bar(
                x + offset, values[metric], width,
                label=metric, color=colour, alpha=0.85,
                edgecolor="#1C1C2E", linewidth=0.5,
            )
            for bar in bars:
                h = bar.get_height()
                ax1.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 0.005, f"{h:.3f}",
                    ha="center", va="bottom", fontsize=6.5, color="#EAEAEA",
                )

        ax1.set_xticks(x)
        ax1.set_xticklabels(names, fontsize=10)
        ax1.set_ylabel("Score (0 - 1)", fontsize=11)
        ax1.set_ylim(0, 1.12)
        ax1.set_title(
            "Model Performance Comparison - Grouped Bar Chart",
            fontsize=14, pad=14, fontweight="bold",
        )
        ax1.legend(loc="upper right", fontsize=9, framealpha=0.3)
        ax1.grid(axis="y")

        # --- middle: MAE ---
        ax2.bar(names, mae_vals, color=_colours(results), alpha=0.85,
                edgecolor="#1C1C2E", linewidth=0.5)
        for i, v in enumerate(mae_vals):
            ax2.text(i, v + 0.002, f"{v:.3f}", ha="center", va="bottom",
                     fontsize=8, color="#EAEAEA")
        ax2.set_ylabel("MAE", fontsize=11)
        ax2.set_title("Mean Absolute Error per Model", fontsize=11)
        ax2.grid(axis="y")

        # --- bottom: Training Time ---
        ax3.bar(names, time_vals, color=_colours(results), alpha=0.75,
                edgecolor="#1C1C2E", linewidth=0.5)
        for i, v in enumerate(time_vals):
            ax3.text(i, v + max(time_vals) * 0.01, f"{v:.1f}s",
                     ha="center", va="bottom", fontsize=8, color="#EAEAEA")
        ax3.set_ylabel("Training Time (s)", fontsize=11)
        ax3.set_title("Training Time per Model", fontsize=11)
        ax3.grid(axis="y")

        fig.tight_layout(pad=2)
        out = PLOTS_DIR / "model_comparison_bar.png"
        fig.savefig(out, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
    print(f"  Saved -> {out.name}")


# ==================================================================
# Chart 2 — Line Chart
# ==================================================================
def plot_line_chart(results: List[ModelResult]) -> None:
    """
    Line chart: x-axis = model names, one line per metric.
    Shows how each metric trends across the five models.
    """
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    metric_data = {
        "Accuracy":  [r.accuracy  for r in results],
        "Precision": [r.precision for r in results],
        "Recall":    [r.recall    for r in results],
        "F1-Score":  [r.f1        for r in results],
        "MAE":       [r.mae       for r in results],
    }
    names = [r.name for r in results]
    x = np.arange(len(names))
    m_colours = _metric_colours()
    markers = ["o", "s", "D", "^", "v"]

    with plt.rc_context(CHART_STYLE):
        fig, ax = plt.subplots(figsize=(13, 7))

        for (metric, vals), colour, marker in zip(
            metric_data.items(), m_colours, markers
        ):
            ax.plot(
                x, vals, marker=marker, linewidth=2.2,
                markersize=8, label=metric, color=colour,
                markerfacecolor="white", markeredgewidth=2,
            )
            for xi, v in zip(x, vals):
                ax.annotate(
                    f"{v:.3f}",
                    xy=(xi, v),
                    xytext=(0, 10),
                    textcoords="offset points",
                    ha="center", fontsize=7.5, color=colour,
                )

        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=10)
        ax.set_ylabel("Score / Value", fontsize=11)
        ax.set_ylim(-0.05, 1.2)
        ax.set_title(
            "Model Performance Comparison — Line Chart",
            fontsize=14, pad=14, fontweight="bold",
        )
        ax.legend(loc="upper right", fontsize=9, framealpha=0.3)
        ax.grid(axis="both")

        fig.tight_layout()
        out = PLOTS_DIR / "model_comparison_line.png"
        fig.savefig(out, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
    print(f"  Saved -> {out.name}")


# ==================================================================
# Chart 3 — Area Chart
# ==================================================================
def plot_area_chart(results: List[ModelResult]) -> None:
    """
    Stacked / overlapping area chart: each metric is a filled area
    across the five models. Alpha blending shows overlapping regions.
    """
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    metric_data = {
        "Accuracy":  [r.accuracy  for r in results],
        "Precision": [r.precision for r in results],
        "Recall":    [r.recall    for r in results],
        "F1-Score":  [r.f1        for r in results],
    }
    names = [r.name for r in results]
    x = np.arange(len(names))
    m_colours = _metric_colours()

    with plt.rc_context(CHART_STYLE):
        fig, ax = plt.subplots(figsize=(13, 7))

        for (metric, vals), colour in zip(metric_data.items(), m_colours):
            ax.fill_between(x, vals, alpha=0.35, color=colour, label=metric)
            ax.plot(x, vals, linewidth=2, color=colour, marker="o",
                    markersize=6, markerfacecolor="white", markeredgewidth=1.8)

        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=10)
        ax.set_ylabel("Score (0 – 1)", fontsize=11)
        ax.set_ylim(0, 1.15)
        ax.set_title(
            "Model Performance Comparison — Area Chart",
            fontsize=14, pad=14, fontweight="bold",
        )
        ax.legend(loc="upper right", fontsize=9, framealpha=0.3)
        ax.grid(axis="y", alpha=0.4)

        fig.tight_layout()
        out = PLOTS_DIR / "model_comparison_area.png"
        fig.savefig(out, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
    print(f"  Saved -> {out.name}")


# ==================================================================
# Chart 4 — Candlestick Chart (CV F1 distribution)
# ==================================================================
def plot_candlestick_chart(results: List[ModelResult]) -> None:
    """
    Candlestick chart showing the cross-validation F1-score distribution
    for each model.

    Candlestick anatomy:
      Wick low  = minimum CV F1
      Body low  = Q1 (25th percentile)
      Body high = Q3 (75th percentile)
      Wick high = maximum CV F1
      Median line drawn across the body
    """
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    # Filter to models that have CV scores
    scored = [r for r in results if len(r.cv_scores) > 0]
    if not scored:
        print("  [Candlestick] No CV scores available — skipping.")
        return

    names = [r.name for r in scored]
    x = np.arange(len(scored))
    body_w = 0.35

    with plt.rc_context(CHART_STYLE):
        fig, ax = plt.subplots(figsize=(13, 7))

        for i, result in enumerate(scored):
            scores = result.cv_scores
            lo, q1, med, q3, hi = (
                scores.min(),
                np.percentile(scores, 25),
                np.median(scores),
                np.percentile(scores, 75),
                scores.max(),
            )
            colour = MODEL_COLOURS.get(result.name.split(" ")[0], "#76B7B2")
            dark_colour = "#EAEAEA"

            # Upper wick (Q3 -> max)
            ax.plot([i, i], [q3, hi], color=dark_colour, linewidth=2, zorder=2)
            # Lower wick (min -> Q1)
            ax.plot([i, i], [lo, q1], color=dark_colour, linewidth=2, zorder=2)

            # Body rectangle (Q1 -> Q3)
            body_height = q3 - q1
            rect = mpatches.FancyBboxPatch(
                (i - body_w / 2, q1),
                body_w, max(body_height, 0.001),
                boxstyle="round,pad=0.005",
                facecolor=colour, edgecolor=dark_colour,
                linewidth=1.5, alpha=0.9, zorder=3,
            )
            ax.add_patch(rect)

            # Median line
            ax.plot(
                [i - body_w / 2, i + body_w / 2],
                [med, med],
                color="white", linewidth=2.5, zorder=4,
            )

            # Annotate key values
            offset = 0.02
            ax.text(i + body_w / 2 + offset, hi,  f"Max:{hi:.3f}", va="center",
                    ha="left", fontsize=7.5, color="#BBBBBB")
            ax.text(i + body_w / 2 + offset, med, f"Med:{med:.3f}", va="center",
                    ha="left", fontsize=7.5, color="white")
            ax.text(i + body_w / 2 + offset, lo,  f"Min:{lo:.3f}", va="center",
                    ha="left", fontsize=7.5, color="#BBBBBB")

        ax.set_xticks(x)
        ax.set_xticklabels(names, fontsize=10)
        ax.set_ylabel("F1-Score (Cross-Validation)", fontsize=11)
        ax.set_ylim(
            max(0, min(r.cv_scores.min() for r in scored) - 0.05),
            min(1, max(r.cv_scores.max() for r in scored) + 0.12),
        )
        ax.set_title(
            "Model Reliability — Candlestick Chart\n"
            "(3-Fold Cross-Validation F1 Distribution: Q1–Q3 body, Min–Max wicks)",
            fontsize=13, pad=14, fontweight="bold",
        )
        ax.grid(axis="y", alpha=0.4)

        fig.tight_layout()
        out = PLOTS_DIR / "model_comparison_candlestick.png"
        fig.savefig(out, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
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
    plot_bar_chart(results)
    plot_line_chart(results)
    plot_area_chart(results)
    plot_candlestick_chart(results)

    return results
