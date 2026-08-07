"""
base.py — Shared model utilities

Provides:
  - ModelResult dataclass  : standard container for all model outputs
  - evaluate_classifier()  : computes Accuracy, Precision, Recall, F1, MAE
  - plot_confusion_matrix(): saves a styled confusion matrix PNG
  - plot_feature_importance(): saves a horizontal bar chart of feature weights
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    mean_absolute_error,
    confusion_matrix,
    classification_report,
)

BASE_DIR = Path(__file__).resolve().parents[2]
PLOTS_DIR = BASE_DIR / "outputs" / "plots"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"

TARGET_NAMES = ["Needs Improvement", "Moderate", "Effective"]

# Consistent colour palette for 5 models
MODEL_COLOURS = {
    "Random Forest": "#4E79A7",
    "XGBoost": "#F28E2B",
    "SVM": "#E15759",
    "Neural Network": "#76B7B2",
    "LSTM": "#59A14F",
}

CHART_STYLE = {
    "figure.facecolor": "#1C1C2E",
    "axes.facecolor": "#1C1C2E",
    "axes.edgecolor": "#444466",
    "axes.labelcolor": "#EAEAEA",
    "xtick.color": "#EAEAEA",
    "ytick.color": "#EAEAEA",
    "text.color": "#EAEAEA",
    "grid.color": "#2E2E4E",
    "grid.linestyle": "--",
    "grid.alpha": 0.5,
}


# ------------------------------------------------------------------
# Result container
# ------------------------------------------------------------------
@dataclass
class ModelResult:
    name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    mae: float
    training_time_s: float          # wall-clock training time in seconds
    confusion_mat: np.ndarray
    feature_names: list
    feature_importances: np.ndarray
    cv_scores: np.ndarray = field(default_factory=lambda: np.array([]))
    report_text: str = ""
    skipped: bool = False
    skip_reason: str = ""


# ------------------------------------------------------------------
# Evaluation helper
# ------------------------------------------------------------------
def evaluate_classifier(
    model_name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    feature_names: list,
    feature_importances: np.ndarray,
    training_time_s: float = 0.0,
    cv_scores: np.ndarray = None,
    report_text: str = "",
) -> ModelResult:
    """Compute all performance metrics and return a ModelResult."""
    acc = accuracy_score(y_true, y_pred)
    pre = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    mae = mean_absolute_error(y_true, y_pred)
    cm = confusion_matrix(y_true, y_pred)

    if not report_text:
        report_text = classification_report(
            y_true, y_pred, target_names=TARGET_NAMES, zero_division=0
        )

    return ModelResult(
        name=model_name,
        accuracy=acc,
        precision=pre,
        recall=rec,
        f1=f1,
        mae=mae,
        training_time_s=training_time_s,
        confusion_mat=cm,
        feature_names=list(feature_names),
        feature_importances=np.array(feature_importances),
        cv_scores=cv_scores if cv_scores is not None else np.array([]),
        report_text=report_text,
    )


# ------------------------------------------------------------------
# Confusion matrix plot
# ------------------------------------------------------------------
def plot_confusion_matrix(result: ModelResult) -> None:
    """Save a styled confusion matrix for a single model."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    with plt.rc_context(CHART_STYLE):
        fig, ax = plt.subplots(figsize=(7, 6))

        cm_norm = result.confusion_mat.astype(float)
        row_sums = cm_norm.sum(axis=1, keepdims=True)
        cm_pct = np.where(row_sums != 0, cm_norm / np.maximum(row_sums, 1e-9), 0.0) * 100

        im = ax.imshow(cm_pct, interpolation="nearest", cmap="Blues", vmin=0, vmax=100)
        cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        cbar.set_label("Row %", color="#EAEAEA")
        cbar.ax.yaxis.set_tick_params(color="#EAEAEA")
        plt.setp(cbar.ax.yaxis.get_ticklabels(), color="#EAEAEA")

        n = len(TARGET_NAMES)
        ax.set_xticks(range(n))
        ax.set_yticks(range(n))
        ax.set_xticklabels(TARGET_NAMES, rotation=30, ha="right", fontsize=9)
        ax.set_yticklabels(TARGET_NAMES, fontsize=9)

        thresh = 50
        for i in range(n):
            for j in range(n):
                count = result.confusion_mat[i, j]
                pct = cm_pct[i, j]
                color = "white" if pct < thresh else "#111122"
                ax.text(
                    j, i,
                    f"{count}\n({pct:.1f}%)",
                    ha="center", va="center",
                    fontsize=9, color=color,
                )

        ax.set_xlabel("Predicted Label", fontsize=11, labelpad=10)
        ax.set_ylabel("True Label", fontsize=11, labelpad=10)
        ax.set_title(
            f"Confusion Matrix — {result.name}\n"
            f"Accuracy: {result.accuracy:.3f}  |  F1: {result.f1:.3f}",
            fontsize=12, pad=14,
        )
        fig.tight_layout()

        safe_name = result.name.lower().replace(" ", "_")
        out = PLOTS_DIR / f"confusion_matrix_{safe_name}.png"
        fig.savefig(out, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
    print(f"    Saved -> {out.name}")


# ------------------------------------------------------------------
# Feature importance plot
# ------------------------------------------------------------------
def plot_feature_importance(result: ModelResult, top_n: int = 20) -> None:
    """Save a horizontal bar chart of feature importances for a single model."""
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)

    importances = result.feature_importances
    names = result.feature_names

    if len(importances) == 0:
        return

    # Sort descending, keep top_n
    idx = np.argsort(importances)[::-1][:top_n]
    top_imp = importances[idx]
    top_names = [names[i] for i in idx]

    # Reverse for horizontal bar (highest at top)
    top_imp = top_imp[::-1]
    top_names = top_names[::-1]

    colour = MODEL_COLOURS.get(result.name, "#4E79A7")

    with plt.rc_context(CHART_STYLE):
        fig, ax = plt.subplots(figsize=(10, max(5, len(top_imp) * 0.4 + 1)))

        bars = ax.barh(top_names, top_imp, color=colour, alpha=0.85, edgecolor="none")

        # Value labels
        for bar, val in zip(bars, top_imp):
            ax.text(
                bar.get_width() + max(top_imp) * 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}",
                va="center", ha="left", fontsize=8, color="#EAEAEA",
            )

        ax.set_xlabel("Importance Score", fontsize=11)
        ax.set_title(
            f"Feature Importance — {result.name}",
            fontsize=13, pad=12,
        )
        ax.grid(axis="x")
        ax.set_xlim(0, max(top_imp) * 1.18)
        fig.tight_layout()

        safe_name = result.name.lower().replace(" ", "_")
        out = PLOTS_DIR / f"feature_importance_{safe_name}.png"
        fig.savefig(out, dpi=180, bbox_inches="tight", facecolor=fig.get_facecolor())
        plt.close(fig)
    print(f"    Saved -> {out.name}")


# ------------------------------------------------------------------
# Metrics text report
# ------------------------------------------------------------------
def save_metrics_report(result: ModelResult) -> None:
    """Save per-model metrics as a formatted text file."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = result.name.lower().replace(" ", "_")
    out = REPORTS_DIR / f"metrics_{safe_name}.txt"

    cv_line = ""
    if len(result.cv_scores) > 0:
        cv_line = (
            f"\nCross-Validation F1 (3-fold)\n"
            f"  Scores : {', '.join(f'{s:.4f}' for s in result.cv_scores)}\n"
            f"  Mean   : {result.cv_scores.mean():.4f}\n"
            f"  Std    : {result.cv_scores.std():.4f}\n"
        )

    content = (
        f"{'=' * 60}\n"
        f"Model : {result.name}\n"
        f"{'=' * 60}\n\n"
        f"Performance Metrics\n"
        f"{'-' * 40}\n"
        f"  Accuracy      : {result.accuracy:.4f}\n"
        f"  Precision     : {result.precision:.4f}\n"
        f"  Recall        : {result.recall:.4f}\n"
        f"  F1-Score      : {result.f1:.4f}\n"
        f"  MAE           : {result.mae:.4f}\n"
        f"  Training Time : {result.training_time_s:.2f}s\n"
        f"{cv_line}\n"
        f"Classification Report\n"
        f"{'-' * 40}\n"
        f"{result.report_text}\n"
    )

    out.write_text(content, encoding="utf-8")
    print(f"    Saved -> {out.name}")
