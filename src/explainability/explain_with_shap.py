"""
explain_model.py

Explainability script for the Aircraft Wheel Brake XAI prototype.

Purpose:
- Load cleaned aviation fault maintenance data
- Load trained Random Forest model
- Load model feature list
- Generate SHAP explanations (multi-class)
- Save SHAP summary plot and feature importance table
- Save sample predictions with explanation features

Expected inputs:
    data/processed/aviation_fault_cleaned.csv
    outputs/models/maintenance_effectiveness_model.pkl
    outputs/models/model_features.json

Outputs:
    outputs/plots/shap_summary.png
    outputs/reports/shap_feature_importance.csv
    outputs/predictions/explained_predictions.csv
"""

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[2]

PROCESSED_FILE = BASE_DIR / "data" / "processed" / "aviation_fault_cleaned.csv"
MODEL_FILE = BASE_DIR / "outputs" / "models" / "maintenance_effectiveness_model.pkl"
FEATURES_FILE = BASE_DIR / "outputs" / "models" / "model_features.json"

SHAP_PLOT_FILE = BASE_DIR / "outputs" / "plots" / "shap_summary.png"
IMPORTANCE_FILE = BASE_DIR / "outputs" / "reports" / "shap_feature_importance.csv"
PREDICTIONS_FILE = BASE_DIR / "outputs" / "predictions" / "explained_predictions.csv"

TARGET_NAMES = {0: "Needs Improvement", 1: "Moderate", 2: "Effective"}


# ---------------------------------------------------------
# Load resources
# ---------------------------------------------------------
def load_resources():
    """Load cleaned data, trained model, and feature list."""

    if not PROCESSED_FILE.exists():
        raise FileNotFoundError(
            f"Cleaned data not found: {PROCESSED_FILE}\n"
            "Run src/preprocessing/clean_data.py first."
        )

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_FILE}\n"
            "Run src/modeling/train_model.py first."
        )

    if not FEATURES_FILE.exists():
        raise FileNotFoundError(
            f"Model feature list not found: {FEATURES_FILE}\n"
            "Run src/modeling/train_model.py first."
        )

    df = pd.read_csv(PROCESSED_FILE)
    model = joblib.load(MODEL_FILE)

    with open(FEATURES_FILE, "r", encoding="utf-8") as f:
        features = json.load(f)

    return df, model, features


# ---------------------------------------------------------
# Prepare model input
# ---------------------------------------------------------
def prepare_features(df: pd.DataFrame, features: list) -> pd.DataFrame:
    """Select and clean feature columns for explanation."""

    missing = [col for col in features if col not in df.columns]

    if missing:
        raise ValueError(f"These model features are missing from the dataset: {missing}")

    X = df[features].copy()
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median(numeric_only=True))

    return X


# ---------------------------------------------------------
# Generate SHAP values
# ---------------------------------------------------------
def generate_shap_values(model, X: pd.DataFrame):
    """
    Generate SHAP values for the trained tree-based model.

    For multi-class classification, returns the mean absolute SHAP
    values across all classes to provide a unified importance view.
    """

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    # For multi-class, shap_values is a list of arrays [class_0, class_1, class_2]
    # or a 3D array of shape (n_samples, n_features, n_classes)
    if isinstance(shap_values, list):
        # Average absolute SHAP across all classes for global importance
        shap_combined = np.mean(
            [np.abs(sv) for sv in shap_values], axis=0
        )
        # Use the full list for the summary plot
        shap_for_plot = shap_values
    else:
        shap_arr = np.array(shap_values)
        if len(shap_arr.shape) == 3:
            shap_combined = np.mean(np.abs(shap_arr), axis=2)
            shap_for_plot = [shap_arr[:, :, i] for i in range(shap_arr.shape[2])]
        else:
            shap_combined = np.abs(shap_arr)
            shap_for_plot = shap_arr

    return shap_combined, shap_for_plot


# ---------------------------------------------------------
# Save SHAP summary plot
# ---------------------------------------------------------
def save_shap_summary_plot(shap_for_plot, X: pd.DataFrame):
    """Save SHAP summary plot as an image."""

    SHAP_PLOT_FILE.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(12, 8))

    # For multi-class, create a bar-style summary plot
    if isinstance(shap_for_plot, list):
        shap.summary_plot(
            shap_for_plot, X,
            plot_type="bar",
            class_names=list(TARGET_NAMES.values()),
            show=False,
        )
    else:
        shap.summary_plot(shap_for_plot, X, show=False)

    plt.title("SHAP Feature Importance - Maintenance Effectiveness Prediction")
    plt.tight_layout()
    plt.savefig(SHAP_PLOT_FILE, dpi=200, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------
# Save feature importance from SHAP
# ---------------------------------------------------------
def save_feature_importance(shap_combined, X: pd.DataFrame):
    """Save mean absolute SHAP values as feature importance."""

    IMPORTANCE_FILE.parent.mkdir(parents=True, exist_ok=True)

    importance = pd.DataFrame({
        "feature": X.columns,
        "mean_abs_shap_value": shap_combined.mean(axis=0),
    })

    importance = importance.sort_values(
        "mean_abs_shap_value",
        ascending=False
    )

    importance.to_csv(IMPORTANCE_FILE, index=False)

    return importance


# ---------------------------------------------------------
# Save explained predictions
# ---------------------------------------------------------
def save_explained_predictions(model, X: pd.DataFrame, shap_combined, df: pd.DataFrame):
    """Save predictions with top explanation features for each row."""

    PREDICTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)

    predictions = model.predict(X)

    result = pd.DataFrame()

    # Include identifier column if available
    if "aircraft_id" in df.columns:
        result["aircraft_id"] = df["aircraft_id"].values

    result["predicted_label"] = predictions
    result["predicted_class"] = [TARGET_NAMES.get(p, str(p)) for p in predictions]

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X)
        for i, name in TARGET_NAMES.items():
            if i < proba.shape[1]:
                result[f"prob_{name}"] = proba[:, i]

    if "maintenance_effectiveness" in df.columns:
        actual = df["maintenance_effectiveness"].values
        result["actual_label"] = actual
        result["actual_class"] = [TARGET_NAMES.get(int(a), str(a)) for a in actual]

    feature_names = X.columns.tolist()

    def top_features(row_index, top_n=3):
        idx = np.argsort(shap_combined[row_index])[::-1][:top_n]
        return ", ".join([feature_names[i] for i in idx])

    result["top_explanation_features"] = [
        top_features(i) for i in range(len(result))
    ]

    result.to_csv(PREDICTIONS_FILE, index=False)

    return result


# ---------------------------------------------------------
# Script entry point
# ---------------------------------------------------------
if __name__ == "__main__":
    df, model, features = load_resources()
    X = prepare_features(df, features)

    shap_combined, shap_for_plot = generate_shap_values(model, X)

    save_shap_summary_plot(shap_for_plot, X)
    importance = save_feature_importance(shap_combined, X)
    predictions = save_explained_predictions(model, X, shap_combined, df)

    print("Explainability analysis completed successfully")
    print(f"Saved SHAP plot to: {SHAP_PLOT_FILE}")
    print(f"Saved SHAP feature importance to: {IMPORTANCE_FILE}")
    print(f"Saved explained predictions to: {PREDICTIONS_FILE}")

    print("\nTop 10 most important features:")
    print(importance.head(10))

    print("\nSample explained predictions:")
    print(predictions.head(10))