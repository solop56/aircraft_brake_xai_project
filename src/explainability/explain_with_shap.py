"""
explain_model.py

Explainability script for the Aircraft Wheel Brake XAI prototype.

Purpose:
- Load cleaned Abuja aircraft wheel-brake prototype data
- Load trained Random Forest model
- Load model feature list
- Generate SHAP explanations
- Save SHAP summary plot and feature importance table
- Save sample predictions with explanation features

Expected inputs:
    data/processed/abuja_brake_data_cleaned.csv
    outputs/models/brake_failure_model.pkl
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

PROCESSED_FILE = BASE_DIR / "data" / "processed" / "abuja_brake_data_cleaned.csv"
MODEL_FILE = BASE_DIR / "outputs" / "models" / "brake_failure_model.pkl"
FEATURES_FILE = BASE_DIR / "outputs" / "models" / "model_features.json"

SHAP_PLOT_FILE = BASE_DIR / "outputs" / "plots" / "shap_summary.png"
IMPORTANCE_FILE = BASE_DIR / "outputs" / "reports" / "shap_feature_importance.csv"
PREDICTIONS_FILE = BASE_DIR / "outputs" / "predictions" / "explained_predictions.csv"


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
    """Generate SHAP values for the trained tree-based model."""

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)

    # For binary classification, SHAP may return a list [class_0, class_1]
    if isinstance(shap_values, list):
        shap_positive = shap_values[1]
    else:
        # Newer SHAP versions may return 3D arrays for classifiers
        if len(np.array(shap_values).shape) == 3:
            shap_positive = shap_values[:, :, 1]
        else:
            shap_positive = shap_values

    return shap_positive


# ---------------------------------------------------------
# Save SHAP summary plot
# ---------------------------------------------------------
def save_shap_summary_plot(shap_values, X: pd.DataFrame):
    """Save SHAP summary plot as an image."""

    SHAP_PLOT_FILE.parent.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X, show=False)
    plt.title("SHAP Summary Plot - Brake Failure Prediction")
    plt.tight_layout()
    plt.savefig(SHAP_PLOT_FILE, dpi=200, bbox_inches="tight")
    plt.close()


# ---------------------------------------------------------
# Save feature importance from SHAP
# ---------------------------------------------------------
def save_feature_importance(shap_values, X: pd.DataFrame):
    """Save mean absolute SHAP values as feature importance."""

    IMPORTANCE_FILE.parent.mkdir(parents=True, exist_ok=True)

    importance = pd.DataFrame({
        "feature": X.columns,
        "mean_abs_shap_value": np.abs(shap_values).mean(axis=0),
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
def save_explained_predictions(model, X: pd.DataFrame, shap_values, df: pd.DataFrame):
    """Save predictions with top explanation features for each row."""

    PREDICTIONS_FILE.parent.mkdir(parents=True, exist_ok=True)

    predictions = model.predict(X)

    if hasattr(model, "predict_proba"):
        risk_scores = model.predict_proba(X)[:, 1]
    else:
        risk_scores = predictions

    result = pd.DataFrame()

    # Include identifier columns if available
    for col in ["aircraft_id", "flight_cycle"]:
        if col in df.columns:
            result[col] = df[col]

    result["predicted_label"] = predictions
    result["predicted_risk_score"] = risk_scores

    if "failure_label" in df.columns:
        result["actual_label"] = df["failure_label"].values

    feature_names = X.columns.tolist()
    abs_shap = np.abs(shap_values)

    def top_features(row_index, top_n=3):
        idx = np.argsort(abs_shap[row_index])[::-1][:top_n]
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

    shap_values = generate_shap_values(model, X)

    save_shap_summary_plot(shap_values, X)
    importance = save_feature_importance(shap_values, X)
    predictions = save_explained_predictions(model, X, shap_values, df)

    print("Explainability analysis completed successfully")
    print(f"Saved SHAP plot to: {SHAP_PLOT_FILE}")
    print(f"Saved SHAP feature importance to: {IMPORTANCE_FILE}")
    print(f"Saved explained predictions to: {PREDICTIONS_FILE}")

    print("\nTop 10 most important features:")
    print(importance.head(10))

    print("\nSample explained predictions:")
    print(predictions.head(10))