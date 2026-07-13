"""
train_model.py

Model training script for the Aircraft Wheel Brake XAI prototype.

Purpose:
- Load cleaned aviation fault maintenance data
- Select model features and target label
- Train a Random Forest classification model (multi-class)
- Evaluate model performance
- Save trained model and useful outputs

Expected input:
    data/processed/aviation_fault_cleaned.csv

Outputs:
    outputs/models/maintenance_effectiveness_model.pkl
    outputs/models/model_features.json
    outputs/reports/model_report.txt
    outputs/plots/confusion_matrix.png
"""

from pathlib import Path
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[2]

PROCESSED_FILE = BASE_DIR / "data" / "processed" / "aviation_fault_cleaned.csv"

MODEL_FILE = BASE_DIR / "outputs" / "models" / "maintenance_effectiveness_model.pkl"
FEATURES_FILE = BASE_DIR / "outputs" / "models" / "model_features.json"
REPORT_FILE = BASE_DIR / "outputs" / "reports" / "model_report.txt"
CONFUSION_MATRIX_FILE = BASE_DIR / "outputs" / "plots" / "confusion_matrix.png"


# ---------------------------------------------------------
# Candidate model features
# ---------------------------------------------------------
CANDIDATE_FEATURES = [
    "aircraft_age",
    "flight_hours",
    "maintenance_frequency",
    "repair_time_hours",
    "inspection_score",
    "fault_severity",
    "fault_occurrence_rate",
    "subsystem",
    "fuel_efficiency",
    "delay_minutes",
    "safety_score",
    "cnn_feature_1",
    "cnn_feature_2",
    "cnn_feature_3",
    "cnn_feature_4",
    "cnn_feature_5",
    # Engineered features
    "hours_per_age",
    "fault_stress_index",
    "maintenance_ratio",
    "efficiency_safety_ratio",
]

TARGET_COLUMN = "maintenance_effectiveness"

TARGET_NAMES = ["Needs Improvement", "Moderate", "Effective"]


# ---------------------------------------------------------
# Load cleaned data
# ---------------------------------------------------------
def load_cleaned_data(file_path: Path) -> pd.DataFrame:
    """Load cleaned dataset from data/processed folder."""

    if not file_path.exists():
        raise FileNotFoundError(
            f"Cleaned data file not found: {file_path}\n"
            "Run src/preprocessing/clean_data.py first."
        )

    return pd.read_csv(file_path)


# ---------------------------------------------------------
# Prepare features and target
# ---------------------------------------------------------
def prepare_training_data(df: pd.DataFrame):
    """Select available features and target for training."""

    df = df.copy()

    if TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' not found in dataset.\n"
            "Please ensure your data contains maintenance_effectiveness."
        )

    available_features = [
        col for col in CANDIDATE_FEATURES
        if col in df.columns
    ]

    if not available_features:
        raise ValueError("No valid model features found in the cleaned dataset.")

    # Ensure target is integer (0, 1, 2)
    df[TARGET_COLUMN] = (
        pd.to_numeric(df[TARGET_COLUMN], errors="coerce")
        .fillna(0)
        .astype(int)
    )

    X = df[available_features]
    y = df[TARGET_COLUMN]

    # Convert feature columns to numeric and fill remaining missing values
    X = X.apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median(numeric_only=True))

    return X, y, available_features


# ---------------------------------------------------------
# Train-test split
# ---------------------------------------------------------
def split_data(X, y):
    """
    Split data into training and testing sets.

    Stratification is used when each class has enough samples.
    """

    class_counts = y.value_counts()

    can_stratify = class_counts.min() >= 2

    if can_stratify:
        return train_test_split(
            X,
            y,
            test_size=0.25,
            random_state=42,
            stratify=y,
        )

    print("Warning: Stratified split not possible. Using normal train-test split.")

    return train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
    )


# ---------------------------------------------------------
# Train model
# ---------------------------------------------------------
def train_random_forest(X_train, y_train) -> RandomForestClassifier:
    """Train Random Forest classifier."""

    model = RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        class_weight="balanced",
        max_depth=None,
    )

    model.fit(X_train, y_train)

    return model


# ---------------------------------------------------------
# Evaluate model
# ---------------------------------------------------------
def evaluate_model(model, X_test, y_test) -> str:
    """Evaluate the trained model and return a text report."""

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    report = classification_report(
        y_test, y_pred,
        target_names=TARGET_NAMES,
        zero_division=0,
    )

    full_report = f"""
Aviation Maintenance Effectiveness Prediction - Model Report
=============================================================

Model: RandomForestClassifier
Target: maintenance_effectiveness
Classes: {', '.join(TARGET_NAMES)}

Summary Metrics (weighted average)
-----------------------------------
Accuracy : {accuracy:.4f}
Precision: {precision:.4f}
Recall   : {recall:.4f}
F1-score : {f1:.4f}

Classification Report
---------------------
{report}
"""

    return full_report


# ---------------------------------------------------------
# Save outputs
# ---------------------------------------------------------
def save_outputs(model, features, report, X_test, y_test):
    """Save trained model, feature list, report, and confusion matrix."""

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    FEATURES_FILE.parent.mkdir(parents=True, exist_ok=True)
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)
    CONFUSION_MATRIX_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Save trained model
    joblib.dump(model, MODEL_FILE)

    # Save feature list
    with open(FEATURES_FILE, "w", encoding="utf-8") as f:
        json.dump(features, f, indent=4)

    # Save model report
    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write(report)

    # Save confusion matrix
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=TARGET_NAMES,
    )
    disp.plot(cmap="Blues")

    plt.title("Confusion Matrix - Maintenance Effectiveness Prediction")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_FILE, dpi=200)
    plt.close()


# ---------------------------------------------------------
# Script entry point
# ---------------------------------------------------------
if __name__ == "__main__":
    df = load_cleaned_data(PROCESSED_FILE)

    X, y, features = prepare_training_data(df)

    print("Training data loaded successfully")
    print(f"Rows: {X.shape[0]}")
    print(f"Features used: {len(features)}")
    print(features)

    print("\nTarget distribution:")
    print(y.value_counts())

    X_train, X_test, y_train, y_test = split_data(X, y)

    model = train_random_forest(X_train, y_train)

    report = evaluate_model(model, X_test, y_test)

    save_outputs(model, features, report, X_test, y_test)

    print("\nModel training completed successfully")
    print(report)

    print(f"Saved model to: {MODEL_FILE}")
    print(f"Saved features to: {FEATURES_FILE}")
    print(f"Saved report to: {REPORT_FILE}")
    print(f"Saved confusion matrix to: {CONFUSION_MATRIX_FILE}")