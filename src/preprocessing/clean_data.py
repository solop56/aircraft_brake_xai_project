"""
clean_data.py

Preprocessing script for the Aircraft Wheel Brake XAI prototype.

Purpose:
- Load aviation fault maintenance dataset
- Clean noisy operational records
- Handle missing values
- Encode categorical features
- Engineer simple model-ready features
- Save cleaned dataset for model training

Expected input:
    data/aviation_fault_maintenance_dataset.csv

Output:
    data/processed/aviation_fault_cleaned.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[2]
RAW_FILE = BASE_DIR / "data" / "aviation_fault_maintenance_dataset.csv"
PROCESSED_FILE = BASE_DIR / "data" / "processed" / "aviation_fault_cleaned.csv"


# ---------------------------------------------------------
# Required / expected columns for the prototype
# ---------------------------------------------------------
NUMERIC_COLUMNS = [
    "aircraft_age",
    "flight_hours",
    "maintenance_frequency",
    "repair_time_hours",
    "inspection_score",
    "fault_occurrence_rate",
    "fuel_efficiency",
    "delay_minutes",
    "safety_score",
    "cnn_feature_1",
    "cnn_feature_2",
    "cnn_feature_3",
    "cnn_feature_4",
    "cnn_feature_5",
]

CATEGORICAL_COLUMNS = [
    "fault_severity",
    "subsystem",
]

TARGET_COLUMN = "maintenance_effectiveness"

ID_COLUMN = "aircraft_id"


# ---------------------------------------------------------
# Encoding maps
# ---------------------------------------------------------
SEVERITY_MAP = {"low": 0, "medium": 1, "high": 2}

SUBSYSTEM_MAP = {
    "avionics": 0,
    "electrical": 1,
    "engine": 2,
    "hydraulics": 3,
    "landing gear": 4,
}

TARGET_MAP = {
    "needs improvement": 0,
    "moderate": 1,
    "effective": 2,
}


# ---------------------------------------------------------
# Load data
# ---------------------------------------------------------
def load_data(file_path: Path) -> pd.DataFrame:
    """Load raw CSV data."""
    if not file_path.exists():
        raise FileNotFoundError(
            f"Raw data file not found: {file_path}\n"
            "Please place your dataset at: data/aviation_fault_maintenance_dataset.csv"
        )

    df = pd.read_csv(file_path)
    return df


# ---------------------------------------------------------
# Basic schema standardization
# ---------------------------------------------------------
def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize column names to lowercase snake_case style."""
    df = df.copy()
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(" ", "_", regex=False)
        .str.replace("-", "_", regex=False)
    )
    return df


# ---------------------------------------------------------
# Clean noisy and invalid values
# ---------------------------------------------------------
def clean_invalid_values(df: pd.DataFrame) -> pd.DataFrame:
    """Replace impossible or noisy values with NaN for later imputation."""
    df = df.copy()

    # Convert expected numeric columns safely
    for col in NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove impossible value ranges
    if "aircraft_age" in df.columns:
        df.loc[df["aircraft_age"] < 0, "aircraft_age"] = np.nan

    if "flight_hours" in df.columns:
        df.loc[df["flight_hours"] < 0, "flight_hours"] = np.nan

    if "maintenance_frequency" in df.columns:
        df.loc[df["maintenance_frequency"] < 0, "maintenance_frequency"] = np.nan

    if "repair_time_hours" in df.columns:
        df.loc[df["repair_time_hours"] < 0, "repair_time_hours"] = np.nan

    if "inspection_score" in df.columns:
        df.loc[
            (df["inspection_score"] < 0) | (df["inspection_score"] > 100),
            "inspection_score"
        ] = np.nan

    if "fault_occurrence_rate" in df.columns:
        df.loc[df["fault_occurrence_rate"] < 0, "fault_occurrence_rate"] = np.nan

    if "fuel_efficiency" in df.columns:
        df.loc[
            (df["fuel_efficiency"] < 0) | (df["fuel_efficiency"] > 100),
            "fuel_efficiency"
        ] = np.nan

    if "delay_minutes" in df.columns:
        df.loc[df["delay_minutes"] < 0, "delay_minutes"] = np.nan

    if "safety_score" in df.columns:
        df.loc[
            (df["safety_score"] < 0) | (df["safety_score"] > 100),
            "safety_score"
        ] = np.nan

    # CNN features should be in [0, 1]
    for i in range(1, 6):
        col = f"cnn_feature_{i}"
        if col in df.columns:
            df.loc[(df[col] < 0) | (df[col] > 1), col] = np.nan

    return df


# ---------------------------------------------------------
# Handle missing values
# ---------------------------------------------------------
def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing numeric values with median values."""
    df = df.copy()
    existing_numeric_cols = [col for col in NUMERIC_COLUMNS if col in df.columns]

    if existing_numeric_cols:
        imputer = SimpleImputer(strategy="median")
        df[existing_numeric_cols] = imputer.fit_transform(df[existing_numeric_cols])

    return df


# ---------------------------------------------------------
# Encode categorical columns
# ---------------------------------------------------------
def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Encode categorical columns into numeric values."""
    df = df.copy()

    if "fault_severity" in df.columns:
        df["fault_severity"] = (
            df["fault_severity"]
            .astype(str)
            .str.strip()
            .str.lower()
            .map(SEVERITY_MAP)
        )
        # Fill any unmapped values with the median
        df["fault_severity"] = df["fault_severity"].fillna(1).astype(int)

    if "subsystem" in df.columns:
        df["subsystem"] = (
            df["subsystem"]
            .astype(str)
            .str.strip()
            .str.lower()
            .map(SUBSYSTEM_MAP)
        )
        df["subsystem"] = df["subsystem"].fillna(0).astype(int)

    if TARGET_COLUMN in df.columns:
        df[TARGET_COLUMN] = (
            df[TARGET_COLUMN]
            .astype(str)
            .str.strip()
            .str.lower()
            .map(TARGET_MAP)
        )
        df[TARGET_COLUMN] = df[TARGET_COLUMN].fillna(0).astype(int)

    return df


# ---------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create simple predictive features for the maintenance effectiveness model."""
    df = df.copy()

    # Flight hours per year of aircraft age
    if all(col in df.columns for col in ["flight_hours", "aircraft_age"]):
        df["hours_per_age"] = (
            df["flight_hours"] / np.maximum(df["aircraft_age"], 1)
        )

    # Fault stress index: occurrence rate weighted by severity
    if all(col in df.columns for col in ["fault_occurrence_rate", "fault_severity"]):
        df["fault_stress_index"] = (
            df["fault_occurrence_rate"] * (df["fault_severity"] + 1)
        )

    # Maintenance ratio: maintenance frequency relative to aircraft age
    if all(col in df.columns for col in ["maintenance_frequency", "aircraft_age"]):
        df["maintenance_ratio"] = (
            df["maintenance_frequency"] / np.maximum(df["aircraft_age"], 1)
        )

    # Efficiency-safety ratio
    if all(col in df.columns for col in ["fuel_efficiency", "safety_score"]):
        df["efficiency_safety_ratio"] = (
            df["fuel_efficiency"] / np.maximum(df["safety_score"], 1)
        )

    return df


# ---------------------------------------------------------
# Main cleaning pipeline
# ---------------------------------------------------------
def clean_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """Run full cleaning pipeline."""
    df = standardize_columns(df)
    df = df.drop_duplicates()
    df = clean_invalid_values(df)
    df = handle_missing_values(df)
    df = encode_categoricals(df)
    df = engineer_features(df)
    return df


# ---------------------------------------------------------
# Save cleaned data
# ---------------------------------------------------------
def save_data(df: pd.DataFrame, file_path: Path) -> None:
    """Save cleaned dataset to CSV."""
    file_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(file_path, index=False)


# ---------------------------------------------------------
# Script entry point
# ---------------------------------------------------------
if __name__ == "__main__":
    raw_df = load_data(RAW_FILE)
    cleaned_df = clean_pipeline(raw_df)
    save_data(cleaned_df, PROCESSED_FILE)

    print("Data cleaning completed successfully")
    print(f"Input file: {RAW_FILE}")
    print(f"Output file: {PROCESSED_FILE}")
    print(f"Rows after cleaning: {cleaned_df.shape[0]}")
    print(f"Columns after cleaning: {cleaned_df.shape[1]}")

    if TARGET_COLUMN in cleaned_df.columns:
        print("\nMaintenance effectiveness distribution:")
        print(cleaned_df[TARGET_COLUMN].value_counts())