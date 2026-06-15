"""
clean_data.py

Preprocessing script for the Aircraft Wheel Brake XAI prototype.

Purpose:
- Load raw Abuja aircraft wheel-brake prototype data
- Clean noisy operational records
- Handle missing values
- Standardize fields
- Engineer simple model-ready features
- Save cleaned dataset for model training

Expected input:
    data/raw/abuja_brake_data.csv

Output:
    data/processed/abuja_brake_data_cleaned.csv
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parents[2]
RAW_FILE = BASE_DIR / "data" / "raw" / "abuja_brake_data.csv"
PROCESSED_FILE = BASE_DIR / "data" / "processed" / "abuja_brake_data_cleaned.csv"


# ---------------------------------------------------------
# Required / expected columns for the prototype
# ---------------------------------------------------------
NUMERIC_COLUMNS = [
    "landing_count",
    "taxi_time_min",
    "brake_temp_c",
    "wear_pin_pct",
    "hydraulic_pressure",
    "runway_length_m",
    "ambient_temp_c",
    "humidity_pct",
    "days_since_last_maintenance",
]

OPTIONAL_COLUMNS = [
    "aircraft_id",
    "flight_cycle",
    "maintenance_flag",
    "failure_label",
]


# ---------------------------------------------------------
# Load data
# ---------------------------------------------------------
def load_data(file_path: Path) -> pd.DataFrame:
    """Load raw CSV data from the data/raw folder."""
    if not file_path.exists():
        raise FileNotFoundError(
            f"Raw data file not found: {file_path}\n"
            "Please place your dataset at: data/raw/abuja_brake_data.csv"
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
    if "humidity_pct" in df.columns:
        df.loc[
            (df["humidity_pct"] < 0) | (df["humidity_pct"] > 100),
            "humidity_pct"
        ] = np.nan

    if "wear_pin_pct" in df.columns:
        df.loc[
            (df["wear_pin_pct"] < 0) | (df["wear_pin_pct"] > 100),
            "wear_pin_pct"
        ] = np.nan

    if "taxi_time_min" in df.columns:
        df.loc[df["taxi_time_min"] < 0, "taxi_time_min"] = np.nan

    if "brake_temp_c" in df.columns:
        # Prototype safety range for brake temperature
        df.loc[
            (df["brake_temp_c"] < 0) | (df["brake_temp_c"] > 600),
            "brake_temp_c"
        ] = np.nan

    if "hydraulic_pressure" in df.columns:
        df.loc[df["hydraulic_pressure"] < 0, "hydraulic_pressure"] = np.nan

    if "runway_length_m" in df.columns:
        df.loc[df["runway_length_m"] <= 0, "runway_length_m"] = np.nan

    if "days_since_last_maintenance" in df.columns:
        df.loc[
            df["days_since_last_maintenance"] < 0,
            "days_since_last_maintenance"
        ] = np.nan

    if "landing_count" in df.columns:
        df.loc[df["landing_count"] < 0, "landing_count"] = np.nan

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
# Standardize categorical / flag columns
# ---------------------------------------------------------
def standardize_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Convert maintenance_flag and failure_label into 0/1 values where present."""
    df = df.copy()

    if "maintenance_flag" in df.columns:
        df["maintenance_flag"] = (
            df["maintenance_flag"]
            .astype(str)
            .str.strip()
            .str.lower()
            .map({
                "yes": 1, "y": 1, "true": 1, "1": 1,
                "no": 0, "n": 0, "false": 0, "0": 0,
            })
            .fillna(0)
            .astype(int)
        )

    if "failure_label" in df.columns:
        df["failure_label"] = (
            pd.to_numeric(df["failure_label"], errors="coerce")
            .fillna(0)
            .astype(int)
        )
        df["failure_label"] = df["failure_label"].clip(0, 1)

    return df


# ---------------------------------------------------------
# Feature engineering
# ---------------------------------------------------------
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create simple predictive features for the brake-risk model."""
    df = df.copy()

    if "brake_temp_c" in df.columns:
        df["high_temp_flag"] = (df["brake_temp_c"] > 280).astype(int)

    if "wear_pin_pct" in df.columns:
        df["low_wear_flag"] = (df["wear_pin_pct"] < 25).astype(int)

    if "days_since_last_maintenance" in df.columns:
        df["maintenance_due_flag"] = (
            df["days_since_last_maintenance"] > 120
        ).astype(int)

    if all(col in df.columns for col in ["landing_count", "brake_temp_c", "wear_pin_pct"]):
        df["stress_index"] = (
            df["landing_count"] * df["brake_temp_c"]
        ) / np.maximum(df["wear_pin_pct"], 1)

    if all(col in df.columns for col in ["brake_temp_c", "taxi_time_min"]):
        df["temp_per_taxi_min"] = (
            df["brake_temp_c"] / np.maximum(df["taxi_time_min"], 1)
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
    df = standardize_flags(df)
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

    if "failure_label" in cleaned_df.columns:
        print("\nFailure label distribution:")
        print(cleaned_df["failure_label"].value_counts())