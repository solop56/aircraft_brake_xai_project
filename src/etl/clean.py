"""
clean.py — ETL Stage 2: Data Cleaning & Validation

Responsibilities:
  - Standardise column names (snake_case)
  - Remove duplicate records
  - Cast and range-validate all numeric fields (maintenance + sensor + event)
  - Handle missing values via median imputation
  - Encode categorical columns (ordinal)
  - Encode the target label

Input : raw combined DataFrame (from collect.py)
Output: cleaned DataFrame ready for transform.py
"""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer


# ------------------------------------------------------------------
# Column specifications
# ------------------------------------------------------------------
NUMERIC_MAINTENANCE = [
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

NUMERIC_SENSORS = [
    "sensor_temperature_c",
    "sensor_pressure_psi",
    "sensor_vibration_rms",
]

NUMERIC_EVENTS = [
    "event_inspection_passed",
    "event_fault_detected",
    "event_maintenance_triggered",
    "event_severity_score",
]

ALL_NUMERIC = NUMERIC_MAINTENANCE + NUMERIC_SENSORS + NUMERIC_EVENTS

CATEGORICAL_COLUMNS = ["fault_severity", "subsystem"]
TARGET_COLUMN = "maintenance_effectiveness"
ID_COLUMN = "aircraft_id"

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

# Valid value ranges: (min, max) — None means no bound on that side
VALUE_RANGES = {
    "aircraft_age": (0, None),
    "flight_hours": (0, None),
    "maintenance_frequency": (0, None),
    "repair_time_hours": (0, None),
    "inspection_score": (0, 100),
    "fault_occurrence_rate": (0, None),
    "fuel_efficiency": (0, 100),
    "delay_minutes": (0, None),
    "safety_score": (0, 100),
    "cnn_feature_1": (0, 1),
    "cnn_feature_2": (0, 1),
    "cnn_feature_3": (0, 1),
    "cnn_feature_4": (0, 1),
    "cnn_feature_5": (0, 1),
    "sensor_temperature_c": (0, 500),
    "sensor_pressure_psi": (0, 500),
    "sensor_vibration_rms": (0, 50),
    "event_inspection_passed": (0, 1),
    "event_fault_detected": (0, 1),
    "event_maintenance_triggered": (0, 1),
    "event_severity_score": (0, 10),
}


# ------------------------------------------------------------------
# Stage functions
# ------------------------------------------------------------------
def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise column names to lowercase snake_case."""
    df = df.copy()
    df.columns = (
        df.columns
        .str.strip()
        .str.lower()
        .str.replace(r"[\s\-]+", "_", regex=True)
    )
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop exact duplicate rows."""
    before = len(df)
    df = df.drop_duplicates()
    dropped = before - len(df)
    if dropped:
        print(f"    Removed {dropped:,} duplicate rows")
    return df


def cast_and_range_validate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cast numeric columns to float and replace out-of-range values with NaN
    so they can be imputed in the next step.
    """
    df = df.copy()
    for col in ALL_NUMERIC:
        if col not in df.columns:
            continue
        df[col] = pd.to_numeric(df[col], errors="coerce")
        lo, hi = VALUE_RANGES.get(col, (None, None))
        if lo is not None:
            df.loc[df[col] < lo, col] = np.nan
        if hi is not None:
            df.loc[df[col] > hi, col] = np.nan
    return df


def impute_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Fill missing numeric values with column median."""
    df = df.copy()
    existing = [c for c in ALL_NUMERIC if c in df.columns]
    if existing:
        imputer = SimpleImputer(strategy="median")
        df[existing] = imputer.fit_transform(df[existing])
    return df


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    """Ordinal-encode categorical columns and the target."""
    df = df.copy()

    if "fault_severity" in df.columns:
        df["fault_severity"] = (
            df["fault_severity"].astype(str).str.strip().str.lower().map(SEVERITY_MAP)
        )
        df["fault_severity"] = df["fault_severity"].fillna(1).astype(int)

    if "subsystem" in df.columns:
        df["subsystem"] = (
            df["subsystem"].astype(str).str.strip().str.lower().map(SUBSYSTEM_MAP)
        )
        df["subsystem"] = df["subsystem"].fillna(0).astype(int)

    if TARGET_COLUMN in df.columns:
        df[TARGET_COLUMN] = (
            df[TARGET_COLUMN].astype(str).str.strip().str.lower().map(TARGET_MAP)
        )
        df[TARGET_COLUMN] = df[TARGET_COLUMN].fillna(0).astype(int)

    return df


# ------------------------------------------------------------------
# Validation report
# ------------------------------------------------------------------
def validate_schema(df: pd.DataFrame) -> dict:
    """
    Run basic schema checks and return a pass/fail report dict.
    Each key is a check name; value is True (pass) or False (fail).
    """
    checks = {}
    checks["has_target_column"] = TARGET_COLUMN in df.columns
    checks["no_all_nan_columns"] = not df.isnull().all(axis=0).any()
    checks["no_duplicate_rows"] = not df.duplicated().any()
    checks["target_values_valid"] = (
        df[TARGET_COLUMN].isin([0, 1, 2]).all()
        if TARGET_COLUMN in df.columns
        else False
    )
    for col in ["aircraft_age", "flight_hours", "safety_score"]:
        checks[f"column_present_{col}"] = col in df.columns
    return checks


# ------------------------------------------------------------------
# Master cleaning pipeline
# ------------------------------------------------------------------
def clean_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """Run the full cleaning pipeline and return a clean DataFrame."""
    df = standardise_columns(df)
    df = remove_duplicates(df)
    df = cast_and_range_validate(df)
    df = impute_missing(df)
    df = encode_categoricals(df)
    return df
