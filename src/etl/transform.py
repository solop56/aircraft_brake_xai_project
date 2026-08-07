"""
transform.py — ETL Stage 3: Feature Engineering & Transformation

Responsibilities:
  - Engineer domain-relevant composite features
  - Compute rolling statistics (temporal window features for LSTM)
  - Prepare sequence-ordered data for time-series modelling

Input : cleaned DataFrame (from clean.py)
Output: feature-enriched DataFrame saved to data/processed/
"""

from pathlib import Path
import numpy as np
import pandas as pd

WINDOW_SIZE = 10  # rolling window for temporal features


# ------------------------------------------------------------------
# Domain feature engineering
# ------------------------------------------------------------------
def engineer_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create composite operational features."""
    df = df.copy()

    # Flight intensity: hours flown per year of age
    if {"flight_hours", "aircraft_age"}.issubset(df.columns):
        df["hours_per_age"] = df["flight_hours"] / np.maximum(df["aircraft_age"], 1)

    # Fault stress index: occurrence rate scaled by severity class
    if {"fault_occurrence_rate", "fault_severity"}.issubset(df.columns):
        df["fault_stress_index"] = (
            df["fault_occurrence_rate"] * (df["fault_severity"] + 1)
        )

    # Maintenance intensity: maintenance frequency relative to aircraft age
    if {"maintenance_frequency", "aircraft_age"}.issubset(df.columns):
        df["maintenance_ratio"] = (
            df["maintenance_frequency"] / np.maximum(df["aircraft_age"], 1)
        )

    # Efficiency–safety composite
    if {"fuel_efficiency", "safety_score"}.issubset(df.columns):
        df["efficiency_safety_ratio"] = (
            df["fuel_efficiency"] / np.maximum(df["safety_score"], 1)
        )

    # Sensor health composite (higher = more stress)
    if {"sensor_temperature_c", "sensor_pressure_psi", "sensor_vibration_rms"}.issubset(df.columns):
        df["sensor_stress_composite"] = (
            (df["sensor_temperature_c"] / 200)
            + (1 - df["sensor_pressure_psi"] / 260)
            + (df["sensor_vibration_rms"] / 6)
        ).clip(0, 3)

    # Event risk score
    if {"event_fault_detected", "event_maintenance_triggered", "event_severity_score"}.issubset(df.columns):
        df["event_risk_score"] = (
            df["event_fault_detected"] * 3
            + df["event_maintenance_triggered"] * 2
            + df["event_severity_score"] / 10
        )

    return df


# ------------------------------------------------------------------
# Rolling / temporal window features
# ------------------------------------------------------------------
def add_rolling_features(df: pd.DataFrame, window: int = WINDOW_SIZE) -> pd.DataFrame:
    """
    Compute rolling mean and std for key numeric sensors,
    sorted by aircraft_id and flight_hours to preserve time ordering.
    These features allow LSTM and other models to capture temporal patterns.
    """
    df = df.copy()

    # Sort to establish temporal ordering
    sort_cols = []
    if "aircraft_id" in df.columns:
        sort_cols.append("aircraft_id")
    if "flight_hours" in df.columns:
        sort_cols.append("flight_hours")
    if sort_cols:
        df = df.sort_values(sort_cols).reset_index(drop=True)

    rolling_targets = [
        c for c in [
            "sensor_temperature_c",
            "sensor_pressure_psi",
            "sensor_vibration_rms",
            "fault_occurrence_rate",
            "safety_score",
        ]
        if c in df.columns
    ]

    group_col = "aircraft_id" if "aircraft_id" in df.columns else None

    for col in rolling_targets:
        if group_col:
            rolled_mean = df.groupby(group_col)[col].transform(
                lambda x: x.rolling(window, min_periods=1).mean()
            )
            rolled_std = df.groupby(group_col)[col].transform(
                lambda x: x.rolling(window, min_periods=1).std().fillna(0)
            )
        else:
            rolled_mean = df[col].rolling(window, min_periods=1).mean()
            rolled_std = df[col].rolling(window, min_periods=1).std().fillna(0)

        df[f"{col}_roll_mean"] = rolled_mean.round(4)
        df[f"{col}_roll_std"] = rolled_std.round(4)

    return df


# ------------------------------------------------------------------
# Master transform pipeline
# ------------------------------------------------------------------
def transform_pipeline(df: pd.DataFrame) -> pd.DataFrame:
    """Run all transformation steps and return enriched DataFrame."""
    df = engineer_domain_features(df)
    df = add_rolling_features(df)
    return df
