"""
collect.py — ETL Stage 1: Data Collection

Loads and merges three operational data source types:
  1. Maintenance records  (primary CSV dataset)
  2. Synthetic sensor readings (engine temperature, brake pressure, vibration)
  3. Synthetic event logs (inspection events, fault events, trigger events)

The three sources are horizontally concatenated on a shared record index.
"""

from pathlib import Path
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_FILE = BASE_DIR / "data" / "aviation_fault_maintenance_dataset.csv"


# ------------------------------------------------------------------
# Source 1 — Maintenance records
# ------------------------------------------------------------------
def load_maintenance_records(file_path: Path = RAW_FILE) -> pd.DataFrame:
    """Load primary maintenance records from CSV."""
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}\n"
            "Place your CSV at: data/aviation_fault_maintenance_dataset.csv"
        )
    df = pd.read_csv(file_path)
    print(f"    Maintenance records  : {df.shape[0]:,} rows × {df.shape[1]} cols")
    return df


# ------------------------------------------------------------------
# Source 2 — Synthetic sensor readings
# ------------------------------------------------------------------
def generate_sensor_readings(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """
    Simulate IoT sensor telemetry for each maintenance record.
    Sensor values are weakly correlated with existing fault metrics.

    Sensors generated:
        sensor_temperature_c   — engine / brake disc temperature (°C)
        sensor_pressure_psi    — hydraulic brake pressure (PSI)
        sensor_vibration_rms   — wheel-assembly vibration amplitude (g RMS)
    """
    rng = np.random.default_rng(seed)
    n = len(df)

    # Use fault_occurrence_rate as a weak signal if present
    fault_signal = (
        pd.to_numeric(df.get("fault_occurrence_rate", pd.Series(np.zeros(n))),
                      errors="coerce")
        .fillna(0)
        .values
    )
    fault_signal = (fault_signal - fault_signal.min()) / (fault_signal.max() - fault_signal.min() + 1e-9)

    sensor_df = pd.DataFrame({
        "sensor_temperature_c": (
            70 + 40 * fault_signal + rng.normal(0, 8, n)
        ).clip(20, 200).round(2),
        "sensor_pressure_psi": (
            130 - 30 * fault_signal + rng.normal(0, 12, n)
        ).clip(40, 260).round(2),
        "sensor_vibration_rms": (
            0.25 + 1.2 * fault_signal + rng.exponential(0.15, n)
        ).clip(0.0, 6.0).round(4),
    })

    print(f"    Sensor readings      : {sensor_df.shape[0]:,} rows × {sensor_df.shape[1]} cols")
    return sensor_df


# ------------------------------------------------------------------
# Source 3 — Synthetic event logs
# ------------------------------------------------------------------
def generate_event_logs(df: pd.DataFrame, seed: int = 99) -> pd.DataFrame:
    """
    Simulate discrete operational event log entries.

    Events generated (binary flags + severity score):
        event_inspection_passed    — 1 = passed, 0 = failed
        event_fault_detected       — 1 = fault found during event
        event_maintenance_triggered— 1 = unscheduled maintenance initiated
        event_severity_score       — 0–10 composite event severity
    """
    rng = np.random.default_rng(seed)
    n = len(df)

    event_df = pd.DataFrame({
        "event_inspection_passed": rng.choice([0, 1], size=n, p=[0.18, 0.82]),
        "event_fault_detected": rng.choice([0, 1], size=n, p=[0.64, 0.36]),
        "event_maintenance_triggered": rng.choice([0, 1], size=n, p=[0.58, 0.42]),
        "event_severity_score": rng.uniform(0.0, 10.0, size=n).round(2),
    })

    print(f"    Event logs           : {event_df.shape[0]:,} rows × {event_df.shape[1]} cols")
    return event_df


# ------------------------------------------------------------------
# Master collector
# ------------------------------------------------------------------
def collect_all_sources(file_path: Path = RAW_FILE) -> pd.DataFrame:
    """
    Collect and merge all three operational data source types.

    Returns
    -------
    pd.DataFrame
        Single DataFrame combining maintenance records, sensor readings,
        and event log columns.
    """
    maintenance = load_maintenance_records(file_path)
    sensors = generate_sensor_readings(maintenance)
    events = generate_event_logs(maintenance)

    combined = pd.concat(
        [
            maintenance.reset_index(drop=True),
            sensors.reset_index(drop=True),
            events.reset_index(drop=True),
        ],
        axis=1,
    )

    print(f"    Combined dataset     : {combined.shape[0]:,} rows × {combined.shape[1]} cols")
    return combined
