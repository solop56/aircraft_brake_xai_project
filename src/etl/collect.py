"""
collect.py — ETL Stage 1: Data Collection

Loads the primary maintenance records CSV dataset.
"""

from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_FILE = BASE_DIR / "data" / "aviation_fault_maintenance_dataset.csv"


# ------------------------------------------------------------------
# Source — Maintenance records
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
# Master collector
# ------------------------------------------------------------------
def collect_all_sources(file_path: Path = RAW_FILE) -> pd.DataFrame:
    """
    Collect operational data from the maintenance records CSV.

    Returns
    -------
    pd.DataFrame
        DataFrame containing the maintenance records.
    """
    return load_maintenance_records(file_path)
