"""
pipeline.py — ETL Orchestrator

Runs the full ETL sequence:
    collect -> clean -> transform -> validate -> save

Exposes run_etl_pipeline() used by main.py.
"""

from pathlib import Path
import pandas as pd

from src.etl.collect import collect_all_sources, RAW_FILE
from src.etl.clean import clean_pipeline, validate_schema
from src.etl.transform import transform_pipeline

BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_FILE = BASE_DIR / "data" / "processed" / "operational_data_clean.csv"


def run_etl_pipeline(
    raw_file: Path = RAW_FILE,
    output_file: Path = PROCESSED_FILE,
) -> pd.DataFrame:
    """
    Execute the full ETL pipeline.

    Stages
    ------
    1. Collect  — merge maintenance records + sensor readings + event logs
    2. Clean    — standardise, validate, impute, encode
    3. Transform— engineer domain features + rolling temporal features
    4. Validate — schema checks with pass/fail report
    5. Save     — write processed CSV

    Returns
    -------
    pd.DataFrame  The final processed dataset.
    """
    # 1. Collect
    print("  [1/4] Collecting data from all sources...")
    raw_df = collect_all_sources(raw_file)

    # 2. Clean
    print("  [2/4] Cleaning and validating raw data...")
    clean_df = clean_pipeline(raw_df)

    # 3. Transform
    print("  [3/4] Engineering features...")
    final_df = transform_pipeline(clean_df)

    # 4. Validate
    print("  [4/4] Running schema validation...")
    report = validate_schema(final_df)
    passes = sum(report.values())
    total = len(report)
    print(f"    Validation : {passes}/{total} checks passed")
    for check, ok in report.items():
        status = "PASS" if ok else "FAIL"
        print(f"      [{status}] {check}")

    # 5. Save
    output_file.parent.mkdir(parents=True, exist_ok=True)
    # Use extended-length path prefix on Windows to avoid OSError on long/special-char paths
    import platform
    save_path = (
        "\\\\?\\" + str(output_file.resolve())
        if platform.system() == "Windows"
        else str(output_file)
    )
    final_df.to_csv(save_path, index=False)
    print(f"\n    Saved processed data -> {output_file}")
    print(f"    Final shape          : {final_df.shape[0]:,} rows × {final_df.shape[1]} features")

    return final_df
