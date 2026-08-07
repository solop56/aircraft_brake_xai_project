"""
main.py — Predictive Analytics Pipeline Entry Point

Objectives
----------
1. Examine operational data (sensor readings, maintenance records, event logs)
2. Run a modular ETL pipeline (collect -> clean -> transform -> validate -> save)
3. Train 5 ML prediction models: Random Forest, XGBoost, SVM, Neural Network, LSTM
4. Evaluate & compare: Accuracy, Precision, Recall, F1-Score, MAE per model

Outputs
-------
  data/processed/operational_data_clean.csv       ← ETL output
  outputs/models/                                 ← Saved model files (5)
  outputs/plots/confusion_matrix_<model>.png      ← Per-model (5)
  outputs/plots/feature_importance_<model>.png    ← Per-model (5)
  outputs/plots/model_comparison_bar.png          ← All models vs metrics
  outputs/plots/model_comparison_line.png         ← Line chart comparison
  outputs/plots/model_comparison_area.png         ← Area chart comparison
  outputs/plots/model_comparison_candlestick.png  ← CV F1 distribution
  outputs/reports/metrics_<model>.txt             ← Per-model (5)
  outputs/reports/model_comparison.csv            ← All metrics in one table
"""

from pathlib import Path
import sys
import time

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.etl.pipeline import run_etl_pipeline
from src.modeling.compare import run_all_models


def header(title: str) -> None:
    print("\n" + "=" * 62)
    print(f"  {title}")
    print("=" * 62)


def section(step: int, total: int, label: str) -> None:
    print(f"\n[Step {step}/{total}] {label}")
    print("-" * 50)


def main() -> None:
    t0 = time.time()

    header("Predictive Analytics Pipeline — Operational Data")
    print(
        "\n  Objectives:\n"
        "  1. Examine sensor, maintenance & event log data\n"
        "  2. Modular ETL: collect -> clean -> transform -> validate\n"
        "  3. Train 5 ML models: RF, XGBoost, SVM, NN, LSTM\n"
        "  4. Evaluate: Accuracy, Precision, Recall, F1, MAE\n"
    )

    # -- Step 1: ETL Pipeline --------------------------------------
    section(1, 2, "ETL Pipeline")
    df = run_etl_pipeline()

    print(f"\n  Dataset summary:")
    print(f"    Rows     : {df.shape[0]:,}")
    print(f"    Columns  : {df.shape[1]}")

    if "maintenance_effectiveness" in df.columns:
        dist = df["maintenance_effectiveness"].value_counts().sort_index()
        label_map = {0: "Needs Improvement", 1: "Moderate", 2: "Effective"}
        print(f"    Target distribution:")
        for k, v in dist.items():
            print(f"      {label_map.get(k, k)}: {v:,}")

    # -- Step 2: Model Training & Evaluation ----------------------
    section(2, 2, "Model Training, Evaluation & Comparison")
    results = run_all_models()

    # -- Final Summary ---------------------------------------------
    elapsed = time.time() - t0
    header("Pipeline Complete")

    print("\n  Model Performance Summary")
    print(f"  {'Model':<22} {'Accuracy':>9} {'Precision':>10} "
          f"{'Recall':>8} {'F1':>8} {'MAE':>7} {'Time(s)':>8}")
    print(f"  {'-' * 76}")
    for r in results:
        print(
            f"  {r.name:<22} {r.accuracy:>9.4f} {r.precision:>10.4f} "
            f"{r.recall:>8.4f} {r.f1:>8.4f} {r.mae:>7.4f} {r.training_time_s:>8.2f}"
        )

    print(f"\n  Outputs saved to:")
    print(f"    outputs/plots/   — {10 + 4} chart files")
    print(f"    outputs/reports/ — {len(results)} metric reports + model_comparison.csv")
    print(f"    outputs/models/  — {len(results)} saved model files")
    print(f"\n  Total runtime: {elapsed:.1f}s")
    print("=" * 62)


if __name__ == "__main__":
    main()
