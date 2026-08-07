# Predictive Analytics Pipeline for Aircraft Maintenance

A modular machine learning pipeline for predicting maintenance effectiveness
from multi-source operational data, with comprehensive model evaluation and
visualisation.

---

## Objectives

1. **Examine Operational Data** — sensor readings, maintenance records, and event logs
2. **Modular ETL Pipeline** — collect → clean → transform → validate → save
3. **Five ML Prediction Models** — Random Forest, XGBoost, SVM, Neural Network, LSTM
4. **Evaluate Performance Metrics** — Accuracy, Precision, Recall, F1-Score, MAE

---

## Project Structure

```
aircraft_brake_xai_project/
├── main.py                                 ← Pipeline entry point
├── pyproject.toml                          ← Dependencies
├── data/
│   ├── aviation_fault_maintenance_dataset.csv  ← Source dataset
│   └── processed/
│       └── operational_data_clean.csv      ← ETL output
├── src/
│   ├── etl/
│   │   ├── collect.py      ← Multi-source data collection
│   │   ├── clean.py        ← Cleaning, validation, encoding
│   │   ├── transform.py    ← Feature engineering + rolling stats
│   │   └── pipeline.py     ← ETL orchestrator
│   └── modeling/
│       ├── base.py             ← Shared ModelResult + plot utilities
│       ├── random_forest.py    ← Random Forest model
│       ├── xgboost_model.py    ← XGBoost model
│       ├── svm_model.py        ← SVM (RBF) model
│       ├── nn_model.py         ← MLP Neural Network model
│       ├── lstm_model.py       ← LSTM model (TF/Keras or fallback)
│       └── compare.py          ← Multi-model training + comparison charts
└── outputs/
    ├── models/              ← Saved model artifacts (5)
    ├── plots/               ← All chart outputs (14 files)
    └── reports/             ← Metric reports (5 + 1 comparison CSV)
```

---

## Setup

```bash
pip install -e .
# or with uv:
uv sync
```

> **Note on LSTM:** The LSTM model uses TensorFlow/Keras (Python 3.10–3.12).
> On Python 3.14, an MLP sequential fallback is used automatically.

---

## Run

```bash
python main.py
```

---

## Outputs

| File | Description |
|---|---|
| `outputs/plots/confusion_matrix_<model>.png` | Per-model confusion matrix (5 files) |
| `outputs/plots/feature_importance_<model>.png` | Per-model feature importance (5 files) |
| `outputs/plots/model_comparison_bar.png` | Grouped bar chart (Acc, Pre, Rec, F1, MAE) |
| `outputs/plots/model_comparison_line.png` | Line chart across models |
| `outputs/plots/model_comparison_area.png` | Area chart across models |
| `outputs/plots/model_comparison_candlestick.png` | CV F1 distribution (candlestick) |
| `outputs/reports/metrics_<model>.txt` | Per-model metric report (5 files) |
| `outputs/reports/model_comparison.csv` | All metrics in one table |

---

## Operational Data Sources (ETL)

| Source | Description |
|---|---|
| **Maintenance records** | Existing CSV: aircraft age, flight hours, inspection scores, fault rates, etc. |
| **Sensor readings** | Simulated: engine temperature (°C), brake pressure (PSI), vibration (g RMS) |
| **Event logs** | Simulated: inspection pass/fail, fault detection, maintenance triggers, severity score |

---

## Models & Feature Importance Method

| Model | Feature Importance |
|---|---|
| Random Forest | Built-in `.feature_importances_` |
| XGBoost | Built-in `.feature_importances_` (gain) |
| SVM | Permutation importance |
| Neural Network | Permutation importance |
| LSTM | Permutation importance on temporal windows |
