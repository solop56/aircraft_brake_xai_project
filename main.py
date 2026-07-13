"""
main.py

Entry point for the Aircraft Wheel Brake XAI prototype.

Runs the full pipeline:
1. Data cleaning & preprocessing
2. Model training & evaluation
3. SHAP explainability analysis
"""

from pathlib import Path
import sys

# Ensure project root is on the path
BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))

from src.preprocessing.clean_data import (
    load_data,
    clean_pipeline,
    save_data,
    RAW_FILE,
    PROCESSED_FILE,
    TARGET_COLUMN,
)
from src.modeling.train_model import (
    load_cleaned_data,
    prepare_training_data,
    split_data,
    train_random_forest,
    evaluate_model,
    save_outputs,
    PROCESSED_FILE as TRAIN_INPUT,
    MODEL_FILE,
    FEATURES_FILE,
    REPORT_FILE,
    CONFUSION_MATRIX_FILE,
)
from src.explainability.explain_with_shap import (
    load_resources,
    prepare_features,
    generate_shap_values,
    save_shap_summary_plot,
    save_feature_importance,
    save_explained_predictions,
    SHAP_PLOT_FILE,
    IMPORTANCE_FILE,
    PREDICTIONS_FILE,
)


def main():
    print("=" * 60)
    print("  Aircraft Maintenance Effectiveness XAI Pipeline")
    print("=" * 60)

    # ---- Step 1: Data Cleaning ----
    print("\n[Step 1/3] Cleaning data...")
    raw_df = load_data(RAW_FILE)
    cleaned_df = clean_pipeline(raw_df)
    save_data(cleaned_df, PROCESSED_FILE)

    print(f"  Input:   {RAW_FILE}")
    print(f"  Output:  {PROCESSED_FILE}")
    print(f"  Rows:    {cleaned_df.shape[0]}")
    print(f"  Columns: {cleaned_df.shape[1]}")

    if TARGET_COLUMN in cleaned_df.columns:
        print(f"\n  Target distribution:")
        for label, count in cleaned_df[TARGET_COLUMN].value_counts().items():
            print(f"    {label}: {count}")

    # ---- Step 2: Model Training ----
    print("\n[Step 2/3] Training model...")
    df = load_cleaned_data(TRAIN_INPUT)
    X, y, features = prepare_training_data(df)

    print(f"  Features used: {len(features)}")

    X_train, X_test, y_train, y_test = split_data(X, y)
    model = train_random_forest(X_train, y_train)
    report = evaluate_model(model, X_test, y_test)
    save_outputs(model, features, report, X_test, y_test)

    print(report)
    print(f"  Model saved to:            {MODEL_FILE}")
    print(f"  Confusion matrix saved to: {CONFUSION_MATRIX_FILE}")

    # ---- Step 3: SHAP Explainability ----
    print("\n[Step 3/3] Running SHAP explainability analysis...")
    df, model, features = load_resources()
    X = prepare_features(df, features)

    shap_combined, shap_for_plot = generate_shap_values(model, X)

    save_shap_summary_plot(shap_for_plot, X)
    importance = save_feature_importance(shap_combined, X)
    predictions = save_explained_predictions(model, X, shap_combined, df)

    print(f"  SHAP plot saved to:        {SHAP_PLOT_FILE}")
    print(f"  Feature importance:        {IMPORTANCE_FILE}")
    print(f"  Explained predictions:     {PREDICTIONS_FILE}")

    print("\n  Top 5 most important features:")
    for _, row in importance.head(5).iterrows():
        print(f"    {row['feature']}: {row['mean_abs_shap_value']:.4f}")

    print("\n" + "=" * 60)
    print("  Pipeline completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
