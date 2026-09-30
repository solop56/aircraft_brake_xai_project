"""
nn_model.py — Multi-Layer Perceptron (Neural Network) Classifier

Uses sklearn's MLPClassifier (3-hidden-layer MLP).
Feature importance via permutation importance.
"""

from pathlib import Path
import time
import joblib
import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.inspection import permutation_importance
from sklearn.metrics import classification_report

from src.modeling.base import (
    ModelResult,
    evaluate_classifier,
    plot_confusion_matrix,
    plot_feature_importance,
    save_metrics_report,
    TARGET_NAMES,
)

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_FILE = BASE_DIR / "outputs" / "models" / "neural_network.pkl"


def build_mlp_pipeline() -> Pipeline:
    """Build MLP pipeline with scaling."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            activation="relu",
            solver="adam",
            learning_rate_init=0.001,
            max_iter=300,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=42,
            verbose=False,
        )),
    ])


def run(X_train, X_test, y_train, y_test, feature_names: list) -> ModelResult:
    """Full MLP training + evaluation cycle."""
    print("  Training Neural Network (MLP)...")

    pipe = build_mlp_pipeline()
    t0 = time.time()
    pipe.fit(X_train, y_train)
    train_time = time.time() - t0
    y_pred = pipe.predict(X_test)
    y_pred_proba = pipe.predict_proba(X_test)

    # Permutation importance
    print("  Computing permutation importance...")
    perm = permutation_importance(
        pipe, X_test, y_test,
        n_repeats=10,
        scoring="f1_weighted",
        random_state=42,
        n_jobs=-1,
    )
    importances = np.maximum(perm.importances_mean, 0)

    # Cross-validation
    print("  Running cross-validation...")
    X_all = np.vstack([X_train, X_test])
    y_all = np.concatenate([y_train, y_test])
    cv = cross_val_score(
        build_mlp_pipeline(),
        X_all, y_all,
        cv=3,
        scoring="f1_weighted",
        n_jobs=-1,
    )

    report = classification_report(y_test, y_pred, target_names=TARGET_NAMES, zero_division=0)

    result = evaluate_classifier(
        model_name="Neural Network",
        y_true=y_test,
        y_pred=y_pred,
        feature_names=feature_names,
        feature_importances=importances,
        training_time_s=train_time,
        y_pred_proba=y_pred_proba,
        cv_scores=cv,
        report_text=report,
    )

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, MODEL_FILE)

    plot_confusion_matrix(result)
    plot_feature_importance(result)
    save_metrics_report(result)

    return result
