"""
svm_model.py — Support Vector Machine Classifier

Uses an RBF-kernel SVM with StandardScaler preprocessing.
Feature importance via permutation importance (sklearn.inspection).
Cross-validation on a capped sample for speed.
"""

from pathlib import Path
import time
import joblib
import numpy as np
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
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
MODEL_FILE = BASE_DIR / "outputs" / "models" / "svm.pkl"

# Cap dataset for SVM CV to avoid excessive runtime
SVM_CV_SAMPLE = 3000


def build_svm_pipeline() -> Pipeline:
    """Build SVM pipeline with scaling. Uses CalibratedClassifierCV for probability support."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", CalibratedClassifierCV(
            SVC(
                kernel="rbf",
                C=1.0,
                gamma="scale",
                class_weight="balanced",
                random_state=42,
            ),
            ensemble=False,
        )),
    ])


def run(X_train, X_test, y_train, y_test, feature_names: list) -> ModelResult:
    """Full SVM training + evaluation cycle."""
    print("  Training SVM (RBF kernel)...")

    pipe = build_svm_pipeline()
    t0 = time.time()
    pipe.fit(X_train, y_train)
    train_time = time.time() - t0
    y_pred = pipe.predict(X_test)
    y_pred_proba = pipe.predict_proba(X_test)

    # Permutation importance on test set
    print("  Computing permutation importance...")
    perm = permutation_importance(
        pipe, X_test, y_test,
        n_repeats=10,
        scoring="f1_weighted",
        random_state=42,
        n_jobs=-1,
    )
    importances = np.maximum(perm.importances_mean, 0)

    # Cross-validation (on capped sample for speed)
    print("  Running cross-validation...")
    X_all = np.vstack([X_train, X_test])
    y_all = np.concatenate([y_train, y_test])
    n = min(SVM_CV_SAMPLE, len(X_all))
    rng = np.random.default_rng(42)
    idx = rng.choice(len(X_all), n, replace=False)
    cv = cross_val_score(
        build_svm_pipeline(),
        X_all[idx], y_all[idx],
        cv=3,
        scoring="f1_weighted",
        n_jobs=-1,
    )

    report = classification_report(y_test, y_pred, target_names=TARGET_NAMES, zero_division=0)

    result = evaluate_classifier(
        model_name="SVM",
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
