"""
xgboost_model.py — XGBoost Classifier

Trains an XGBoost gradient-boosted tree classifier.
Feature importance via built-in gain scores.
"""

from pathlib import Path
import time
import joblib
import numpy as np
from xgboost import XGBClassifier
from sklearn.model_selection import cross_val_score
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
MODEL_FILE = BASE_DIR / "outputs" / "models" / "xgboost.pkl"


def train_xgboost(X_train, y_train):
    """Train an XGBoost classifier. Returns (model, training_time_s)."""
    model = XGBClassifier(
        n_estimators=150,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="mlogloss",
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    t0 = time.time()
    model.fit(X_train, y_train)
    return model, time.time() - t0


def run(X_train, X_test, y_train, y_test, feature_names: list) -> ModelResult:
    """Full XGBoost training + evaluation cycle."""
    print("  Training XGBoost...")

    model, train_time = train_xgboost(X_train, y_train)
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)

    print("  Running cross-validation...")
    cv = cross_val_score(
        XGBClassifier(
            n_estimators=100, random_state=42, n_jobs=-1,
            eval_metric="mlogloss", verbosity=0,
        ),
        np.vstack([X_train, X_test]),
        np.concatenate([y_train, y_test]),
        cv=3,
        scoring="f1_weighted",
        n_jobs=-1,
    )

    report = classification_report(y_test, y_pred, target_names=TARGET_NAMES, zero_division=0)

    result = evaluate_classifier(
        model_name="XGBoost",
        y_true=y_test,
        y_pred=y_pred,
        feature_names=feature_names,
        feature_importances=model.feature_importances_,
        training_time_s=train_time,
        y_pred_proba=y_pred_proba,
        cv_scores=cv,
        report_text=report,
    )

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_FILE)

    plot_confusion_matrix(result)
    plot_feature_importance(result)
    save_metrics_report(result)

    return result
