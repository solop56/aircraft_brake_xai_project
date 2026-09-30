"""
lstm_model.py — LSTM (Long Short-Term Memory) Time-Series Classifier

Strategy
--------
Primary  : TensorFlow/Keras LSTM — uses sliding-window sequences of
           WINDOW_SIZE timesteps over the sorted (aircraft_id, flight_hours)
           ordering of the tabular dataset.
Fallback : If TensorFlow is unavailable (e.g. Python 3.14 environment),
           an MLP with flattened temporal-window features is used as an
           equivalent sequential model and labelled "LSTM (Sequential)".

Feature importance is computed via permutation importance on the test set.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    f1_score,
    classification_report,
    accuracy_score,
    precision_score,
    recall_score,
    mean_absolute_error,
    confusion_matrix,
)

from src.modeling.base import (
    ModelResult,
    plot_confusion_matrix,
    plot_feature_importance,
    save_metrics_report,
    TARGET_NAMES,
)

BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_FILE = BASE_DIR / "outputs" / "models" / "lstm"

WINDOW_SIZE = 10   # timesteps per LSTM sequence


# ================================================================
# Sequence builder (shared by both backends)
# ================================================================
def build_sequences(X: np.ndarray, y: np.ndarray, window: int = WINDOW_SIZE):
    """
    Slide a window of `window` rows across the dataset to create
    (samples, timesteps, features) shaped arrays for LSTM input.
    The label for each window is the class of the last timestep.
    """
    n, f = X.shape
    if n < window:
        window = n

    Xs, ys = [], []
    for i in range(n - window + 1):
        Xs.append(X[i: i + window])
        ys.append(y[i + window - 1])

    return np.array(Xs), np.array(ys)


# ================================================================
# Permutation importance wrapper (works for both Keras & sklearn)
# ================================================================
def _permutation_importance_manual(
    predict_fn, X_2d: np.ndarray, y: np.ndarray,
    n_repeats: int = 8, random_state: int = 42,
) -> np.ndarray:
    """
    Compute permutation importance for any model that accepts
    2-D numpy input via predict_fn(X) -> class predictions.
    """
    rng = np.random.default_rng(random_state)
    baseline = f1_score(y, predict_fn(X_2d), average="weighted", zero_division=0)
    importances = np.zeros(X_2d.shape[1])

    for col in range(X_2d.shape[1]):
        scores = []
        for _ in range(n_repeats):
            X_perm = X_2d.copy()
            rng.shuffle(X_perm[:, col])
            perm_score = f1_score(
                y, predict_fn(X_perm), average="weighted", zero_division=0
            )
            scores.append(baseline - perm_score)
        importances[col] = np.mean(scores)

    return np.maximum(importances, 0)


# ================================================================
# TensorFlow / Keras LSTM backend
# ================================================================
def _try_tensorflow_lstm(
    X_train_seq, X_test_seq, y_train_seq, y_test_seq,
    n_features: int, n_classes: int,
):
    """
    Attempt to build and train a Keras LSTM.
    Returns (model, y_pred) or raises ImportError.
    """
    import tensorflow as tf  # noqa: PLC0415
    from tensorflow import keras  # noqa: PLC0415

    tf.get_logger().setLevel("ERROR")

    inputs = keras.Input(shape=(WINDOW_SIZE, n_features))
    x = keras.layers.LSTM(64, return_sequences=True)(inputs)
    x = keras.layers.Dropout(0.2)(x)
    x = keras.layers.LSTM(32)(x)
    x = keras.layers.Dropout(0.2)(x)
    x = keras.layers.Dense(64, activation="relu")(x)
    outputs = keras.layers.Dense(n_classes, activation="softmax")(x)

    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(0.001),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    model.fit(
        X_train_seq, y_train_seq,
        epochs=30,
        batch_size=64,
        validation_split=0.1,
        verbose=0,
        callbacks=[
            keras.callbacks.EarlyStopping(
                patience=5, restore_best_weights=True, verbose=0
            )
        ],
    )

    y_pred = np.argmax(model.predict(X_test_seq, verbose=0), axis=1)
    return model, y_pred


# ================================================================
# Fallback: MLP with flattened temporal windows
# ================================================================
def _fallback_mlp(
    X_train_seq, X_test_seq, y_train_seq, y_test_seq,
):
    """
    Flatten sliding windows and use MLPClassifier as LSTM approximation.
    """
    from sklearn.neural_network import MLPClassifier  # noqa: PLC0415
    from sklearn.pipeline import Pipeline  # noqa: PLC0415

    X_tr_flat = X_train_seq.reshape(len(X_train_seq), -1)
    X_te_flat = X_test_seq.reshape(len(X_test_seq), -1)

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=(256, 128, 64),
            activation="relu",
            max_iter=300,
            early_stopping=True,
            random_state=42,
            verbose=False,
        )),
    ])
    pipe.fit(X_tr_flat, y_train_seq)
    y_pred = pipe.predict(X_te_flat)
    return pipe, y_pred, X_tr_flat, X_te_flat


# ================================================================
# Main run function
# ================================================================
def run(X_train, X_test, y_train, y_test, feature_names: list) -> ModelResult:
    """Full LSTM training + evaluation cycle."""
    print("  Training LSTM (time-series)...")

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_train)
    X_te_sc = scaler.transform(X_test)

    # Build sliding-window sequences
    X_tr_seq, y_tr_seq = build_sequences(X_tr_sc, y_train)
    X_te_seq, y_te_seq = build_sequences(X_te_sc, y_test)

    n_features = X_tr_sc.shape[1]
    n_classes = len(np.unique(y_train))
    tf_available = False
    model_label = "LSTM"

    try:
        print("  Trying TensorFlow/Keras backend...")
        t0 = time.time()
        keras_model, y_pred = _try_tensorflow_lstm(
            X_tr_seq, X_te_seq, y_tr_seq, y_te_seq,
            n_features, n_classes,
        )
        train_time = time.time() - t0
        tf_available = True

        # Permutation importance: collapse sequences to 2-D for simplicity
        X_te_2d = X_te_seq.reshape(len(X_te_seq), -1)

        def _keras_predict(X_flat):
            seq = X_flat.reshape(-1, WINDOW_SIZE, n_features)
            return np.argmax(keras_model.predict(seq, verbose=0), axis=1)

        print("  Computing permutation importance (Keras)...")
        importances = _permutation_importance_manual(
            _keras_predict,
            X_te_seq.reshape(len(X_te_seq), -1),
            y_te_seq,
        )
        # Map importance back to original features (mean across timesteps)
        importances = importances.reshape(WINDOW_SIZE, n_features).mean(axis=0)

        # 3-fold CV for candlestick
        print("  Running cross-validation (Keras LSTM)...")
        X_all_seq = np.vstack([X_tr_seq, X_te_seq])
        y_all_seq = np.concatenate([y_tr_seq, y_te_seq])
        skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
        cv_scores = []
        for fold, (tr_idx, val_idx) in enumerate(skf.split(X_all_seq, y_all_seq)):
            _, fold_pred = _try_tensorflow_lstm(
                X_all_seq[tr_idx], X_all_seq[val_idx],
                y_all_seq[tr_idx], y_all_seq[val_idx],
                n_features, n_classes,
            )
            cv_scores.append(f1_score(y_all_seq[val_idx], fold_pred,
                                      average="weighted", zero_division=0))
        cv_scores = np.array(cv_scores)

        # Save Keras model
        MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
        keras_model.save(str(MODEL_FILE) + ".keras")

    except ImportError:
        print("  TensorFlow not available — using sequential MLP fallback.")
        model_label = "LSTM (Sequential)"
        t0 = time.time()
        pipe, y_pred, X_tr_flat, X_te_flat = _fallback_mlp(
            X_tr_seq, X_te_seq, y_tr_seq, y_te_seq,
        )
        train_time = time.time() - t0
        y_pred_proba = pipe.predict_proba(X_te_flat)
        y_te_seq_used = y_te_seq

        # Permutation importance on flattened features
        print("  Computing permutation importance (fallback)...")
        perm = permutation_importance(
            pipe, X_te_flat, y_te_seq,
            n_repeats=8, scoring="f1_weighted",
            random_state=42, n_jobs=-1,
        )
        flat_imp = np.maximum(perm.importances_mean, 0)
        # Aggregate back to original feature dimension
        flat_imp = flat_imp.reshape(WINDOW_SIZE, n_features).mean(axis=0)
        importances = flat_imp

        # CV
        print("  Running cross-validation (fallback MLP)...")
        X_all_seq = np.vstack([X_tr_seq, X_te_seq])
        y_all_seq = np.concatenate([y_tr_seq, y_te_seq])
        X_all_flat = X_all_seq.reshape(len(X_all_seq), -1)
        from sklearn.model_selection import cross_val_score  # noqa: PLC0415
        from sklearn.neural_network import MLPClassifier  # noqa: PLC0415
        from sklearn.pipeline import Pipeline  # noqa: PLC0415
        cv_pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("mlp", MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=200,
                                  early_stopping=True, random_state=42)),
        ])
        cv_scores = cross_val_score(
            cv_pipe, X_all_flat, y_all_seq,
            cv=3, scoring="f1_weighted", n_jobs=-1,
        )
        y_te_seq = y_te_seq_used

        MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, str(MODEL_FILE) + "_fallback.pkl")

    # Metrics use the window-aligned test labels
    from sklearn.metrics import mean_squared_error, roc_auc_score  # noqa: PLC0415
    acc  = accuracy_score(y_te_seq, y_pred)
    pre  = precision_score(y_te_seq, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_te_seq, y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_te_seq, y_pred, average="weighted", zero_division=0)
    mae  = mean_absolute_error(y_te_seq, y_pred)
    rmse = float(np.sqrt(mean_squared_error(y_te_seq, y_pred)))
    mape = float(np.mean(np.abs(y_te_seq - y_pred) / (np.abs(y_te_seq) + 1)) * 100)
    cm   = confusion_matrix(y_te_seq, y_pred)
    try:
        roc_auc = float(
            roc_auc_score(y_te_seq, y_pred_proba,
                          multi_class="ovr", average="weighted")
        )
    except Exception:
        roc_auc = 0.0
    report_text = classification_report(
        y_te_seq, y_pred, target_names=TARGET_NAMES, zero_division=0
    )

    result = ModelResult(
        name=model_label,
        accuracy=acc,
        precision=pre,
        recall=rec,
        f1=f1,
        mae=mae,
        rmse=rmse,
        mape=mape,
        roc_auc=roc_auc,
        training_time_s=train_time,
        confusion_mat=cm,
        feature_names=list(feature_names),
        feature_importances=importances,
        cv_scores=cv_scores,
        report_text=report_text,
    )

    plot_confusion_matrix(result)
    plot_feature_importance(result)
    save_metrics_report(result)

    return result
