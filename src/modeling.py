"""Model builders, training helpers, and domain-robust ensemble inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
import tensorflow as tf
from tensorflow.keras import Input, Model, callbacks, layers, regularizers
from xgboost import XGBClassifier

from src.features import SWARA_FEAT_DIM, SWARA_SEQ_LEN, YAMNET_DIM, YAMNET_SEQ_LEN


def _build_balanced_preprocessor(yamnet_dim: int = YAMNET_DIM, mus_dim: int = SWARA_FEAT_DIM) -> ColumnTransformer:
    """Compress YAMNet (2048->64) so it balances cleanly with 338-D tonic-invariant swara features."""
    ym_pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=64, random_state=42)),
            ("post_scaler", StandardScaler()),
        ]
    )
    mus_pipe = Pipeline([("scaler", StandardScaler())])
    return ColumnTransformer(
        transformers=[
            ("yamnet", ym_pipe, list(range(yamnet_dim))),
            ("swara", mus_pipe, list(range(yamnet_dim, yamnet_dim + mus_dim))),
        ],
        transformer_weights={"yamnet": 0.45, "swara": 1.0},
    )


def build_cnn_lstm_model(
    num_classes: int,
    swara_seq_len: int = SWARA_SEQ_LEN,
    swara_seq_dim: int = 30,
    ym_seq_len: int = YAMNET_SEQ_LEN,
    ym_seq_dim: int = 1024,
    mus_dim: int = SWARA_FEAT_DIM,
) -> Model:
    """Hybrid CNN-LSTM centered on tonic-aligned swara sequences + regularized YAMNet context."""
    sw_seq_in = Input(shape=(swara_seq_len, swara_seq_dim), name="swara_sequence")
    s = layers.LayerNormalization()(sw_seq_in)
    s = layers.Conv1D(64, kernel_size=3, padding="same", activation="relu")(s)
    s = layers.BatchNormalization()(s)
    s = layers.Conv1D(96, kernel_size=3, padding="same", activation="relu")(s)
    s = layers.MaxPooling1D(pool_size=2)(s)
    s = layers.Dropout(0.25)(s)
    s = layers.LSTM(80, dropout=0.25)(s)

    mus_in = Input(shape=(mus_dim,), name="musical_features")
    m = layers.GaussianNoise(0.05)(mus_in)
    m = layers.Dense(128, activation="relu", kernel_regularizer=regularizers.l2(1e-3))(m)
    m = layers.BatchNormalization()(m)
    m = layers.Dropout(0.3)(m)

    ym_seq_in = Input(shape=(ym_seq_len, ym_seq_dim), name="yamnet_sequence")
    y = layers.LayerNormalization()(ym_seq_in)
    y = layers.SpatialDropout1D(0.45)(y)
    y = layers.Conv1D(64, kernel_size=3, padding="same", activation="relu")(y)
    y = layers.GlobalAveragePooling1D()(y)
    y = layers.Dropout(0.45)(y)
    y = layers.Dense(32, activation="relu", kernel_regularizer=regularizers.l2(2e-3))(y)

    merged = layers.Concatenate()([s, m, y])
    merged = layers.Dense(96, activation="relu", kernel_regularizer=regularizers.l2(1e-3))(merged)
    merged = layers.Dropout(0.3)(merged)
    out = layers.Dense(num_classes, activation="softmax")(merged)

    model = Model(inputs=[sw_seq_in, mus_in, ym_seq_in], outputs=out, name="Hybrid_CNN_LSTM")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=8e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_bilstm_model(
    num_classes: int,
    swara_seq_len: int = SWARA_SEQ_LEN,
    swara_seq_dim: int = 30,
    ym_seq_len: int = YAMNET_SEQ_LEN,
    ym_seq_dim: int = 1024,
    mus_dim: int = SWARA_FEAT_DIM,
) -> Model:
    """Bidirectional LSTM over tonic-aligned swara phrases fused with grammar stats."""
    sw_seq_in = Input(shape=(swara_seq_len, swara_seq_dim), name="swara_sequence")
    s = layers.LayerNormalization()(sw_seq_in)
    s = layers.SpatialDropout1D(0.2)(s)
    s = layers.Bidirectional(layers.LSTM(64, return_sequences=False, dropout=0.25))(s)

    mus_in = Input(shape=(mus_dim,), name="musical_features")
    m = layers.GaussianNoise(0.05)(mus_in)
    m = layers.Dense(96, activation="relu", kernel_regularizer=regularizers.l2(1e-3))(m)
    m = layers.BatchNormalization()(m)
    m = layers.Dropout(0.25)(m)

    ym_seq_in = Input(shape=(ym_seq_len, ym_seq_dim), name="yamnet_sequence")
    y = layers.LayerNormalization()(ym_seq_in)
    y = layers.SpatialDropout1D(0.5)(y)
    y = layers.GlobalAveragePooling1D()(y)
    y = layers.Dense(24, activation="relu", kernel_regularizer=regularizers.l2(2e-3))(y)

    merged = layers.Concatenate()([s, m, y])
    merged = layers.Dense(80, activation="relu", kernel_regularizer=regularizers.l2(1e-3))(merged)
    merged = layers.Dropout(0.25)(merged)
    out = layers.Dense(num_classes, activation="softmax")(merged)

    model = Model(inputs=[sw_seq_in, mus_in, ym_seq_in], outputs=out, name="BiLSTM_Fusion")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=8e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_svm_pipeline(yamnet_dim: int = YAMNET_DIM, mus_dim: int = SWARA_FEAT_DIM) -> Pipeline:
    """Create a balanced, calibrated RBF SVM classifier."""
    base_svc = SVC(C=3.0, kernel="rbf", gamma="scale", class_weight="balanced", random_state=42)
    return Pipeline(
        [
            ("prep", _build_balanced_preprocessor(yamnet_dim=yamnet_dim, mus_dim=mus_dim)),
            ("svc", CalibratedClassifierCV(base_svc, cv=3, ensemble=False)),
        ]
    )


def build_xgb_pipeline(yamnet_dim: int = YAMNET_DIM, mus_dim: int = SWARA_FEAT_DIM) -> Pipeline:
    """Create a balanced XGBoost multi-class classifier."""
    return Pipeline(
        [
            ("prep", _build_balanced_preprocessor(yamnet_dim=yamnet_dim, mus_dim=mus_dim)),
            (
                "xgb",
                XGBClassifier(
                    n_estimators=240,
                    max_depth=4,
                    learning_rate=0.06,
                    subsample=0.85,
                    colsample_bytree=0.5,
                    reg_lambda=2.5,
                    eval_metric="mlogloss",
                    random_state=42,
                    n_jobs=4,
                ),
            ),
        ]
    )


def fit_keras_classifier(
    model: Model,
    sw_seq_train: np.ndarray,
    mus_train: np.ndarray,
    ym_seq_train: np.ndarray,
    y_train: np.ndarray,
    sw_seq_val: np.ndarray | None = None,
    mus_val: np.ndarray | None = None,
    ym_seq_val: np.ndarray | None = None,
    y_val: np.ndarray | None = None,
    epochs: int = 35,
    batch_size: int = 32,
) -> None:
    """Fit a 3-input Keras model with early stopping and LR scheduling."""
    monitor = "val_loss" if sw_seq_val is not None else "loss"
    cb_list = [
        callbacks.ReduceLROnPlateau(
            monitor=monitor, factor=0.5, patience=4, min_lr=1e-5, verbose=0
        ),
        callbacks.EarlyStopping(
            monitor=monitor, patience=7, restore_best_weights=True, verbose=0
        ),
    ]

    val_data = (
        ([sw_seq_val, mus_val, ym_seq_val], y_val) if sw_seq_val is not None else None
    )
    model.fit(
        [sw_seq_train, mus_train, ym_seq_train],
        y_train,
        validation_data=val_data,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=cb_list,
        verbose=0,
    )


def aggregate_track_probabilities(
    window_probs: np.ndarray,
    track_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Average window-level probabilities into one prediction vector per track."""
    unique_tracks = np.unique(track_ids)
    track_probs = np.zeros((len(unique_tracks), window_probs.shape[1]), dtype=np.float32)
    for idx, tid in enumerate(unique_tracks):
        mask = track_ids == tid
        track_probs[idx] = np.mean(window_probs[mask], axis=0)
    return unique_tracks, track_probs


def compute_ensemble_probs(
    probs_by_model: dict[str, np.ndarray],
    weights: dict[str, float] | None = None,
) -> np.ndarray:
    """Compute weighted soft-voting ensemble probabilities across models."""
    if not weights:
        weights = {name: 1.0 for name in probs_by_model}
    total_w = 0.0
    blended = None
    for name, probs in probs_by_model.items():
        w = float(weights.get(name, 1.0))
        blended = w * probs if blended is None else blended + w * probs
        total_w += w
    return blended / max(total_w, 1e-8)


def save_artifacts(
    output_dir: Path,
    label_encoder: LabelEncoder,
    mus_scaler: StandardScaler,
    svm_model: Pipeline,
    xgb_model: Pipeline,
    cnn_lstm_model: Model,
    bilstm_model: Model,
    metrics: dict[str, Any],
) -> None:
    """Persist trained models, scalers, label encoder, and evaluation summary."""
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(label_encoder, output_dir / "label_encoder.joblib")
    joblib.dump(mus_scaler, output_dir / "mus_scaler.joblib")
    joblib.dump(svm_model, output_dir / "svm_pipeline.joblib")
    joblib.dump(xgb_model, output_dir / "xgb_pipeline.joblib")
    cnn_lstm_model.save(output_dir / "cnn_lstm.keras")
    bilstm_model.save(output_dir / "bilstm.keras")
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)


def evaluate_predictions(
    y_true: np.ndarray,
    probs_by_model: dict[str, np.ndarray],
    class_names: list[str],
) -> dict[str, Any]:
    """Compute track-level accuracy, classification report, and confusion matrix."""
    model_accuracies = {
        name: round(float(accuracy_score(y_true, np.argmax(probs, axis=1))), 4)
        for name, probs in probs_by_model.items()
    }
    ensemble_probs = compute_ensemble_probs(probs_by_model)
    ens_preds = np.argmax(ensemble_probs, axis=1)
    ens_acc = round(float(accuracy_score(y_true, ens_preds)), 4)

    report = classification_report(
        y_true,
        ens_preds,
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )
    cm = confusion_matrix(y_true, ens_preds).tolist()

    return {
        "model_accuracies": model_accuracies,
        "ensemble_accuracy": ens_acc,
        "classification_report": report,
        "confusion_matrix": cm,
        "classes": class_names,
    }
