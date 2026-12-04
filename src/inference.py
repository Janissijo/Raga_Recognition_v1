"""Inference helpers for the Raga Recognition Streamlit app."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import tensorflow as tf

from src.features import YAMNET_DIM, extract_track_windows
from src.modeling import compute_ensemble_probs


def load_saved_bundle(artifacts_dir: Path) -> dict[str, Any]:
    """Load pre-trained models, scalers, label encoder, and CV metrics from disk."""
    label_encoder = joblib.load(artifacts_dir / "label_encoder.joblib")
    mus_scaler = joblib.load(artifacts_dir / "mus_scaler.joblib")
    svm_model = joblib.load(artifacts_dir / "svm_pipeline.joblib")
    xgb_model = joblib.load(artifacts_dir / "xgb_pipeline.joblib")
    cnn_lstm = tf.keras.models.load_model(artifacts_dir / "cnn_lstm.keras")
    bilstm = tf.keras.models.load_model(artifacts_dir / "bilstm.keras")

    with open(artifacts_dir / "metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)

    return {
        "label_encoder": label_encoder,
        "mus_scaler": mus_scaler,
        "svm": svm_model,
        "xgb": xgb_model,
        "cnn_lstm": cnn_lstm,
        "bilstm": bilstm,
        "metrics": metrics,
    }


def predict_audio_clip(
    audio_source: str | Path | Any,
    yamnet_model: Any,
    bundle: dict[str, Any],
    max_windows: int = 8,
    confidence_threshold: float = 0.35,
) -> dict[str, Any]:
    """Run windowed inference across all 4 models and compute soft-voting ensemble."""
    extracted = extract_track_windows(audio_source, yamnet_model, max_windows=max_windows)
    x_tab = extracted["tabular"]
    x_ym_seq = extracted["yamnet_sequence"]
    x_sw_seq = extracted["swara_sequence"]
    x_mus = bundle["mus_scaler"].transform(x_tab[:, YAMNET_DIM:])

    svm_win_probs = bundle["svm"].predict_proba(x_tab)
    xgb_win_probs = bundle["xgb"].predict_proba(x_tab)
    cnn_win_probs = bundle["cnn_lstm"].predict([x_sw_seq, x_mus, x_ym_seq], verbose=0)
    bilstm_win_probs = bundle["bilstm"].predict([x_sw_seq, x_mus, x_ym_seq], verbose=0)

    track_probs = {
        "SVM": np.mean(svm_win_probs, axis=0),
        "XGBoost": np.mean(xgb_win_probs, axis=0),
        "CNN-LSTM": np.mean(cnn_win_probs, axis=0),
        "BiLSTM": np.mean(bilstm_win_probs, axis=0),
    }

    ensemble_probs = compute_ensemble_probs(track_probs)
    classes = list(bundle["label_encoder"].classes_)

    top_idx = int(np.argmax(ensemble_probs))
    top_raga = classes[top_idx]
    top_conf = float(ensemble_probs[top_idx])

    sorted_indices = np.argsort(ensemble_probs)[::-1]
    top_k = [
        {
            "raga": classes[int(i)],
            "probability": float(ensemble_probs[int(i)]),
        }
        for i in sorted_indices[:5]
    ]

    model_predictions = {}
    for model_name, probs in track_probs.items():
        idx = int(np.argmax(probs))
        model_predictions[model_name] = {
            "raga": classes[idx],
            "confidence": float(probs[idx]),
            "probs": probs,
        }

    win_ens = (svm_win_probs + xgb_win_probs + cnn_win_probs + bilstm_win_probs) / 4.0
    window_timeline = []
    for w_idx in range(win_ens.shape[0]):
        best_i = int(np.argmax(win_ens[w_idx]))
        window_timeline.append(
            {
                "window": f"Seg {w_idx + 1}",
                "predicted_raga": classes[best_i],
                "confidence": float(win_ens[w_idx, best_i]),
            }
        )

    return {
        "ensemble_raga": top_raga,
        "ensemble_confidence": top_conf,
        "is_uncertain": top_conf < confidence_threshold,
        "ensemble_probs": ensemble_probs,
        "classes": classes,
        "top_k": top_k,
        "model_predictions": model_predictions,
        "window_timeline": window_timeline,
        "duration_sec": extracted["duration_sec"],
        "num_windows": extracted["num_windows"],
        "tonic_profile": extracted["tonic_profile"],
    }
