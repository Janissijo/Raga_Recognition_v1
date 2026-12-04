"""Offline training, 5-fold track-level CV, and domain-shift stress evaluation."""

from __future__ import annotations

import argparse
from pathlib import Path
import time
from typing import Any

import librosa
import numpy as np
from scipy.signal import butter, sosfilt
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler
import tensorflow as tf

from src.features import (
    SAMPLE_RATE,
    SWARA_FEAT_DIM,
    SWARA_SEQ_LEN,
    YAMNET_DIM,
    YAMNET_SEQ_LEN,
    augment_waveform,
    extract_window_features,
    load_and_normalize_audio,
    load_yamnet_model,
    slice_audio_windows,
)
from src.modeling import (
    aggregate_track_probabilities,
    build_bilstm_model,
    build_cnn_lstm_model,
    build_svm_pipeline,
    build_xgb_pipeline,
    compute_ensemble_probs,
    evaluate_predictions,
    fit_keras_classifier,
    save_artifacts,
)

DEFAULT_DATASET_DIR = Path(r"D:\FINAL_RAGA\FINAL_RAGA\DATASET")
DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts"
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".ogg"}


def collect_tracks(dataset_dir: Path) -> list[tuple[Path, str]]:
    """Collect (audio_path, raga_label) pairs, skipping nested DATASET copies."""
    tracks: list[tuple[Path, str]] = []
    for sub in sorted(dataset_dir.iterdir()):
        if not sub.is_dir() or sub.name.upper() == "DATASET":
            continue
        files = sorted(
            f for f in sub.iterdir() if f.is_file() and f.suffix.lower() in AUDIO_EXTS
        )
        for f in files:
            tracks.append((f, sub.name))
    return tracks


def _stress_shift_waveform(waveform: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Apply unseen-performer perturbation (+/-3.5..4.5 semitones, bandpass EQ, noise)."""
    shift = float(rng.choice([-4.5, -3.5, 3.5, 4.5]))
    y = librosa.effects.pitch_shift(waveform, sr=SAMPLE_RATE, n_steps=shift)
    low = float(rng.uniform(180.0, 420.0))
    high = float(rng.uniform(3600.0, 6000.0))
    sos = butter(4, [low, high], btype="bandpass", fs=SAMPLE_RATE, output="sos")
    y = sosfilt(sos, y).astype(np.float32)
    y = y + rng.normal(0.0, 0.01, size=y.shape).astype(np.float32)
    peak = float(np.max(np.abs(y)))
    return (y / peak).astype(np.float32) if peak > 1e-6 else y


def extract_dataset_arrays(
    tracks: list[tuple[Path, str]],
    max_windows: int = 6,
    aug_copies: int = 2,
    seed: int = 42,
) -> dict[str, Any]:
    """Extract clean, multi-condition augmented, and stress-shifted arrays keyed by track ID."""
    yamnet = load_yamnet_model()
    rng = np.random.default_rng(seed)
    stress_rng = np.random.default_rng(seed + 999)

    tab_clean, ym_clean, sw_clean, tid_clean, y_clean = [], [], [], [], []
    tab_aug, ym_aug, sw_aug, tid_aug, y_aug = [], [], [], [], []
    tab_stress, ym_stress, sw_stress = [], [], []
    tonic_profiles = []
    track_labels = []

    t0 = time.time()
    for tid, (path, label) in enumerate(tracks):
        waveform = load_and_normalize_audio(path, sr=SAMPLE_RATE)
        windows = slice_audio_windows(waveform, max_windows=max_windows)
        track_tonics = []

        for win in windows:
            tab, ym_seq, sw_seq, tonic = extract_window_features(yamnet, win)
            tab_clean.append(tab)
            ym_clean.append(ym_seq)
            sw_clean.append(sw_seq)
            tid_clean.append(tid)
            y_clean.append(label)
            track_tonics.append(tonic)

            st_win = _stress_shift_waveform(win, stress_rng)
            s_tab, s_ym, s_sw, _ = extract_window_features(yamnet, st_win)
            tab_stress.append(s_tab)
            ym_stress.append(s_ym)
            sw_stress.append(s_sw)

            for _ in range(aug_copies):
                aug_win = augment_waveform(win, rng=rng, sr=SAMPLE_RATE)
                a_tab, a_ym, a_sw, _ = extract_window_features(yamnet, aug_win)
                tab_aug.append(a_tab)
                ym_aug.append(a_ym)
                sw_aug.append(a_sw)
                tid_aug.append(tid)
                y_aug.append(label)

        tonic_profiles.append(np.mean(track_tonics, axis=0))
        track_labels.append(label)

        if (tid + 1) % 20 == 0 or (tid + 1) == len(tracks):
            print(f"Processed {tid + 1}/{len(tracks)} tracks ({time.time() - t0:.1f}s)", flush=True)

    return {
        "tab_clean": np.stack(tab_clean, axis=0),
        "ym_clean": np.stack(ym_clean, axis=0),
        "sw_clean": np.stack(sw_clean, axis=0),
        "tid_clean": np.array(tid_clean, dtype=np.int32),
        "y_clean": np.array(y_clean),
        "tab_stress": np.stack(tab_stress, axis=0),
        "ym_stress": np.stack(ym_stress, axis=0),
        "sw_stress": np.stack(sw_stress, axis=0),
        "tab_aug": (
            np.stack(tab_aug, axis=0)
            if tab_aug
            else np.empty((0, YAMNET_DIM + SWARA_FEAT_DIM), dtype=np.float32)
        ),
        "ym_aug": (
            np.stack(ym_aug, axis=0)
            if ym_aug
            else np.empty((0, YAMNET_SEQ_LEN, 1024), dtype=np.float32)
        ),
        "sw_aug": (
            np.stack(sw_aug, axis=0)
            if sw_aug
            else np.empty((0, SWARA_SEQ_LEN, 30), dtype=np.float32)
        ),
        "tid_aug": np.array(tid_aug, dtype=np.int32),
        "y_aug": np.array(y_aug),
        "tonic_profiles": np.stack(tonic_profiles, axis=0),
        "track_labels": np.array(track_labels),
    }


def run_cv_and_train(
    dataset_dir: Path,
    artifacts_dir: Path,
    cache_path: Path | None = None,
    n_splits: int = 5,
) -> None:
    """Run 5-fold CV (clean + unseen domain-shifted stress test) and save final ensemble."""
    tf.keras.utils.set_random_seed(42)

    tracks = collect_tracks(dataset_dir)
    if not tracks:
        raise RuntimeError(f"No audio files found under {dataset_dir}")
    print(f"Found {len(tracks)} tracks across {len({lbl for _, lbl in tracks})} ragas.", flush=True)

    if cache_path and cache_path.exists():
        print(f"Loading cached features from {cache_path}...", flush=True)
        loaded = np.load(cache_path, allow_pickle=False)
        data = {k: loaded[k] for k in loaded.files}
    else:
        data = extract_dataset_arrays(tracks, max_windows=6, aug_copies=2)
        if cache_path:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(cache_path, **data)
            print(f"Saved feature cache to {cache_path}", flush=True)

    le = LabelEncoder()
    track_y = le.fit_transform(data["track_labels"])
    class_names = list(le.classes_)
    num_classes = len(class_names)

    y_clean_enc = le.transform(data["y_clean"])
    y_aug_enc = le.transform(data["y_aug"]) if len(data["y_aug"]) else np.array([], dtype=np.int32)

    tab_clean, ym_clean, sw_clean = data["tab_clean"], data["ym_clean"], data["sw_clean"]
    tab_stress, ym_stress, sw_stress = data["tab_stress"], data["ym_stress"], data["sw_stress"]
    tab_aug, ym_aug, sw_aug = data["tab_aug"], data["ym_aug"], data["sw_aug"]
    tid_clean, tid_aug = data["tid_clean"], data["tid_aug"]

    mus_dim = tab_clean.shape[1] - YAMNET_DIM
    n_tracks = len(tracks)

    oof_clean = {
        m: np.zeros((n_tracks, num_classes), dtype=np.float32)
        for m in ["SVM", "XGBoost", "CNN-LSTM", "BiLSTM"]
    }
    oof_stress = {
        m: np.zeros((n_tracks, num_classes), dtype=np.float32)
        for m in ["SVM", "XGBoost", "CNN-LSTM", "BiLSTM"]
    }

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    for fold, (tr_tracks, va_tracks) in enumerate(skf.split(np.arange(n_tracks), track_y), start=1):
        print(f"\n--- Fold {fold}/{n_splits} ---", flush=True)
        tr_mask_c = np.isin(tid_clean, tr_tracks)
        va_mask = np.isin(tid_clean, va_tracks)
        tr_mask_a = np.isin(tid_aug, tr_tracks) if len(tid_aug) else np.zeros(0, dtype=bool)

        x_tab_tr = np.concatenate([tab_clean[tr_mask_c], tab_aug[tr_mask_a]], axis=0)
        x_ym_tr = np.concatenate([ym_clean[tr_mask_c], ym_aug[tr_mask_a]], axis=0)
        x_sw_tr = np.concatenate([sw_clean[tr_mask_c], sw_aug[tr_mask_a]], axis=0)
        y_tr = np.concatenate([y_clean_enc[tr_mask_c], y_aug_enc[tr_mask_a]], axis=0)

        perm = np.random.default_rng(42 + fold).permutation(len(y_tr))
        x_tab_tr, x_ym_tr, x_sw_tr, y_tr = x_tab_tr[perm], x_ym_tr[perm], x_sw_tr[perm], y_tr[perm]

        x_tab_va, x_ym_va, x_sw_va = tab_clean[va_mask], ym_clean[va_mask], sw_clean[va_mask]
        x_tab_st, x_ym_st, x_sw_st = tab_stress[va_mask], ym_stress[va_mask], sw_stress[va_mask]
        y_va = y_clean_enc[va_mask]
        va_tids = tid_clean[va_mask]

        mus_scaler = StandardScaler()
        x_mus_tr = mus_scaler.fit_transform(x_tab_tr[:, YAMNET_DIM:])
        x_mus_va = mus_scaler.transform(x_tab_va[:, YAMNET_DIM:])
        x_mus_st = mus_scaler.transform(x_tab_st[:, YAMNET_DIM:])

        svm = build_svm_pipeline(mus_dim=mus_dim)
        svm.fit(x_tab_tr, y_tr)
        _, oof_clean["SVM"][va_tracks] = aggregate_track_probabilities(svm.predict_proba(x_tab_va), va_tids)
        _, oof_stress["SVM"][va_tracks] = aggregate_track_probabilities(svm.predict_proba(x_tab_st), va_tids)

        xgb = build_xgb_pipeline(mus_dim=mus_dim)
        xgb.fit(x_tab_tr, y_tr)
        _, oof_clean["XGBoost"][va_tracks] = aggregate_track_probabilities(xgb.predict_proba(x_tab_va), va_tids)
        _, oof_stress["XGBoost"][va_tracks] = aggregate_track_probabilities(xgb.predict_proba(x_tab_st), va_tids)

        cnn_lstm = build_cnn_lstm_model(num_classes=num_classes, mus_dim=mus_dim)
        fit_keras_classifier(
            cnn_lstm, x_sw_tr, x_mus_tr, x_ym_tr, y_tr, x_sw_va, x_mus_va, x_ym_va, y_va, epochs=35
        )
        _, oof_clean["CNN-LSTM"][va_tracks] = aggregate_track_probabilities(
            cnn_lstm.predict([x_sw_va, x_mus_va, x_ym_va], verbose=0), va_tids
        )
        _, oof_stress["CNN-LSTM"][va_tracks] = aggregate_track_probabilities(
            cnn_lstm.predict([x_sw_st, x_mus_st, x_ym_st], verbose=0), va_tids
        )

        bilstm = build_bilstm_model(num_classes=num_classes, mus_dim=mus_dim)
        fit_keras_classifier(
            bilstm, x_sw_tr, x_mus_tr, x_ym_tr, y_tr, x_sw_va, x_mus_va, x_ym_va, y_va, epochs=35
        )
        ordered_va, oof_clean["BiLSTM"][va_tracks] = aggregate_track_probabilities(
            bilstm.predict([x_sw_va, x_mus_va, x_ym_va], verbose=0), va_tids
        )
        _, oof_stress["BiLSTM"][va_tracks] = aggregate_track_probabilities(
            bilstm.predict([x_sw_st, x_mus_st, x_ym_st], verbose=0), va_tids
        )

        fold_y = track_y[ordered_va]
        c_ens = compute_ensemble_probs({m: oof_clean[m][ordered_va] for m in oof_clean})
        s_ens = compute_ensemble_probs({m: oof_stress[m][ordered_va] for m in oof_stress})
        print(
            f"Fold {fold} Clean Ens={np.mean(np.argmax(c_ens, 1) == fold_y):.3f} | "
            f"Domain-Shifted Ens={np.mean(np.argmax(s_ens, 1) == fold_y):.3f} "
            f"(SVM={np.mean(np.argmax(oof_stress['SVM'][ordered_va], 1) == fold_y):.3f}, "
            f"XGB={np.mean(np.argmax(oof_stress['XGBoost'][ordered_va], 1) == fold_y):.3f}, "
            f"CNN-LSTM={np.mean(np.argmax(oof_stress['CNN-LSTM'][ordered_va], 1) == fold_y):.3f}, "
            f"BiLSTM={np.mean(np.argmax(oof_stress['BiLSTM'][ordered_va], 1) == fold_y):.3f})",
            flush=True,
        )

    metrics = evaluate_predictions(track_y, oof_clean, class_names)
    stress_metrics = evaluate_predictions(track_y, oof_stress, class_names)
    metrics["stress_test_accuracies"] = stress_metrics["model_accuracies"]
    metrics["stress_test_ensemble_accuracy"] = stress_metrics["ensemble_accuracy"]
    metrics["num_tracks"] = int(n_tracks)
    metrics["num_windows_clean"] = int(len(y_clean_enc))
    metrics["cv_folds"] = int(n_splits)

    metrics["raga_swara_profiles"] = {
        cls_name: [
            round(float(v), 4)
            for v in np.mean(data["tonic_profiles"][track_y == cls_idx], axis=0)
        ]
        for cls_idx, cls_name in enumerate(class_names)
    }

    print("\n=== 5-Fold Clean OOF Results ===", flush=True)
    for name, acc in metrics["model_accuracies"].items():
        print(f"  {name:10s}: {acc:.4f}", flush=True)
    print(f"  {'Ensemble':10s}: {metrics['ensemble_accuracy']:.4f}", flush=True)

    print("\n=== 5-Fold Unseen Domain-Shifted Stress Results (+/-3.5..4.5 semitones + EQ + noise) ===", flush=True)
    for name, acc in metrics["stress_test_accuracies"].items():
        print(f"  {name:10s}: {acc:.4f}", flush=True)
    print(f"  {'Ensemble':10s}: {metrics['stress_test_ensemble_accuracy']:.4f}", flush=True)

    print("\nTraining final production ensemble on full dataset...", flush=True)
    all_tab = np.concatenate([tab_clean, tab_aug], axis=0)
    all_y = np.concatenate([y_clean_enc, y_aug_enc], axis=0)
    perm_all = np.random.default_rng(123).permutation(len(all_y))
    all_tab, all_y = all_tab[perm_all], all_y[perm_all]

    final_mus_scaler = StandardScaler()
    final_mus_scaler.fit(all_tab[:, YAMNET_DIM:])

    final_svm = build_svm_pipeline(mus_dim=mus_dim)
    final_svm.fit(all_tab, all_y)

    final_xgb = build_xgb_pipeline(mus_dim=mus_dim)
    final_xgb.fit(all_tab, all_y)

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.1, random_state=42)
    es_tr_tids, es_va_tids = next(sss.split(np.arange(n_tracks), track_y))
    es_tr_c = np.isin(tid_clean, es_tr_tids)
    es_va_c = np.isin(tid_clean, es_va_tids)
    es_tr_a = np.isin(tid_aug, es_tr_tids)

    es_sw_tr = np.concatenate([sw_clean[es_tr_c], sw_aug[es_tr_a]], axis=0)
    es_ym_tr = np.concatenate([ym_clean[es_tr_c], ym_aug[es_tr_a]], axis=0)
    es_mus_tr = final_mus_scaler.transform(
        np.concatenate([tab_clean[es_tr_c], tab_aug[es_tr_a]], axis=0)[:, YAMNET_DIM:]
    )
    es_y_tr = np.concatenate([y_clean_enc[es_tr_c], y_aug_enc[es_tr_a]], axis=0)

    es_sw_va = sw_clean[es_va_c]
    es_ym_va = ym_clean[es_va_c]
    es_mus_va = final_mus_scaler.transform(tab_clean[es_va_c][:, YAMNET_DIM:])
    es_y_va = y_clean_enc[es_va_c]

    final_cnn_lstm = build_cnn_lstm_model(num_classes=num_classes, mus_dim=mus_dim)
    fit_keras_classifier(
        final_cnn_lstm, es_sw_tr, es_mus_tr, es_ym_tr, es_y_tr, es_sw_va, es_mus_va, es_ym_va, es_y_va, epochs=35
    )

    final_bilstm = build_bilstm_model(num_classes=num_classes, mus_dim=mus_dim)
    fit_keras_classifier(
        final_bilstm, es_sw_tr, es_mus_tr, es_ym_tr, es_y_tr, es_sw_va, es_mus_va, es_ym_va, es_y_va, epochs=35
    )

    save_artifacts(
        output_dir=artifacts_dir,
        label_encoder=le,
        mus_scaler=final_mus_scaler,
        svm_model=final_svm,
        xgb_model=final_xgb,
        cnn_lstm_model=final_cnn_lstm,
        bilstm_model=final_bilstm,
        metrics=metrics,
    )
    print(f"Saved improved artifacts to {artifacts_dir}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and evaluate domain-robust Raga Recognition models.")
    parser.add_argument("--dataset-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ARTIFACTS_DIR)
    parser.add_argument(
        "--cache",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR / "feature_cache_v2.npz",
    )
    args = parser.parse_args()
    run_cv_and_train(args.dataset_dir, args.artifacts_dir, cache_path=args.cache)
