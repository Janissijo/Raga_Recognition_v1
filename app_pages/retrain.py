"""Optional custom ZIP dataset training page."""

from __future__ import annotations

import tempfile
import zipfile
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler
import streamlit as st

from src.app_state import get_yamnet
from src.features import (
    SAMPLE_RATE,
    YAMNET_DIM,
    augment_waveform,
    extract_window_features,
    load_and_normalize_audio,
    slice_audio_windows,
)
from src.modeling import (
    aggregate_track_probabilities,
    build_bilstm_model,
    build_cnn_lstm_model,
    build_svm_pipeline,
    build_xgb_pipeline,
    evaluate_predictions,
    fit_keras_classifier,
)

AUDIO_EXTS = {".wav", ".mp3", ".ogg", ".flac"}

st.title("Custom dataset training", anchor=False)
st.caption(
    "Train a fresh 4-model ensemble in your browser session from a ZIP archive of raga folders "
    "(for example, `my_dataset/Yaman/*.wav`, `my_dataset/Bhairavi/*.wav`)."
)


def _resolve_dataset_root(extract_dir: Path) -> Path:
    """Unwrap a single top-level directory inside an extracted ZIP if needed."""
    entries = [p for p in extract_dir.iterdir() if not p.name.startswith("__MACOSX")]
    if len(entries) == 1 and entries[0].is_dir():
        inner = [p for p in entries[0].iterdir() if p.is_dir()]
        has_audio_inside = any(
            f.suffix.lower() in AUDIO_EXTS for d in inner for f in d.iterdir() if f.is_file()
        )
        if has_audio_inside:
            return entries[0]
    return extract_dir


def _safe_extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Safely extract a ZIP file, preventing path traversal outside dest_dir."""
    dest_resolved = dest_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.infolist():
            target = (dest_resolved / member.filename).resolve()
            if not str(target).startswith(str(dest_resolved)):
                raise ValueError(f"Unsafe path in ZIP archive: {member.filename}")
        zf.extractall(dest_resolved)


with st.form("custom_train_form"):
    zip_upload = st.file_uploader(
        "Upload raga dataset archive (.zip)",
        type=["zip"],
        key="custom_dataset_zip",
    )
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        max_windows = st.slider(
            "Max 10s windows per track",
            min_value=2,
            max_value=8,
            value=4,
            key="retrain_max_windows",
        )
    with col_b:
        epochs = st.slider(
            "Neural network epochs",
            min_value=10,
            max_value=40,
            value=20,
            step=5,
            key="retrain_epochs",
        )
    with col_c:
        use_aug = st.toggle(
            "Pitch & EQ augmentation",
            value=True,
            key="retrain_use_aug",
            help="Generates pitch-shifted and EQ-filtered training copies to reduce artist/mic overfitting.",
        )
    submitted = st.form_submit_button(
        "Extract features and train models",
        type="primary",
        icon=":material/play_arrow:",
    )

if submitted:
    if zip_upload is None:
        st.error(
            "Please upload a `.zip` file containing one subfolder per raga class.",
            title="No archive selected",
            icon=":material/error:",
        )
        st.stop()

    with st.status("Training custom raga recognition ensemble...", expanded=True) as status:
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            tmp_dir = Path(tmp_dir_str)
            zip_file = tmp_dir / "dataset.zip"
            zip_file.write_bytes(zip_upload.getvalue())

            extract_dir = tmp_dir / "extracted"
            extract_dir.mkdir(parents=True, exist_ok=True)
            _safe_extract_zip(zip_file, extract_dir)
            root_dir = _resolve_dataset_root(extract_dir)

            tracks: list[tuple[Path, str]] = []
            for sub in sorted(root_dir.iterdir()):
                if not sub.is_dir() or sub.name.startswith("."):
                    continue
                for f in sorted(sub.iterdir()):
                    if f.is_file() and f.suffix.lower() in AUDIO_EXTS:
                        tracks.append((f, sub.name))

            unique_classes = sorted({lbl for _, lbl in tracks})
            if len(unique_classes) < 2 or len(tracks) < 10:
                status.update(label="Dataset validation failed", state="error")
                st.error(
                    "Need at least 2 raga folders and 10 audio files to train and split cleanly.",
                    title="Insufficient dataset",
                )
                st.stop()

            st.write(f"Found {len(tracks)} recordings across {len(unique_classes)} ragas.")
            yamnet = get_yamnet()
            rng = np.random.default_rng(42)

            tab_c, ym_c, sw_c, tid_c, lbl_c = [], [], [], [], []
            tab_a, ym_a, sw_a, tid_a, lbl_a = [], [], [], [], []
            tonics, track_labels = [], []

            prog = st.progress(0, text="Extracting YAMNet and tonic-invariant swara features...")
            for tid, (path, label) in enumerate(tracks):
                waveform = load_and_normalize_audio(path, sr=SAMPLE_RATE)
                windows = slice_audio_windows(waveform, max_windows=max_windows)
                win_tonics = []
                for win in windows:
                    tab, ym_seq, sw_seq, tonic = extract_window_features(yamnet, win)
                    tab_c.append(tab)
                    ym_c.append(ym_seq)
                    sw_c.append(sw_seq)
                    tid_c.append(tid)
                    lbl_c.append(label)
                    win_tonics.append(tonic)

                    if use_aug:
                        aug_win = augment_waveform(win, rng=rng, sr=SAMPLE_RATE)
                        a_tab, a_ym, a_sw, _ = extract_window_features(yamnet, aug_win)
                        tab_a.append(a_tab)
                        ym_a.append(a_ym)
                        sw_a.append(a_sw)
                        tid_a.append(tid)
                        lbl_a.append(label)

                tonics.append(np.mean(win_tonics, axis=0))
                track_labels.append(label)
                prog.progress((tid + 1) / len(tracks), text=f"Processed {tid + 1}/{len(tracks)} clips")

            le = LabelEncoder()
            track_y = le.fit_transform(track_labels)
            y_win_c = le.transform(lbl_c)
            tab_arr = np.stack(tab_c, axis=0)
            ym_arr = np.stack(ym_c, axis=0)
            sw_arr = np.stack(sw_c, axis=0)
            tid_arr = np.array(tid_c, dtype=np.int32)
            tonic_arr = np.stack(tonics, axis=0)
            class_names = list(le.classes_)

            sss = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
            tr_tids, va_tids = next(sss.split(np.arange(len(tracks)), track_y))
            tr_mask_c = np.isin(tid_arr, tr_tids)
            va_mask = np.isin(tid_arr, va_tids)

            if use_aug and tab_a:
                tid_a_arr = np.array(tid_a, dtype=np.int32)
                tr_mask_a = np.isin(tid_a_arr, tr_tids)
                x_tab_tr = np.concatenate([tab_arr[tr_mask_c], np.stack(tab_a)[tr_mask_a]], axis=0)
                x_ym_tr = np.concatenate([ym_arr[tr_mask_c], np.stack(ym_a)[tr_mask_a]], axis=0)
                x_sw_tr = np.concatenate([sw_arr[tr_mask_c], np.stack(sw_a)[tr_mask_a]], axis=0)
                y_tr = np.concatenate([y_win_c[tr_mask_c], le.transform(lbl_a)[tr_mask_a]], axis=0)
            else:
                x_tab_tr, x_ym_tr, x_sw_tr, y_tr = (
                    tab_arr[tr_mask_c],
                    ym_arr[tr_mask_c],
                    sw_arr[tr_mask_c],
                    y_win_c[tr_mask_c],
                )

            mus_scaler = StandardScaler()
            x_mus_tr = mus_scaler.fit_transform(x_tab_tr[:, YAMNET_DIM:])
            x_mus_va = mus_scaler.transform(tab_arr[va_mask, YAMNET_DIM:])
            mus_dim = tab_arr.shape[1] - YAMNET_DIM

            st.write("Training SVM, XGBoost, Hybrid CNN-LSTM, and BiLSTM...")
            svm_model = build_svm_pipeline(mus_dim=mus_dim)
            svm_model.fit(x_tab_tr, y_tr)

            xgb_model = build_xgb_pipeline(mus_dim=mus_dim)
            xgb_model.fit(x_tab_tr, y_tr)

            cnn_lstm = build_cnn_lstm_model(num_classes=len(class_names), mus_dim=mus_dim)
            fit_keras_classifier(
                cnn_lstm,
                x_sw_tr,
                x_mus_tr,
                x_ym_tr,
                y_tr,
                sw_arr[va_mask],
                x_mus_va,
                ym_arr[va_mask],
                y_win_c[va_mask],
                epochs=epochs,
            )

            bilstm = build_bilstm_model(num_classes=len(class_names), mus_dim=mus_dim)
            fit_keras_classifier(
                bilstm,
                x_sw_tr,
                x_mus_tr,
                x_ym_tr,
                y_tr,
                sw_arr[va_mask],
                x_mus_va,
                ym_arr[va_mask],
                y_win_c[va_mask],
                epochs=epochs,
            )

            va_tids_arr = tid_arr[va_mask]
            _, svm_tp = aggregate_track_probabilities(
                svm_model.predict_proba(tab_arr[va_mask]), va_tids_arr
            )
            _, xgb_tp = aggregate_track_probabilities(
                xgb_model.predict_proba(tab_arr[va_mask]), va_tids_arr
            )
            _, cnn_tp = aggregate_track_probabilities(
                cnn_lstm.predict([sw_arr[va_mask], x_mus_va, ym_arr[va_mask]], verbose=0),
                va_tids_arr,
            )
            ordered_tids, bi_tp = aggregate_track_probabilities(
                bilstm.predict([sw_arr[va_mask], x_mus_va, ym_arr[va_mask]], verbose=0),
                va_tids_arr,
            )

            metrics = evaluate_predictions(
                track_y[ordered_tids],
                {"SVM": svm_tp, "XGBoost": xgb_tp, "CNN-LSTM": cnn_tp, "BiLSTM": bi_tp},
                class_names,
            )
            metrics["num_tracks"] = int(len(tracks))
            metrics["num_windows_clean"] = int(len(y_win_c))
            metrics["raga_swara_profiles"] = {
                cls: [round(float(v), 4) for v in np.mean(tonic_arr[track_y == idx], axis=0)]
                for idx, cls in enumerate(class_names)
            }

            st.session_state["custom_bundle"] = {
                "label_encoder": le,
                "mus_scaler": mus_scaler,
                "svm": svm_model,
                "xgb": xgb_model,
                "cnn_lstm": cnn_lstm,
                "bilstm": bilstm,
                "metrics": metrics,
            }
            status.update(
                label=f"Training complete — held-out ensemble accuracy: {metrics['ensemble_accuracy'] * 100:.1f}%",
                state="complete",
            )

    st.success(
        "Your custom ensemble is active for this session. Open **Raga classifier** in the sidebar to test new audio.",
        title="Models ready",
        icon=":material/check_circle:",
    )
