"""Primary raga classification page."""

from __future__ import annotations

import hashlib
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from src.app_state import ARTIFACTS_DIR, SAMPLES_DIR, get_active_bundle, get_yamnet
from src.features import SWARA_LABELS
from src.inference import predict_audio_clip
from src.raga_info import RAGA_METADATA

st.title("Hindustani raga recognition", anchor=False)
st.caption(
    "Identify ragas from vocal or instrumental recordings using windowed YAMNet embeddings, "
    "tonic-aligned swara features, and a four-model ensemble."
)

if not (ARTIFACTS_DIR / "metrics.json").exists() and st.session_state.get("custom_bundle") is None:
    st.error(
        "No trained model artifacts were found in `artifacts/`. Run `python train.py` first or train on a ZIP dataset.",
        title="Model artifacts missing",
        icon=":material/error:",
    )
    st.stop()

source_mode = st.segmented_control(
    "Audio source",
    ["Try demo clip", "Upload audio"],
    default="Try demo clip",
    key="audio_source_mode",
)

audio_bytes: bytes | None = None
audio_label = ""
audio_ext = ".wav"

if source_mode == "Upload audio":
    uploaded = st.file_uploader(
        "Upload a recording (.wav, .mp3, .ogg, .flac)",
        type=["wav", "mp3", "ogg", "flac"],
        key="uploaded_audio_file",
    )
    if uploaded is not None:
        audio_bytes = uploaded.getvalue()
        audio_label = uploaded.name
        audio_ext = Path(uploaded.name).suffix or ".wav"
else:
    demo_files = sorted(SAMPLES_DIR.glob("*.wav")) if SAMPLES_DIR.exists() else []
    if not demo_files:
        st.warning("No demo clips found in `samples/`. Switch to Upload audio.")
    else:
        demo_map = {
            f"{p.stem.replace('_demo', '').upper()} (30s corpus demo)": p for p in demo_files
        }
        selected_demo = st.selectbox(
            "Select a demo raga clip",
            options=list(demo_map.keys()),
            key="selected_demo_clip",
        )
        demo_path = demo_map[selected_demo]
        audio_bytes = demo_path.read_bytes()
        audio_label = demo_path.name
        audio_ext = demo_path.suffix

if audio_bytes is None:
    st.info(
        "Select a demo clip or upload a Hindustani classical audio file to analyze its raga.",
        icon=":material/music_note:",
    )
    st.stop()

st.audio(audio_bytes, alt=f"Audio player for {audio_label}")


@st.cache_data(max_entries=32, show_spinner=False)
def _run_cached_prediction(
    file_hash: str,
    raw_bytes: bytes,
    suffix: str,
    bundle_tag: str,
    threshold: float,
) -> dict:
    # file_hash and bundle_tag are cache keys; raw_bytes is written to a temp file for librosa.
    _ = (file_hash, bundle_tag)
    yamnet = get_yamnet()
    bundle, _ = get_active_bundle()
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(raw_bytes)
        tmp_path = Path(tmp.name)
    try:
        return predict_audio_clip(
            tmp_path,
            yamnet_model=yamnet,
            bundle=bundle,
            max_windows=8,
            confidence_threshold=threshold,
        )
    finally:
        tmp_path.unlink(missing_ok=True)


bundle, bundle_source = get_active_bundle()
file_digest = hashlib.sha256(audio_bytes).hexdigest()[:16]
threshold = float(st.session_state.get("confidence_threshold", 0.35))

result_slot = st.container()
with result_slot.skeleton(height=360):
    with st.spinner("Extracting YAMNet + swara features and scoring ensemble..."):
        result = _run_cached_prediction(
            file_hash=file_digest,
            raw_bytes=audio_bytes,
            suffix=audio_ext,
            bundle_tag=f"{bundle_source}:{len(bundle['label_encoder'].classes_)}",
            threshold=threshold,
        )

    pred_raga = result["ensemble_raga"]
    pred_conf = result["ensemble_confidence"]
    model_preds = result["model_predictions"]
    agree_count = sum(1 for v in model_preds.values() if v["raga"] == pred_raga)

    if result["is_uncertain"]:
        st.warning(
            f"Top candidate is **{pred_raga}** ({pred_conf * 100:.1f}%), which is below the "
            f"{threshold * 100:.0f}% uncertainty threshold. This recording may be a close raga, "
            "outside the 14 trained ragas, or contain heavy accompaniment/noise.",
            title="Low-confidence prediction",
            icon=":material/warning:",
        )
    else:
        st.success(
            f"Predicted raga: **{pred_raga}** with **{pred_conf * 100:.1f}%** ensemble confidence "
            f"({agree_count}/4 models in agreement).",
            title="Classification complete",
            icon=":material/check_circle:",
        )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Ensemble prediction", pred_raga, border=True, height="stretch")
    k2.metric("Confidence", f"{pred_conf * 100:.1f}%", border=True, height="stretch")
    k3.metric("Model agreement", f"{agree_count} / 4 models", border=True, height="stretch")
    k4.metric(
        "Analyzed windows",
        f"{result['num_windows']} ({result['duration_sec']:.1f}s)",
        border=True,
        height="stretch",
    )

    info = RAGA_METADATA.get(pred_raga.upper())
    if info is not None:
        with st.container(border=True):
            st.subheader(f"About Raga {info['name']}", anchor=False, icon=":material/menu_book:")
            st.table(
                {
                    "Thaat": info["thaat"],
                    "Traditional time (Prahar)": info["time"],
                    "Vadi / Samvadi": info["vadi_samvadi"],
                    "Musical character": info["character"],
                },
                border="horizontal",
                width="content",
                alt=f"Musicological reference summary for Raga {info['name']}",
            )

    left_col, right_col = st.columns(2)

    with left_col:
        st.subheader("Top candidate probabilities", anchor=False, icon=":material/bar_chart:")
        top_ragas = [item["raga"] for item in result["top_k"]]
        classes = result["classes"]
        prob_rows = []
        for raga in top_ragas:
            c_idx = classes.index(raga)
            prob_rows.append(
                {
                    "Raga": raga,
                    "Ensemble": float(result["ensemble_probs"][c_idx]),
                    "XGBoost": float(model_preds["XGBoost"]["probs"][c_idx]),
                    "SVM": float(model_preds["SVM"]["probs"][c_idx]),
                    "CNN-LSTM": float(model_preds["CNN-LSTM"]["probs"][c_idx]),
                    "BiLSTM": float(model_preds["BiLSTM"]["probs"][c_idx]),
                }
            )
        prob_df = pd.DataFrame(prob_rows)
        st.echarts_chart(
            {
                "legend": {"top": 0},
                "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
                "dataset": {"source": prob_df},
                "xAxis": {"type": "category", "axisLabel": {"rotate": 20}},
                "yAxis": {"type": "value", "max": 1, "axisLabel": {"formatter": "percent"}},
                "series": [
                    {"type": "bar", "name": "Ensemble"},
                    {"type": "bar", "name": "XGBoost"},
                    {"type": "bar", "name": "SVM"},
                    {"type": "bar", "name": "CNN-LSTM"},
                    {"type": "bar", "name": "BiLSTM"},
                ],
            },
            height=340,
            key="top_candidates_chart",
            alt=f"Model probability comparison across top 5 ragas, led by {pred_raga}",
        )

    with right_col:
        st.subheader("Tonic-aligned swara profile", anchor=False, icon=":material/piano:")
        corpus_profiles = bundle["metrics"].get("raga_swara_profiles", {})
        ref_profile = corpus_profiles.get(pred_raga)
        swara_rows = []
        for idx, swara in enumerate(SWARA_LABELS):
            row = {
                "Swara": swara,
                "Input clip": float(result["tonic_profile"][idx]),
            }
            if ref_profile is not None and idx < len(ref_profile):
                row[f"{pred_raga} average"] = float(ref_profile[idx])
            swara_rows.append(row)
        swara_df = pd.DataFrame(swara_rows)
        swara_series = [{"type": "bar", "name": "Input clip"}]
        if ref_profile is not None:
            swara_series.append({"type": "line", "name": f"{pred_raga} average", "smooth": True})

        st.echarts_chart(
            {
                "legend": {"top": 0},
                "tooltip": {"trigger": "axis", "valueFormatter": "%.2f"},
                "dataset": {"source": swara_df},
                "xAxis": {"type": "category", "axisLabel": {"rotate": 35}},
                "yAxis": {"type": "value", "min": 0, "max": 1},
                "series": swara_series,
            },
            height=340,
            key="swara_profile_chart",
            alt=f"Normalized 12-swara energy profile of {audio_label} compared with Raga {pred_raga}",
        )

    detail_col1, detail_col2 = st.columns(2)
    with detail_col1:
        st.subheader("Per-model breakdown", anchor=False, icon=":material/hub:")
        model_df = pd.DataFrame(
            [
                {
                    "Model": m_name,
                    "Predicted raga": info_m["raga"],
                    "Confidence": info_m["confidence"],
                }
                for m_name, info_m in model_preds.items()
            ]
        )
        st.dataframe(
            model_df,
            hide_index=True,
            column_config={
                "Confidence": st.column_config.ProgressColumn(
                    "Confidence", min_value=0.0, max_value=1.0, format="percent"
                )
            },
            alt="Individual predictions and confidence scores from SVM, XGBoost, CNN-LSTM, and BiLSTM",
        )

    with detail_col2:
        st.subheader("Segment-by-segment timeline", anchor=False, icon=":material/timeline:")
        timeline_df = pd.DataFrame(result["window_timeline"]).rename(
            columns={
                "window": "Window",
                "predicted_raga": "Predicted raga",
                "confidence": "Confidence",
            }
        )
        st.dataframe(
            timeline_df,
            hide_index=True,
            column_config={
                "Confidence": st.column_config.ProgressColumn(
                    "Confidence", min_value=0.0, max_value=1.0, format="percent"
                )
            },
            alt="10-second sliding-window predictions across the duration of the audio clip",
        )
