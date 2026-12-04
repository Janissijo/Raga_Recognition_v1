"""Model performance, cross-validation, and domain-shift stress evaluation page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.app_state import ARTIFACTS_DIR, get_active_bundle

st.title("Model evaluation & generalization", anchor=False)
st.caption(
    "Track-level out-of-sample evaluation (strictly zero window leakage between train and validation folds)."
)

if not (ARTIFACTS_DIR / "metrics.json").exists() and st.session_state.get("custom_bundle") is None:
    st.warning("No evaluation metrics found yet. Run `python train.py` first.")
    st.stop()

bundle, source_label = get_active_bundle()
metrics = bundle["metrics"]
model_accs = metrics["model_accuracies"]
stress_accs = metrics.get("stress_test_accuracies", {})
classes = metrics["classes"]

has_stress = bool(stress_accs)
with st.grid(5):
    if has_stress:
        st.metric(
            "Ensemble (Clean)",
            f"{metrics['ensemble_accuracy'] * 100:.1f}%",
            delta=f"{metrics['stress_test_ensemble_accuracy'] * 100:.1f}% shifted",
            delta_color="off",
            border=True,
        )
        for m_name in ["XGBoost", "SVM", "CNN-LSTM", "BiLSTM"]:
            val = model_accs.get(m_name, 0.0)
            s_val = stress_accs.get(m_name, 0.0)
            st.metric(
                m_name,
                f"{val * 100:.1f}%",
                delta=f"{s_val * 100:.1f}% shifted",
                delta_color="off",
                border=True,
            )
    else:
        st.metric("Ensemble", f"{metrics['ensemble_accuracy'] * 100:.1f}%", border=True)
        for m_name in ["XGBoost", "SVM", "CNN-LSTM", "BiLSTM"]:
            val = model_accs.get(m_name, 0.0)
            st.metric(m_name, f"{val * 100:.1f}%", border=True)

if has_stress:
    st.info(
        "Each of the 9 PIM_v1 ragas in the original corpus comes from a single concert recording ID, "
        "and the 5 Kaggle ragas come from 1–2 sessions each. To avoid overstating cross-artist accuracy, "
        "every validation fold is evaluated both **clean** and under an **unseen-performer stress test** "
        "(±3.5 to ±4.5 semitone pitch shift + bandpass mic EQ + additive noise).",
        title="Dataset scope & domain-shift testing",
        icon=":material/info:",
    )

eval_summary = (
    f"Evaluated across {metrics.get('cv_folds', 5)}-fold stratified track cross-validation "
    f"({metrics.get('num_tracks', len(classes))} tracks, {metrics.get('num_windows_clean', 0)} clean 10s windows)."
    if "cv_folds" in metrics
    else f"Evaluated on held-out split from {source_label}."
)
st.caption(eval_summary)

col_left, col_right = st.columns(2)

with col_left:
    st.subheader("Clean vs. domain-shifted accuracy", anchor=False, icon=":material/leaderboard:")
    acc_rows = [
        {
            "Model": "Ensemble",
            "Clean CV": float(metrics["ensemble_accuracy"]),
            **(
                {"Pitch+EQ stress test": float(metrics["stress_test_ensemble_accuracy"])}
                if has_stress
                else {}
            ),
        }
    ]
    for k in ["XGBoost", "SVM", "CNN-LSTM", "BiLSTM"]:
        if k in model_accs:
            row = {"Model": k, "Clean CV": float(model_accs[k])}
            if has_stress and k in stress_accs:
                row["Pitch+EQ stress test"] = float(stress_accs[k])
            acc_rows.append(row)
    acc_df = pd.DataFrame(acc_rows)

    series_cfg = [{"type": "bar", "name": "Clean CV"}]
    if has_stress:
        series_cfg.append({"type": "bar", "name": "Pitch+EQ stress test"})

    st.echarts_chart(
        {
            "legend": {"top": 0},
            "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
            "dataset": {"source": acc_df},
            "xAxis": {"type": "category"},
            "yAxis": {"type": "value", "min": 0, "max": 1, "axisLabel": {"formatter": "percent"}},
            "series": series_cfg,
        },
        height=340,
        key="model_accuracy_chart",
        alt="Track-level accuracy comparison between clean CV and pitch+EQ stress test across all models",
    )

with col_right:
    st.subheader("Per-raga classification report", anchor=False, icon=":material/fact_check:")
    report = metrics.get("classification_report", {})
    per_raga_rows = []
    for cls in classes:
        cls_stats = report.get(cls, {})
        per_raga_rows.append(
            {
                "Raga": cls,
                "Precision": float(cls_stats.get("precision", 0.0)),
                "Recall": float(cls_stats.get("recall", 0.0)),
                "F1 score": float(cls_stats.get("f1-score", 0.0)),
                "Tracks": int(cls_stats.get("support", 0)),
            }
        )
    per_raga_df = pd.DataFrame(per_raga_rows)
    st.dataframe(
        per_raga_df,
        hide_index=True,
        height=340,
        column_config={
            "Precision": st.column_config.ProgressColumn(
                "Precision", min_value=0.0, max_value=1.0, format="percent"
            ),
            "Recall": st.column_config.ProgressColumn(
                "Recall", min_value=0.0, max_value=1.0, format="percent"
            ),
            "F1 score": st.column_config.ProgressColumn(
                "F1 score", min_value=0.0, max_value=1.0, format="percent"
            ),
        },
        alt="Precision, recall, F1 score, and track count for each of the 14 ragas",
    )

cm = metrics.get("confusion_matrix")
if cm:
    st.subheader("Ensemble confusion matrix", anchor=False, icon=":material/grid_on:")
    cm_df = pd.DataFrame(cm, index=classes, columns=classes)
    st.dataframe(
        cm_df.style.background_gradient(cmap="Oranges"),
        alt="Track-level ensemble confusion matrix across all 14 ragas",
    )
