"""Raga Recognition web application entrypoint."""

from __future__ import annotations

import streamlit as st

from src.app_state import ARTIFACTS_DIR, get_active_bundle

st.set_page_config(
    page_icon=":material/music_note:",
    layout="wide",
)

st.session_state.setdefault("custom_bundle", None)
st.session_state.setdefault("confidence_threshold", 0.35)

with st.sidebar:
    st.title("Raga recognition", anchor=False)
    st.caption("Hindustani classical raga classification using YAMNet + acoustic fusion.")

    if (ARTIFACTS_DIR / "metrics.json").exists():
        bundle, source_label = get_active_bundle()
        metrics = bundle["metrics"]
        badge_color = "blue" if source_label.startswith("Custom") else "green"
        st.badge(source_label, icon=":material/check_circle:", color=badge_color)
        st.metric(
            "Ensemble CV accuracy" if "cv_folds" in metrics else "Test accuracy",
            f"{metrics['ensemble_accuracy'] * 100:.1f}%",
            border=True,
        )
        if st.session_state["custom_bundle"] is not None:
            if st.button(
                "Restore pre-trained models",
                icon=":material/restart_alt:",
                width="stretch",
            ):
                st.session_state["custom_bundle"] = None
                st.rerun()

    st.slider(
        "Uncertainty threshold",
        min_value=0.15,
        max_value=0.80,
        step=0.05,
        key="confidence_threshold",
        help="Predictions below this ensemble probability are flagged as uncertain.",
    )

    st.link_button(
        "GitHub & evaluation README",
        url="https://github.com/Janissijo/Raga_Recognition_v1/blob/main/README.md",
        icon=":material/description:",
        width="stretch",
    )

page = st.navigation(
    [
        st.Page(
            "app_pages/classify.py",
            title="Raga classifier",
            icon=":material/graphic_eq:",
            default=True,
        ),
        st.Page(
            "app_pages/performance.py",
            title="Model performance",
            icon=":material/analytics:",
        ),
        st.Page(
            "app_pages/retrain.py",
            title="Custom dataset training",
            icon=":material/model_training:",
        ),
    ]
)

page.run()
