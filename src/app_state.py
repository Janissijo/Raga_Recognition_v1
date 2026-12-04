"""Shared cached resources and session-state helpers for the Streamlit app."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st

from src.features import load_yamnet_model
from src.inference import load_saved_bundle

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
SAMPLES_DIR = PROJECT_ROOT / "samples"


@st.cache_resource(show_spinner="Loading YAMNet audio encoder...")
def get_yamnet() -> Any:
    """Load and cache the TensorFlow Hub YAMNet model."""
    return load_yamnet_model()


@st.cache_resource(show_spinner="Loading pre-trained raga ensemble...")
def get_default_bundle() -> dict[str, Any]:
    """Load and cache the pre-trained 14-raga model bundle."""
    return load_saved_bundle(ARTIFACTS_DIR)


def get_active_bundle() -> tuple[dict[str, Any], str]:
    """Return the active model bundle and a label indicating its source."""
    custom = st.session_state.get("custom_bundle")
    if custom is not None:
        return custom, "Custom ZIP session"
    return get_default_bundle(), "Pre-trained 14-raga bundle"
