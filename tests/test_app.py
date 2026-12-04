"""Unit and Streamlit AppTest tests for Raga Recognition."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

from src.features import SWARA_FEAT_DIM, SWARA_SEQ_LEN, extract_musical_features, slice_audio_windows
from src.modeling import aggregate_track_probabilities, compute_ensemble_probs

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_slice_audio_windows_short_and_long() -> None:
    short = np.ones(16000 * 3, dtype=np.float32) * 0.5
    wins_short = slice_audio_windows(short, max_windows=6)
    assert len(wins_short) == 1
    assert len(wins_short[0]) == 16000 * 10
    assert np.isclose(np.max(np.abs(wins_short[0])), 1.0, atol=1e-4)

    long_wave = np.sin(np.linspace(0, 1000, 16000 * 45, dtype=np.float32))
    wins_long = slice_audio_windows(long_wave, max_windows=4)
    assert len(wins_long) == 4
    assert all(len(w) == 16000 * 10 for w in wins_long)


def test_extract_musical_features_tonic_invariance() -> None:
    t = np.linspace(0, 10, 16000 * 10, endpoint=False, dtype=np.float32)
    wave_c4 = (0.5 * np.sin(2 * np.pi * 261.63 * t)).astype(np.float32)
    wave_fs4 = (0.5 * np.sin(2 * np.pi * 369.99 * t)).astype(np.float32)
    feat_c4, swara_seq, tonic_c4 = extract_musical_features(wave_c4, sr=16000)
    feat_fs4, _, tonic_fs4 = extract_musical_features(wave_fs4, sr=16000)

    assert feat_c4.shape == (SWARA_FEAT_DIM,)
    assert swara_seq.shape == (SWARA_SEQ_LEN, 30)
    assert tonic_c4.shape == (12,)
    assert np.all(np.isfinite(feat_c4))
    assert np.all(np.isfinite(swara_seq))
    assert int(np.argmax(tonic_c4)) == 0
    assert int(np.argmax(tonic_fs4)) == 0
    assert np.allclose(tonic_c4, tonic_fs4, atol=0.05)


def test_track_aggregation_and_ensemble() -> None:
    win_probs = np.array(
        [
            [0.8, 0.2],
            [0.6, 0.4],
            [0.1, 0.9],
        ],
        dtype=np.float32,
    )
    tids = np.array([0, 0, 1])
    unique_tids, track_probs = aggregate_track_probabilities(win_probs, tids)
    assert list(unique_tids) == [0, 1]
    assert np.allclose(track_probs[0], [0.7, 0.3])
    assert np.allclose(track_probs[1], [0.1, 0.9])

    ens = compute_ensemble_probs({"m1": track_probs, "m2": track_probs})
    assert np.allclose(ens, track_probs)


def test_streamlit_pages_load_cleanly() -> None:
    app_path = str(PROJECT_ROOT / "streamlit_app.py")
    at = AppTest.from_file(app_path, default_timeout=60).run()
    assert not at.exception

    at.switch_page("app_pages/performance.py").run()
    assert not at.exception
    assert len(at.metric) >= 5

    at.switch_page("app_pages/retrain.py").run()
    assert not at.exception
    assert len(at.form_submit_button) == 1
