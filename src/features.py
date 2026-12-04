"""Audio preprocessing, windowing, and tonic-invariant raga feature extraction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import librosa
import numpy as np
from scipy.signal import butter, sosfilt
import tensorflow_hub as hub

SAMPLE_RATE = 16000
WINDOW_SECONDS = 10.0
HOP_SECONDS = 5.0
WINDOW_SAMPLES = int(SAMPLE_RATE * WINDOW_SECONDS)
HOP_SAMPLES = int(SAMPLE_RATE * HOP_SECONDS)
YAMNET_SEQ_LEN = 20
SWARA_SEQ_LEN = 40
YAMNET_DIM = 2048
SWARA_FEAT_DIM = 338
YAMNET_URL = "https://tfhub.dev/google/yamnet/1"

SWARA_LABELS = [
    "Sa (0)",
    "komal Re (1)",
    "Shuddha Re (2)",
    "komal Ga (3)",
    "Shuddha Ga (4)",
    "Shuddha Ma (5)",
    "Tivra Ma (6)",
    "Pa (7)",
    "komal Dha (8)",
    "Shuddha Dha (9)",
    "komal Ni (10)",
    "Shuddha Ni (11)",
]


def load_yamnet_model() -> Any:
    """Load the pre-trained YAMNet model from TensorFlow Hub."""
    return hub.load(YAMNET_URL)


def load_and_normalize_audio(
    audio_source: str | Path | Any,
    sr: int = SAMPLE_RATE,
    trim_silence: bool = True,
) -> np.ndarray:
    """Load audio as mono 16 kHz float32, trim silence, and peak-normalize."""
    waveform, _ = librosa.load(audio_source, sr=sr, mono=True)
    waveform = waveform.astype(np.float32)

    if trim_silence and len(waveform) > sr * 3:
        trimmed, _ = librosa.effects.trim(waveform, top_db=30)
        if len(trimmed) >= sr * 2:
            waveform = trimmed

    return _normalize_window(waveform)


def slice_audio_windows(
    waveform: np.ndarray,
    window_samples: int = WINDOW_SAMPLES,
    hop_samples: int = HOP_SAMPLES,
    max_windows: int = 6,
) -> list[np.ndarray]:
    """Slice a waveform into fixed-length, peak-normalized windows."""
    if len(waveform) == 0:
        return []

    if len(waveform) <= window_samples:
        padded = np.pad(waveform, (0, window_samples - len(waveform)), mode="wrap")
        return [_normalize_window(padded)]

    starts = list(range(0, len(waveform) - window_samples + 1, hop_samples))
    if not starts:
        starts = [0]
    elif starts[-1] + window_samples < len(waveform):
        starts.append(len(waveform) - window_samples)

    if len(starts) > max_windows:
        indices = np.linspace(0, len(starts) - 1, num=max_windows, dtype=int)
        starts = [starts[i] for i in indices]

    return [_normalize_window(waveform[s : s + window_samples]) for s in starts]


def _normalize_window(chunk: np.ndarray) -> np.ndarray:
    peak = float(np.max(np.abs(chunk))) if len(chunk) > 0 else 0.0
    if peak > 1e-6:
        return (chunk / peak).astype(np.float32)
    return chunk.astype(np.float32)


def _pool_sequence(seq: np.ndarray, target_len: int) -> np.ndarray:
    """Downsample/interpolate a (C, T) matrix into fixed (target_len, C) frame sequence."""
    c, t = seq.shape
    if t == 0:
        return np.zeros((target_len, c), dtype=np.float32)
    edges = np.linspace(0, t, num=target_len + 1, dtype=int)
    out = np.zeros((target_len, c), dtype=np.float32)
    for i in range(target_len):
        start, end = edges[i], max(edges[i] + 1, edges[i + 1])
        out[i] = np.mean(seq[:, start:end], axis=1)
    return out


def extract_musical_features(
    waveform: np.ndarray,
    sr: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract 338-D tonic-invariant swara/grammar features, (40, 30) swara seq, and 12-D profile."""
    # High-res 24-bin quarter-tone CQT chromagram captures microtonal (shruti) inflections.
    chroma_24 = librosa.feature.chroma_cqt(
        y=waveform, sr=sr, hop_length=512, n_chroma=24, bins_per_octave=24
    )
    chroma_12 = 0.5 * (chroma_24[0::2] + chroma_24[1::2])

    # Estimate dominant pitch class as approximate tonic Sa and circularly align.
    raw_mean_12 = np.mean(chroma_12, axis=1)
    tonic_idx_12 = int(np.argmax(raw_mean_12))
    tonic_12 = np.roll(chroma_12, -tonic_idx_12, axis=0)

    raw_mean_24 = np.mean(chroma_24, axis=1)
    tonic_idx_24 = int(np.argmax(raw_mean_24))
    tonic_24 = np.roll(chroma_24, -tonic_idx_24, axis=0)

    # 1. Tonic-aligned 12-swara distribution stats (48 dims)
    t12_mean = np.mean(tonic_12, axis=1)
    t12_std = np.std(tonic_12, axis=1)
    t12_p75 = np.percentile(tonic_12, 75, axis=1)
    t12_p90 = np.percentile(tonic_12, 90, axis=1)

    # 2. Tonic-aligned 24-shruti distribution stats (48 dims)
    t24_mean = np.mean(tonic_24, axis=1)
    t24_std = np.std(tonic_24, axis=1)

    # 3. Tonic-aligned 12x12 Swara Transition Matrix (144 dims) + Interval Histogram (14 dims)
    frame_energy = np.max(tonic_12, axis=0)
    active_mask = frame_energy > 0.2
    if np.sum(active_mask) >= 4:
        dom_swaras = np.argmax(tonic_12[:, active_mask], axis=0)
    else:
        dom_swaras = np.argmax(tonic_12, axis=0)

    trans_mat = np.zeros((12, 12), dtype=np.float32)
    interval_hist = np.zeros(12, dtype=np.float32)
    stepwise_ratio = 0.0
    mean_abs_step = 0.0
    if len(dom_swaras) > 1:
        src = dom_swaras[:-1]
        dst = dom_swaras[1:]
        np.add.at(trans_mat, (src, dst), 1.0)
        trans_mat /= max(float(np.sum(trans_mat)), 1.0)

        intervals = (dst - src) % 12
        np.add.at(interval_hist, intervals, 1.0)
        interval_hist /= max(float(np.sum(interval_hist)), 1.0)

        signed_steps = ((dst - src + 6) % 12) - 6
        stepwise_ratio = float(np.mean(np.abs(signed_steps) <= 2))
        mean_abs_step = float(np.mean(np.abs(signed_steps))) / 6.0

    # 4. Tonic-aligned Tonnetz (12 dims)
    tonnetz = librosa.feature.tonnetz(chroma=tonic_12)
    tonnetz_mean = np.mean(tonnetz, axis=1)
    tonnetz_std = np.std(tonnetz, axis=1)

    # 5. Dynamic EQ-invariant articulation features (no raw MFCC mean!) (72 dims)
    stft = np.abs(librosa.stft(y=waveform, n_fft=2048, hop_length=512))
    mel_spec = librosa.feature.melspectrogram(S=stft**2, sr=sr, n_mels=64)
    mel_db = librosa.power_to_db(mel_spec, ref=np.max)
    mfcc = librosa.feature.mfcc(S=mel_db, sr=sr, n_mfcc=20)
    # Cepstral Mean Normalization cancels static microphone/channel EQ.
    mfcc_cmn = mfcc - np.mean(mfcc, axis=1, keepdims=True)
    mfcc_std = np.std(mfcc_cmn, axis=1)
    delta_mfcc = librosa.feature.delta(mfcc_cmn)
    delta_mean = np.mean(delta_mfcc, axis=1)
    delta_std = np.std(delta_mfcc, axis=1)

    contrast = librosa.feature.spectral_contrast(S=stft, sr=sr)
    contrast_std = np.std(contrast, axis=1)

    centroid = librosa.feature.spectral_centroid(S=stft, sr=sr)
    bandwidth = librosa.feature.spectral_bandwidth(S=stft, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(S=stft, sr=sr)
    zcr = librosa.feature.zero_crossing_rate(y=waveform)
    dynamic_scalars = np.array(
        [
            float(np.std(centroid)) / 4000.0,
            float(np.std(bandwidth)) / 4000.0,
            float(np.std(rolloff)) / 8000.0,
            float(np.mean(zcr)),
            float(np.std(zcr)),
        ],
        dtype=np.float32,
    )

    feat_vec = np.concatenate(
        [
            t12_mean,
            t12_std,
            t12_p75,
            t12_p90,
            t24_mean,
            t24_std,
            trans_mat.ravel(),
            interval_hist,
            np.array([stepwise_ratio, mean_abs_step], dtype=np.float32),
            tonnetz_mean,
            tonnetz_std,
            mfcc_std,
            delta_mean,
            delta_std,
            contrast_std,
            dynamic_scalars,
        ]
    ).astype(np.float32)

    feat_vec = np.nan_to_num(feat_vec, nan=0.0, posinf=0.0, neginf=0.0)
    tonic_profile = np.nan_to_num(t12_mean, nan=0.0).astype(np.float32)

    # 6. Temporal Swara Sequence (40, 30): tonic_12 (12) + delta tonic_12 (12) + tonnetz (6)
    delta_t12 = librosa.feature.delta(tonic_12)
    seq_stack = np.vstack([tonic_12, delta_t12, tonnetz])
    swara_seq = _pool_sequence(seq_stack, SWARA_SEQ_LEN)
    swara_seq = np.nan_to_num(swara_seq, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    return feat_vec, swara_seq, tonic_profile


def extract_yamnet_sequence(
    yamnet_model: Any,
    waveform: np.ndarray,
    seq_len: int = YAMNET_SEQ_LEN,
) -> tuple[np.ndarray, np.ndarray]:
    """Run YAMNet on a window and return fixed-length sequence (seq_len, 1024) and pooled (2048,)."""
    _, embeddings, _ = yamnet_model(waveform)
    emb_np = embeddings.numpy().astype(np.float32)

    emb_mean = np.mean(emb_np, axis=0)
    emb_std = np.std(emb_np, axis=0)
    pooled = np.concatenate([emb_mean, emb_std]).astype(np.float32)

    t = emb_np.shape[0]
    if t >= seq_len:
        seq = emb_np[:seq_len]
    else:
        seq = np.pad(emb_np, ((0, seq_len - t), (0, 0)), mode="edge")
    return seq, pooled


def extract_window_features(
    yamnet_model: Any,
    window: np.ndarray,
    sr: int = SAMPLE_RATE,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (tabular_2386D, yamnet_seq_20x1024, swara_seq_40x30, tonic_chroma_12D)."""
    ym_seq, ym_pooled = extract_yamnet_sequence(yamnet_model, window)
    mus_vec, swara_seq, tonic_profile = extract_musical_features(window, sr=sr)
    tabular = np.concatenate([ym_pooled, mus_vec]).astype(np.float32)
    return tabular, ym_seq, swara_seq, tonic_profile


def extract_track_windows(
    audio_source: str | Path | Any,
    yamnet_model: Any,
    max_windows: int = 8,
) -> dict[str, Any]:
    """Load a full audio clip, slice into windows, and extract all model inputs + display stats."""
    waveform = load_and_normalize_audio(audio_source, sr=SAMPLE_RATE)
    windows = slice_audio_windows(waveform, max_windows=max_windows)

    tabular_list, ym_seq_list, swara_seq_list, tonic_list = [], [], [], []
    for win in windows:
        tab, ym_seq, sw_seq, tonic = extract_window_features(yamnet_model, win)
        tabular_list.append(tab)
        ym_seq_list.append(ym_seq)
        swara_seq_list.append(sw_seq)
        tonic_list.append(tonic)

    duration_sec = float(len(waveform) / SAMPLE_RATE)
    mean_tonic = np.mean(tonic_list, axis=0) if tonic_list else np.zeros(12, dtype=np.float32)

    return {
        "waveform": waveform,
        "duration_sec": duration_sec,
        "num_windows": len(windows),
        "tabular": np.stack(tabular_list, axis=0),
        "yamnet_sequence": np.stack(ym_seq_list, axis=0),
        "swara_sequence": np.stack(swara_seq_list, axis=0),
        "tonic_profile": mean_tonic,
    }


def augment_waveform(
    waveform: np.ndarray,
    rng: np.random.Generator,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Apply wide pitch-shift, random bandpass EQ, and noise to resist performer/mic overfitting."""
    semitones = float(rng.choice([-4.0, -3.0, -2.0, -1.0, 1.0, 2.0, 3.0, 4.0]))
    y = librosa.effects.pitch_shift(waveform, sr=sr, n_steps=semitones)

    if rng.random() < 0.75:
        low = float(rng.uniform(150.0, 380.0))
        high = float(rng.uniform(3500.0, 6200.0))
        sos = butter(3, [low, high], btype="bandpass", fs=sr, output="sos")
        y = sosfilt(sos, y).astype(np.float32)

    noise_level = float(rng.uniform(0.002, 0.012))
    noisy = y + rng.normal(0.0, noise_level, size=y.shape).astype(np.float32)
    return _normalize_window(noisy)
