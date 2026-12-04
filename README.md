---
title: Raga Recognition
emoji: 🎵
colorFrom: yellow
colorTo: red
sdk: docker
app_port: 8501
pinned: false
---

# Hindustani Raga Recognition (Tonic-Invariant Swara + YAMNet Ensemble)

An interactive Streamlit web application for classifying 14 Hindustani classical ragas from `.wav`, `.mp3`, `.ogg`, and `.flac` recordings. Built as an upgraded, deployment-ready evolution of the B.Sc. / Integrated M.Sc. project *"Raga Recognition: Using YAMNet and Hybrid ML/DL Models"*.

## Supported Ragas (14 Classes)
`ASAVARI`, `BAGESHREE`, `BHAIRAVI`, `BHOPALI`, `BIHAG`, `DARBARI`, `JOG`, `KHAMAJ`, `MADHUVANTI`, `MALKAUNS`, `MARU_BIHAG`, `SARANG`, `SOHNI`, `YAMAN`.

## Anti-Overfitting & Architectural Improvements
- **Sliding-window segmentation + track-level aggregation**: Slices recordings into overlapping 10-second windows (5s hop) and averages predicted probabilities across windows.
- **Tonic-invariant swara grammar (`338-D` + `(40, 30)` temporal sequence)**:
  - High-resolution 24-bin quarter-tone (`shruti`) and 12-bin CQT chromagrams circularly aligned to each window's dominant tonic *Sa*.
  - `12×12` Swara transition matrix (melodic bi-grams) + relative interval histogram capturing *Arohana/Avarohana/Pakad* motion independent of singer pitch or microphone EQ.
  - Cepstral-mean-normalized (CMN) MFCC dynamics & spectral flux to avoid memorizing static microphone coloration.
- **Balanced YAMNet + Swara fusion**: Compresses `2048-D` YAMNet embeddings via PCA (`64-D`, weighted `0.45`) in classical pipelines and applies heavy `SpatialDropout1D` + L2 regularization in the neural branch so timbre does not drown out pitch/swara grammar.
- **Multi-condition domain augmentation**: Trains with wide pitch shifts (`±1` to `±4` semitones), random bandpass EQ filters, and additive noise to resist single-concert/single-performer overfitting.
- **Honest dual evaluation**: Reports both 5-fold clean track-level CV and a 5-fold **unseen domain-shifted stress test** (`±3.5` to `±4.5` semitones + bandpass EQ + noise on held-out tracks). Note that the original corpus contains 1 concert ID per PIM_v1 raga and 1–2 sessions per Kaggle raga, so adding multi-artist recordings per raga will further boost real-world cross-performer accuracy.

## Local Setup

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run streamlit_app.py
```

To re-run 5-fold CV + stress testing and regenerate `artifacts/`:
```bash
python train.py --dataset-dir "D:\FINAL_RAGA\FINAL_RAGA\DATASET"
```

## Deploying Online

### Option A: Hugging Face Spaces (Recommended)
1. Create a new Space on [huggingface.co/new-space](https://huggingface.co/new-space) and choose **Docker** as the SDK (Blank template).
2. Push this repository to the Space's Git remote (the `Dockerfile` and `README.md` YAML block with `sdk: docker` and `app_port: 8501` configure the Space automatically).

### Option B: Streamlit Community Cloud
1. Push this repository to GitHub (making sure `artifacts/` and `samples/` are committed; `feature_cache*.npz` and `.venv/` are excluded via `.gitignore`).
2. Go to [share.streamlit.io](https://share.streamlit.io), select your repository, branch, and set **Main file path** to `streamlit_app.py`.
3. `requirements.txt` and `packages.txt` (`libsndfile1`, `ffmpeg`) are installed automatically.
