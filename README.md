# Hindustani Raga Recognition (v1 — B.Sc. Project)

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://raga-recognition-v1.streamlit.app/)

**Live App:** https://raga-recognition-v1.streamlit.app/  
**Reworked v2 (Saraga Carnatic + ONNX):** https://github.com/Janissijo/Raga_Recognition

An interactive Streamlit web application for classifying 14 Hindustani classical ragas from `.wav`, `.mp3`, `.ogg`, and `.flac` recordings. Built as a modernized, deployment-ready evolution of the B.Sc. / Integrated M.Sc. project *"Raga Recognition: Using YAMNet and Hybrid ML/DL Models"*.

---

## Supported Ragas (14 Classes)
`ASAVARI`, `BAGESHREE`, `BHAIRAVI`, `BHOPALI`, `BIHAG`, `DARBARI`, `JOG`, `KHAMAJ`, `MADHUVANTI`, `MALKAUNS`, `MARU_BIHAG`, `SARANG`, `SOHNI`, `YAMAN`.

---

## Evaluation Results

Evaluated via **5-fold stratified track-level cross-validation** across **141 tracks** (**698** clean 10-second windows, zero window leakage between train and validation folds). Every held-out fold is tested both **clean** and under an **unseen-performer domain-shift stress test** (`±3.5` to `±4.5` semitone pitch shifts, bandpass mic/room EQ filtering, and additive noise):

| Model | Clean 5-Fold CV | Unseen Pitch + EQ Stress Test |
| :--- | :---: | :---: |
| **Soft-Voting Ensemble** | **97.9%** (`0.9787`) | **93.6%** (`0.9362`) |
| **XGBoost** | 97.2% (`0.9716`) | **93.6%** (`0.9362`) |
| **BiLSTM Fusion** | 97.2% (`0.9716`) | 91.5% (`0.9149`) |
| **Hybrid CNN-LSTM** | **97.9%** (`0.9787`) | 88.7% (`0.8865`) |
| **RBF SVM** (`CalibratedClassifierCV`) | 92.2% (`0.9220`) | 87.9% (`0.8794`) |

- **Macro F1 (Clean 5-Fold Ensemble):** `0.978` across all 14 ragas (`1.00` F1 on 10 of 14 ragas; `0.95` on `DARBARI` & `SOHNI`, `0.90` on `JOG`, `0.89` on `MARU_BIHAG`).
- **Stress-Test Resilience:** Prior to tonic-invariant swara engineering and multi-condition augmentation, the baseline YAMNet-heavy ensemble dropped to `51.7%` under `±3.5..4.5` semitone + EQ shifts; the updated ensemble holds **`93.6%`** on unseen shifted tracks.
- **Dataset Scope Note:** In the original B.Sc. corpus, the 9 PIM_v1 ragas come from 1 concert recording ID each and the 5 Kaggle ragas come from 1–2 sessions each. Expanding the training set with 5–10 distinct performers per raga will further improve real-world cross-artist generalization.

---

## Architecture & Key Improvements
- **Sliding-window segmentation + track-level aggregation**: Slices recordings into overlapping 10-second windows (5s hop) and averages predicted probabilities across windows.
- **Tonic-invariant swara grammar (`338-D` + `(40, 30)` temporal sequence)**:
  - High-resolution 24-bin quarter-tone (`shruti`) and 12-bin CQT chromagrams circularly aligned to each window's dominant tonic *Sa*.
  - `12×12` Swara transition matrix (melodic bi-grams) + relative interval histogram capturing *Arohana/Avarohana/Pakad* motion independent of singer pitch or microphone EQ.
  - Cepstral-mean-normalized (CMN) MFCC dynamics & spectral flux to avoid memorizing static microphone coloration.
- **Balanced YAMNet + Swara fusion**: Compresses `2048-D` YAMNet embeddings via PCA (`64-D`, weighted `0.45`) in classical pipelines and applies `SpatialDropout1D` + L2 regularization in the neural branch so timbre does not drown out pitch/swara grammar.
- **Multi-condition domain augmentation**: Trains with `±1` to `±4` semitone pitch shifts, random bandpass EQ filters, and additive noise to resist single-concert/single-performer overfitting.
- **Interactive Streamlit UI**: Live predictions with uncertainty thresholding, musicological metadata cards, ECharts probability & tonic-aligned swara profile charts, per-window timeline, CV/stress-test dashboard, and optional custom ZIP dataset retraining.

---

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

To run the unit & `AppTest` suite:
```bash
pytest -v
```

To re-run 5-fold CV + stress testing and regenerate `artifacts/`:
```bash
python train.py --dataset-dir "D:\FINAL_RAGA\FINAL_RAGA\DATASET"
```

---

## Deploying on Streamlit Community Cloud

1. Push this repository to GitHub (keeping `artifacts/` and `samples/` committed; `feature_cache*.npz` and `.venv/` are excluded via [.gitignore](.gitignore)).
2. Go to [share.streamlit.io](https://share.streamlit.io), select your repository (`main` branch), set **Main file path** to `streamlit_app.py`, and select **Python 3.12** under **Advanced settings**.
3. `requirements.txt` and `packages.txt` (`libsndfile1`, `ffmpeg`) are installed automatically.
