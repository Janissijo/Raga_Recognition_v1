FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libsndfile1 \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

RUN useradd -m -u 1000 user \
    && mkdir -p /home/user/.cache/tfhub_modules /tmp/numba_cache /tmp/matplotlib \
    && chown -R user:user /home/user /tmp/numba_cache /tmp/matplotlib

COPY --chown=user:user . /app

USER user

ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    TFHUB_CACHE_DIR=/home/user/.cache/tfhub_modules \
    NUMBA_CACHE_DIR=/tmp/numba_cache \
    MPLCONFIGDIR=/tmp/matplotlib \
    TF_CPP_MIN_LOG_LEVEL=2

EXPOSE 8501

HEALTHCHECK CMD curl --fail http://localhost:8501/_stcore/health || exit 1

ENTRYPOINT ["streamlit", "run", "streamlit_app.py", "--server.port=8501", "--server.address=0.0.0.0", "--server.headless=true"]
