FROM python:3.12-slim-bookworm

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    ffmpeg \
    libgomp1 \
    tini \
    && rm -rf /var/lib/apt/lists/* \
    && chmod 1777 /tmp \
    && useradd --uid 10001 --create-home --shell /usr/sbin/nologin voicehub \
    && install -d -o voicehub -g voicehub /app /opt/voice-hub/models

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MALLOC_ARENA_MAX=2 \
    MALLOC_TRIM_THRESHOLD_=131072 \
    MALLOC_MMAP_THRESHOLD_=131072 \
    OMP_NUM_THREADS=2 \
    OMP_WAIT_POLICY=PASSIVE \
    VOICE_HOST=0.0.0.0 \
    VOICE_PORT=18630 \
    VOICE_MODEL_DIR=/opt/voice-hub/models \
    VOICE_IDLE_UNLOAD_SEC=180 \
    VOICE_EXCLUSIVE_MODELS=true

COPY --chown=voicehub:voicehub pyproject.toml README.md VERSION ./
COPY --chown=voicehub:voicehub src ./src

RUN pip install --no-cache-dir . \
    && rm -rf /root/.cache /tmp/*

USER voicehub

EXPOSE 18630

HEALTHCHECK --interval=60s --timeout=8s --start-period=25s --retries=3 \
    CMD ["python", "-c", "import os, urllib.request; p = os.environ.get('VOICE_PORT', '18630'); urllib.request.urlopen(f'http://127.0.0.1:{p}/health', timeout=5).read()"]

ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["voice-hub", "serve"]
