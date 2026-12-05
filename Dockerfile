# syntax=docker/dockerfile:1
# Multi-stage: build deps into a venv, copy only the venv + source into a slim non-root runtime.
FROM python:3.12-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_DEFAULT_TIMEOUT=120 PIP_RETRIES=10
RUN python -m venv /opt/venv
COPY requirements.txt /tmp/requirements.txt
RUN /opt/venv/bin/pip install -r /tmp/requirements.txt

# MLflow tracking server (sqlite backend + artifact volume): docker compose build mlflow
FROM python:3.12-slim AS mlflow
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1 MLFLOW_ALLOW_FILE_STORE=true
RUN pip install "mlflow>=3,<4" \
 && useradd --uid 10001 --create-home --shell /usr/sbin/nologin nvda \
 && mkdir -p /state && chown nvda:nvda /state
USER nvda
WORKDIR /state
EXPOSE 5000
HEALTHCHECK --interval=15s --timeout=5s --start-period=40s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=4).status == 200 else 1)"
CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000", \
     "--backend-store-uri", "file:///state/mlruns", "--default-artifact-root", "file:///state/mlruns", \
     "--allowed-hosts", "*"]
# NOTE: serves the app's file store (src/nvda/agent/runtime.py hardcodes <STATE_DIR>/mlruns). A sqlite backend
# needs the app to honour an MLFLOW_TRACKING_URI env var (Phase 4 follow-up).

# Stage order matters: a plain `docker build .` (CI smoke test, GHCR publish) builds the LAST stage, so `app` is last.
# ROLL_NO/DATA_MODE image defaults only let a bare `docker run` boot; compose always passes .env values (empty ROLL_NO fails fast).
FROM python:3.12-slim AS app
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MLFLOW_ALLOW_FILE_STORE=true \
    STATE_DIR=/state \
    ROLL_NO=unconfigured \
    DATA_MODE=offline
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin nvda \
 && mkdir -p /state /evidence /models /data \
 && chown nvda:nvda /state /evidence /models /data
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY --chown=nvda:nvda src ./src
COPY --chown=nvda:nvda scripts ./scripts
# Development dataset (DVC object md5 42b7634..., the v1 snapshot) so a fresh state volume can train its first model
# without a host mount. Compose still mounts ./data/raw/nvda.csv over this path.
COPY --chown=nvda:nvda dvc-remote/files/md5/42/b763422347afac23e5491c4f9b03a7 /data/nvda.csv
USER nvda
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=40s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"
CMD ["python", "-m", "nvda.api"]
