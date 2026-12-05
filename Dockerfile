# syntax=docker/dockerfile:1
# Multi-stage: build deps into a venv, copy only the venv + source into a slim non-root runtime.
FROM python:3.12-slim AS builder
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/venv
COPY requirements.txt /tmp/requirements.txt
RUN /opt/venv/bin/pip install -r /tmp/requirements.txt

FROM python:3.12-slim AS app
ENV PATH=/opt/venv/bin:$PATH \
    PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MLFLOW_ALLOW_FILE_STORE=true
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin nvda \
 && mkdir -p /state /evidence /models /data \
 && chown nvda:nvda /state /evidence /models /data
COPY --from=builder /opt/venv /opt/venv
WORKDIR /app
COPY --chown=nvda:nvda src ./src
COPY --chown=nvda:nvda scripts ./scripts
USER nvda
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=40s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"
CMD ["python", "-m", "nvda.api"]

# MLflow tracking server (sqlite backend + artifact volume): docker compose build mlflow
FROM python:3.12-slim AS mlflow
ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1
RUN pip install "mlflow>=3,<4" \
 && useradd --uid 10002 --create-home --shell /usr/sbin/nologin mlflow \
 && mkdir -p /mlflow && chown mlflow:mlflow /mlflow
USER mlflow
WORKDIR /mlflow
EXPOSE 5000
HEALTHCHECK --interval=15s --timeout=5s --start-period=40s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:5000/health', timeout=4).status == 200 else 1)"
CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000", \
     "--backend-store-uri", "sqlite:////mlflow/mlflow.db", \
     "--artifacts-destination", "/mlflow/artifacts", "--serve-artifacts", \
     "--allowed-hosts", "*"]
