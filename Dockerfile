# ==============================================================================
# Stage 1: Builder — install Python wheels into a clean virtual environment
# ==============================================================================
FROM python:3.12-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt requirements-presidio.txt ./
ARG INSTALL_PRESIDIO=false

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

RUN pip install --upgrade pip && \
    if [ "$INSTALL_PRESIDIO" = "true" ]; then \
        pip install -r requirements-presidio.txt && \
        python -m spacy download en_core_web_sm; \
    else \
        pip install -r requirements.txt; \
    fi

# ==============================================================================
# Stage 2: Runtime — minimal non-root air-gapped application container
# ==============================================================================
FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    DATACOPILOT_AIRGAP=true \
    OLLAMA_HOST=http://ollama:11434 \
    OLLAMA_MODEL=llama3 \
    MPLCONFIGDIR=/tmp/matplotlib

RUN groupadd --gid 1000 appgroup && \
    useradd --uid 1000 --gid appgroup --create-home appuser

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=appuser:appgroup src/ ./src/
COPY --chown=appuser:appgroup benchmarks/ ./benchmarks/
COPY --chown=appuser:appgroup data/ ./data/
COPY --chown=appuser:appgroup .streamlit/ ./.streamlit/
COPY --chown=appuser:appgroup app.py pyproject.toml README.md ./

RUN mkdir -p /app/data /tmp/matplotlib && chown -R appuser:appgroup /app /tmp/matplotlib

USER appuser

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health')" || exit 1

CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
