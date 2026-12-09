# ==============================================================================
# MarketLens AI — Single-Container Multi-Stage Production Dockerfile
# Target: Free hosting environments (Render Free Web Service, 512 MB RAM)
# ==============================================================================

# Stage 1: Build React frontend bundle
FROM node:22-alpine AS frontend-builder
WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --legacy-peer-deps
COPY frontend/public ./public
COPY frontend/src ./src
RUN CI=true GENERATE_SOURCEMAP=false npm run build

# Stage 2: Build Python runtime dependencies
FROM python:3.11-slim AS python-builder
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
COPY requirements-runtime.txt ./
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements-runtime.txt

# Stage 3: Final minimal runtime image
FROM python:3.11-slim AS runtime
LABEL org.opencontainers.image.title="MarketLens AI" \
      org.opencontainers.image.description="Explainable Financial Forecasting and AI-Powered Market Intelligence Platform" \
      org.opencontainers.image.licenses="MIT"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    PATH="/opt/venv/bin:$PATH" \
    PORT=10000 \
    APP_ENV=production \
    STATIC_DIR=/app/frontend/build \
    RUNTIME_DB_PATH=/tmp/marketlens_runtime.db \
    REPORTS_DIR=/tmp/marketlens_reports

WORKDIR /app

COPY --from=python-builder /opt/venv /opt/venv
COPY backend ./backend
COPY data ./data
COPY ml ./ml
COPY models ./models
COPY analytics ./analytics
COPY research_assistant ./research_assistant
COPY --from=frontend-builder /frontend/build ./frontend/build

RUN useradd --create-home --shell /bin/sh appuser && \
    mkdir -p /tmp/marketlens_reports && \
    chown -R appuser:appuser /app /tmp/marketlens_reports

USER appuser

EXPOSE 10000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"10000\")}/health')"

CMD ["sh", "-c", "gunicorn --chdir /app/backend --bind 0.0.0.0:${PORT:-10000} --workers 1 --threads 4 --timeout 90 --max-requests 500 --max-requests-jitter 50 app:app"]
