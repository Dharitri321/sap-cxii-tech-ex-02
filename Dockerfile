# ────────────────────────────────────────────────────────────────────────────
# Stage 1 — builder
# Install all Python dependencies into a virtual environment
# ────────────────────────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# Install build tools needed by some native extensions (faiss-cpu, etc.)
RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc g++ libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .

RUN python -m venv /opt/venv && \
    /opt/venv/bin/pip install --upgrade pip && \
    /opt/venv/bin/pip install --no-cache-dir -r requirements.txt

# ────────────────────────────────────────────────────────────────────────────
# Stage 2 — runtime
# Minimal image; copy only the venv and application code
# ────────────────────────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

# Runtime deps for faiss native lib
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Non-root user
RUN groupadd --gid 1001 appgroup && \
    useradd  --uid 1001 --gid appgroup --no-create-home appuser

WORKDIR /app

# Copy venv from builder
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy application code
COPY etl.py app.py ./
COPY data/ ./data/

# Data directory writable by appuser (SQLite db lives here)
RUN chown -R appuser:appgroup /app
USER appuser

# Expose API port
EXPOSE 8000

# Healthcheck — hits the liveness endpoint
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/healthz')"

# Default command: load the sample CSV then start the API
CMD ["sh", "-c", "python etl.py load data/orders.csv && uvicorn app:app --host 0.0.0.0 --port 8000"]
