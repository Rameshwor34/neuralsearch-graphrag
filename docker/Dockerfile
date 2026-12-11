# CPU image: encodes with the small model on CPU, serves the API.
# Build:  docker build -f docker/Dockerfile -t neuralsearch:latest .
# Run:    docker run -p 8000:8000 neuralsearch:latest
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/models \
    NEURALSEARCH_DATA=/app/data \
    NEURALSEARCH_CACHE=/app/cache

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake curl \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install -U pip && pip install ".[api,dense,rerank,graph]"

COPY benchmarks ./benchmarks
COPY scripts ./scripts
COPY cpp ./cpp

# Optional: build the C++ HNSW core. Falls back to pure Python if it fails.
RUN python scripts/build_cpp.py || echo "C++ core not built; using the Python HNSW"

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
  CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "neuralsearch.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
