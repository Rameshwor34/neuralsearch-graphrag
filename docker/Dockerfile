# CPU image for the NeuralSearch API.
#
# Build:  docker build -f docker/Dockerfile -t neuralsearch:latest .
# Run:    docker run -p 8000:8000 neuralsearch:latest
#
# Two stages: the builder compiles the C++ HNSW core and installs the package
# into a virtualenv; the runtime stage copies only that virtualenv, so no
# compiler, CMake or source tree ends up in the shipped image, and the server
# runs as an unprivileged user.
#
# Build arguments:
#   REQUIRE_CPP=1        fail the build if the C++ core does not compile
#                        (set 0 to allow the pure-Python HNSW fallback)
#   TORCH_INDEX_URL=...  where torch comes from; the default CPU index keeps
#                        the multi-gigabyte CUDA wheels out of the image
#   EXTRAS=...           optional extras (default api,dense,rerank,graph,ingest)
#   TORCH_VERSION=...    the torch release to install (pinned)
#   PIN_DEPS=1           install the exact versions in docker/constraints.txt
#                        (set 0 to resolve the newest allowed versions)
#   PYTHON_IMAGE / PYTHON_SLIM_IMAGE
#                        base images, pinned by digest so a rebuild of the same
#                        commit starts from the same OS and Python; bump both
#                        together (see docs/DEPLOY.md, "Reproducible builds")

ARG PYTHON_IMAGE=python:3.12@sha256:b6c8b3cdda79aab46623f5a2c4a2262cc0f01d430dd5aab7f704c6f39d4bb1ba
ARG PYTHON_SLIM_IMAGE=python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016

# --------------------------------------------------------------------------
# Builder
# --------------------------------------------------------------------------
# The full (non-slim) image already ships gcc, g++ and make, and CMake comes
# from PyPI, so the builder needs no apt step. Same Debian release and Python
# path as the slim runtime image, so the virtualenv copies across unchanged.
FROM ${PYTHON_IMAGE} AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

RUN python -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH

# Optional extras to install. The default serves every API mode and reads PDF
# corpora; a lean image without torch can use --build-arg EXTRAS=api,graph,ingest.
ARG EXTRAS=api,dense,rerank,graph,ingest

# CPU-only torch first, so sentence-transformers does not pull the CUDA build.
# Skipped when no selected extra needs torch. Its own dependencies come from
# the torch index here and are brought to the pinned versions by the install
# below, so the constraints file is not applied to this one step.
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
ARG TORCH_VERSION=2.15.0
RUN pip install -U pip setuptools wheel \
    && case ",${EXTRAS}," in \
         *,dense,*|*,rerank,*|*,splade,*) \
           pip install --index-url "${TORCH_INDEX_URL}" "torch==${TORCH_VERSION}" ;; \
         *) echo "no torch-based extra selected; skipping torch" ;; \
       esac

WORKDIR /build
COPY docker/constraints.txt /build/constraints.txt
ARG PIN_DEPS=1
# Every pip install from here on keeps to the pinned versions (PIN_DEPS=0 lifts it).
ENV PIP_CONSTRAINT=/build/constraints.txt
COPY pyproject.toml README.md ./
COPY src ./src
COPY cpp ./cpp
COPY scripts/build_cpp.py ./scripts/build_cpp.py

# Compile the C++ core into src/neuralsearch so the install below packages it.
ARG REQUIRE_CPP=1
RUN if [ "${PIN_DEPS}" = "0" ]; then : > /build/constraints.txt; fi \
    && pip install numpy pybind11 cmake \
    && if PYTHONPATH=/build/src python scripts/build_cpp.py; then \
         echo "C++ HNSW core built"; \
       elif [ "${REQUIRE_CPP}" = "1" ]; then \
         echo "C++ HNSW core failed to build (pass --build-arg REQUIRE_CPP=0 to allow the Python fallback)" >&2; \
         exit 1; \
       else \
         echo "C++ HNSW core not built; the image uses the Python HNSW"; \
       fi

# CMake and pybind11 were only needed to compile; keep them out of the runtime.
RUN pip install ".[${EXTRAS}]" \
    && pip uninstall -y cmake pybind11

# Check the installed package, not the source tree: the demo UI must be inside
# the package, and the C++ core must load when it is required.
RUN cd / && python - <<'PY'
import os
from importlib import resources

from neuralsearch.hnsw import available_backends

ui = resources.files("neuralsearch.api").joinpath("static/index.html")
assert ui.is_file(), "demo UI missing from the installed package"
backends = available_backends()
print("HNSW backends:", backends)
if os.environ.get("REQUIRE_CPP", "1") == "1":
    assert "cpp" in backends, "C++ core built but not importable from the installed package"
PY

# --------------------------------------------------------------------------
# Runtime
# --------------------------------------------------------------------------
FROM ${PYTHON_SLIM_IMAGE} AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH \
    HF_HOME=/models \
    NEURALSEARCH_DATA=/app/data \
    NEURALSEARCH_CACHE=/app/cache \
    NEURALSEARCH_LOG_FORMAT=json

RUN useradd --create-home --uid 1000 --shell /usr/sbin/nologin app \
    && mkdir -p /app/data /app/cache /models \
    && chown -R app:app /app /models

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app
USER app

EXPOSE 8000

# Python instead of curl, so the runtime image needs no extra packages.
# Ready only once every index is built (the first start downloads models and
# builds the indices, so allow a long start period). /health/live is the
# liveness probe for orchestrators that restart unhealthy containers.
HEALTHCHECK --interval=30s --timeout=5s --start-period=900s --retries=3 \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=4)"]

# The app writes its own access log (JSON, with request ids), so uvicorn's is off.
CMD ["uvicorn", "neuralsearch.api.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
