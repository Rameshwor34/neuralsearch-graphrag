PY ?= .venv/Scripts/python.exe
ifeq ($(OS),Windows_NT)
PY := .venv/Scripts/python.exe
else
PY := .venv/bin/python
endif

.PHONY: help install lint typecheck test benchmark api demo cpp clean

help:
	@echo "install   - create .venv and install the package with dev extras"
	@echo "lint      - ruff check + format check"
	@echo "typecheck - mypy over src/"
	@echo "test      - pytest suite"
	@echo "benchmark - full benchmark table and plots from cache"
	@echo "api       - run the FastAPI service on 127.0.0.1:8000"
	@echo "cpp       - build the C++ HNSW extension"
	@echo "clean     - remove caches and build output"

install:
	python -m venv .venv
	$(PY) -m pip install -U pip
	$(PY) -m pip install -e ".[dev,dense,rerank,graph,api]"

lint:
	$(PY) -m ruff check src tests benchmarks
	$(PY) -m ruff format --check src tests benchmarks

typecheck:
	$(PY) -m mypy src

test:
	$(PY) -m pytest -q

benchmark:
	$(PY) benchmarks/run_benchmark.py --all

api:
	$(PY) -m uvicorn neuralsearch.api.main:app --host 127.0.0.1 --port 8000

cpp:
	$(PY) -m pip install -e . --no-build-isolation
	$(PY) scripts/build_cpp.py

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache build cpp/hnsw/build
