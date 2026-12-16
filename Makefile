# Thin wrapper over scripts/dev.py, which does the work the same way on
# Linux, macOS and Windows. Without make, run `python scripts/dev.py <target>`.
ifeq ($(OS),Windows_NT)
PYTHON ?= python
else
PYTHON ?= python3
endif
EXTRAS ?= dev,dense,rerank,graph,api,ingest
DEV := $(PYTHON) scripts/dev.py

.PHONY: help install check lint format typecheck test benchmark api cpp clean

help:
	@echo "install   - create .venv and install the package (EXTRAS=$(EXTRAS))"
	@echo "check     - lint, format check, mypy and pytest (what CI runs)"
	@echo "lint      - ruff check"
	@echo "format    - ruff format (rewrites files)"
	@echo "typecheck - mypy over src/"
	@echo "test      - pytest suite"
	@echo "benchmark - benchmark from cache, then tables and plots"
	@echo "api       - run the FastAPI service on 127.0.0.1:8000"
	@echo "cpp       - build the C++ HNSW extension"
	@echo "clean     - remove caches and build output"

install:
	$(DEV) install --extras $(EXTRAS)

check:
	$(DEV) check

lint:
	$(DEV) lint

format:
	$(DEV) format

typecheck:
	$(DEV) typecheck

test:
	$(DEV) test

benchmark:
	$(DEV) benchmark

api:
	$(DEV) api

cpp:
	$(DEV) cpp

clean:
	$(DEV) clean
