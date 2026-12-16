# Environment

Recorded during the initial bootstrap (2026-12-11). Updated whenever a tool is
installed or upgraded.

## Machine

| Item | Value |
|------|-------|
| OS | Windows 11 (x64) |
| CPU | Intel Core i7-13500HX |
| RAM | 16 GB |
| GPU | NVIDIA GeForce RTX 5060 Laptop GPU, 8151 MiB, driver 610.74 |
| Disk free | ~117 GB on C: |
| Shell used by tooling | Git Bash (MSYS2) |

## Tools

| Tool | Version | Notes |
|------|---------|-------|
| git | 2.56.0.windows.2 | `user.name` = Rameshwor Poudel |
| gh | 2.106.0 | authenticated as `Rameshwor34`, scopes: gist, read:org, repo, workflow |
| Python | 3.12.10 (and 3.14.5 via launcher) | project uses 3.12 in `.venv` |
| winget | 1.30.320 | package installer |
| docker | present (Docker Desktop) | optional, used for container checks |
| nvidia-smi | present | GPU 8151 MiB |
| ollama | present | optional, used for GraphRAG summaries |
| CMake | 4.4.4 | used by the C++ HNSW build |
| MSVC | Visual Studio 2022 Build Tools, MSVC 19.44 (x64) | builds the C++ HNSW core; found at `C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools` |
| pybind11 | 3.1.0 (in `.venv`) | CMake config used by `scripts/build_cpp.py` |

## Building the C++ core

The extension is optional. With MSVC present, build it from a shell that has the
compiler on `PATH` (or let CMake pick the Visual Studio generator):

```bash
python scripts/build_cpp.py            # configure, build, copy the .pyd, probe
python -c "from neuralsearch.hnsw import available_backends; print(available_backends())"
# ['cpp', 'python']
```

The `.pyd` lands in `src/neuralsearch/` and is gitignored. Without it the
selector falls back to the pure-Python HNSW, and every result record names the
backend that produced it (`own-hnsw-cpp` or `own-hnsw-python`).

## Setup script

`python scripts/dev.py install` creates `.venv` and installs the package with
its extras on any platform. On this machine the RTX 5060 (sm_120) needs the
CUDA 12.8 PyTorch build:
`python scripts/dev.py install --torch-index https://download.pytorch.org/whl/cu128`.
[`scripts/install_env.sh`](../scripts/install_env.sh) does the same from bash
and reads `TORCH_INDEX` and `EXTRAS` from the environment.
