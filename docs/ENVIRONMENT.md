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
| CMake | installed via pip (`cmake`) | used by the M3 C++ core build |
| MSVC | not installed | C++ core built with MinGW/`cl` if available, else pure-Python fallback behind the same API |

## Setup script

`scripts/install_env.sh` creates `.venv`, installs the CUDA 12.8 PyTorch build
needed by the RTX 5060 (sm_120), then the rest of the stack. Logs go to
`install.log` (ignored by git).
