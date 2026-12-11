# One-command benchmark for Windows. Rebuilds the tables and plots from cache.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

$python = ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "No .venv found. Run: python -m venv .venv; .venv\Scripts\pip install -e '.[dev,dense,rerank,graph,api]'"
    exit 1
}

Write-Host "== Running benchmark (SciFact + FiQA) =="
& $python benchmarks/run_benchmark.py --all

Write-Host "== Building tables and plots =="
& $python benchmarks/report.py

Write-Host "Done. See results/TABLES.md, results/recall_qps.png, results/ablation.png"
