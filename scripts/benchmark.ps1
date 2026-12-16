# One-command benchmark for PowerShell. Rebuilds the tables and plots from cache.
# The same thing on any platform: python scripts/dev.py benchmark
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

if (-not (Test-Path ".venv")) {
    Write-Host "No .venv found. Run: python scripts/dev.py install"
    exit 1
}

python scripts/dev.py benchmark
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "Done. See results/TABLES.md, results/recall_qps.png, results/ablation.png"
