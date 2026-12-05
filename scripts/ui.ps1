# Valuation Studio (browser GUI) on Windows: build the pinned image, serve on http://127.0.0.1:8000
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    Write-Host "Docker is not installed or not on PATH. Install Docker Desktop, start it and re-run .\scripts\ui.ps1."
    Write-Host "Without Docker: 'uv run illiquidiq serve --out out'."
    exit 1
}
$sha = (git rev-parse --short HEAD 2>$null); if (-not $sha) { $sha = "unknown" }
docker build --build-arg GIT_SHA=$sha -t illiquidiq .
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
New-Item -ItemType Directory -Force out | Out-Null
docker run --rm -it -p 127.0.0.1:8000:8000 -v "${PWD}/out:/app/out" illiquidiq serve --config configs/fast.yaml --host 0.0.0.0
