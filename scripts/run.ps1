# One-command run on Windows (PowerShell + Docker Desktop): build the pinned image, run offline.
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)
if (-not (Get-Command docker -ErrorAction SilentlyContinue)) {
    Write-Host "Docker is not installed or not on PATH. Install Docker Desktop (https://www.docker.com/products/docker-desktop/),"
    Write-Host "start it, open a new terminal and re-run .\scripts\run.ps1. Without Docker: 'uv run illiquidiq run-all --out out'."
    exit 1
}
$sha = (git rev-parse --short HEAD 2>$null); if (-not $sha) { $sha = "unknown" }
docker build --build-arg GIT_SHA=$sha -t illiquidiq .
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
New-Item -ItemType Directory -Force out | Out-Null
docker run --rm --network none -v "${PWD}/out:/app/out" illiquidiq @args
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Done. Open out\report.html"
