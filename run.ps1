# One-command run on Windows (PowerShell + Docker Desktop): build the pinned image, run offline.
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$sha = (git rev-parse --short HEAD 2>$null); if (-not $sha) { $sha = "unknown" }
docker build --build-arg GIT_SHA=$sha -t illiquidiq .
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
New-Item -ItemType Directory -Force out | Out-Null
docker run --rm --network none -v "${PWD}/out:/app/out" illiquidiq @args
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
Write-Host "Done. Open out\report.html"
