#!/usr/bin/env bash
# One-command run without `make` (Linux / macOS): build the pinned image, run offline.
set -euo pipefail
cd "$(dirname "$0")/.."
if ! command -v docker >/dev/null 2>&1; then
  echo "Docker is not installed or not on PATH. Install Docker, start it, and re-run ./scripts/run.sh." >&2
  echo "Without Docker: uv run illiquidiq run-all --out out" >&2
  exit 1
fi
docker build --build-arg GIT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)" -t illiquidiq .
mkdir -p out
docker run --rm --network none --user "$(id -u):$(id -g)" -v "$PWD/out:/app/out" illiquidiq "$@"
echo "Done. Open out/report.html"
