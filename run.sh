#!/usr/bin/env bash
# One-command run without `make` (Linux / macOS): build the pinned image, run offline.
set -euo pipefail
cd "$(dirname "$0")"
docker build --build-arg GIT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)" -t illiquidiq .
mkdir -p out
docker run --rm --network none --user "$(id -u):$(id -g)" -v "$PWD/out:/app/out" illiquidiq "$@"
echo "Done. Open out/report.html"
