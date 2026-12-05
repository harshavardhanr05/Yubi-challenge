#!/usr/bin/env bash
# Valuation Studio (browser GUI) without `make`: build the pinned image, serve on http://127.0.0.1:8000
set -euo pipefail
cd "$(dirname "$0")/.."
if ! command -v docker >/dev/null 2>&1; then
  echo "Docker is not installed or not on PATH. Without Docker: uv run illiquidiq serve --out out" >&2
  exit 1
fi
docker build --build-arg GIT_SHA="$(git rev-parse --short HEAD 2>/dev/null || echo unknown)" -t illiquidiq .
mkdir -p out
docker run --rm -it -p 127.0.0.1:8000:8000 --user "$(id -u):$(id -g)" -v "$PWD/out:/app/out" illiquidiq \
  serve --config configs/fast.yaml --host 0.0.0.0
