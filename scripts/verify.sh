#!/usr/bin/env bash
# Pre-submission gate (SRS 11.4): clean clone -> timed `make run` (< 170 s, cold build
# included), SUBMISSION.md <= 800 words, and determinism of valuations/metrics.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

echo "== clean clone into $TMP"
git clone --quiet "$ROOT" "$TMP/repo"
cd "$TMP/repo"

echo "== timed make run (cold build + run, network disabled at run time)"
start=$(date +%s)
make run IMAGE=illiquidiq-verify
elapsed=$(( $(date +%s) - start ))
echo "make run took ${elapsed}s"
if [ "$elapsed" -gt 170 ]; then echo "FAIL: over the 170 s budget"; exit 1; fi

echo "== SUBMISSION.md word count"
words=$(wc -w < SUBMISSION.md)
echo "SUBMISSION.md: ${words} words"
if [ "$words" -gt 800 ]; then echo "FAIL: SUBMISSION.md over 800 words"; exit 1; fi

echo "== determinism: second run must produce identical bytes"
h1=$(sha256sum out/valuations.parquet out/metrics.json)
mkdir -p out2
docker run --rm --network none --user "$(id -u):$(id -g)" -v "$PWD/out2:/app/out" illiquidiq-verify >/dev/null
h2=$( (cd out2 && sha256sum valuations.parquet metrics.json) | sed 's#  #  out/#')
if [ "$h1" != "$h2" ]; then echo "FAIL: outputs differ between runs"; echo "$h1"; echo "$h2"; exit 1; fi
echo "$h1"
echo "verify: PASS"
