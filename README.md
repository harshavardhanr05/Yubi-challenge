# IlliquidIQ: illiquid bond valuation with calibrated uncertainty

IlliquidIQ values bonds that rarely or never trade. For every bond and date it returns a credit spread, yield and price, plus 80/90/95 % prediction intervals whose coverage is measured, along with low-confidence flags and an A–D grade. It was built for Yubi Problem 2 (Illiquid Asset Valuation & Uncertainty Calibration).

## Quick start (graders)

The only prerequisite is Docker. Nothing else is installed on the host, and nothing is downloaded at run time.

```bash
git clone <this repo> && cd <repo>
make run
```

| Your machine | Command (pick one) |
| --- | --- |
| Linux / macOS / WSL with `make` | `make run` |
| Linux / macOS without `make` | `./run.sh` |
| Windows PowerShell + Docker Desktop | `.\run.ps1` |

It builds the image (cold build about 1–2 min: dependencies come from `uv.lock`, base images are pinned by digest, amd64 and arm64), then runs the whole pipeline with `--network none` in about 35 s. When it finishes, it prints a summary table and writes everything to `./out`. **Open `out/report.html`.**

Every push is checked by GitHub Actions (`.github/workflows/ci.yml`): lint and all tests, then `make verify` on linux/amd64 and linux/arm64. `make verify` is a clean clone, a timed cold `make run` (< 170 s), the SUBMISSION.md word count and a byte-identical rerun.

Other scenarios use the same container: `./run.sh run-all --config configs/stress.yaml --out /app/out` (double shock) or `configs/oos.yaml` (shifted market). To run without Docker, use `make run-local`, which needs [uv](https://docs.astral.sh/uv/).

`make run` generates a seeded synthetic market, validates it, trains, calibrates, values and backtests, then writes the results to `./out`.

## What appears in `out/`

| File | Contents |
| --- | --- |
| `report.html` | Self-contained report: an interactive, offline **bond explorer** at the top (pick a bond and date, spread or price view, 80/90/95 % bands, grade and flag explanations, sortable riskiest-valuations table), then metrics and plots. Open it in any browser |
| `report.md` | The same report as Markdown, with `plots/*.png` |
| `metrics.json` | Every metric of SRS 10.2: point, interval, distribution, shift, uncertainty quality, bootstrap CIs, acceptance checks |
| `valuations.parquet` | One row per (bond, date) in the SRS 5.3 schema: spreads, intervals, yields, prices, risk, flags, grade, lineage |
| `rejections.parquet` | Every rejected input row or valuation request, with its reason code |
| `timings.json` | Stage timings, throughput benchmarks and environment record |
| `models/` | Model bundle (`bundle.joblib` and a manifest carrying a SHA-256, the feature list and the config hash) |
| `data/` | The generated input tables (Parquet) and `meta.json` |

`valuations.parquet` and `metrics.json` are byte-identical across runs with the same config and seed (INV-15).

## Architecture

```mermaid
flowchart LR
  G[generate<br/>data.generator] --> V[validate<br/>data.schema / io]
  V --> C[clean tape<br/>features.trades_clean]
  C --> F[point-in-time features<br/>features.builder]
  F --> M[quantile LightGBM<br/>models.quantile_gbm]
  M --> Q[CQR + Mondrian + ACI<br/>models.conformal / aci]
  Q --> P[spread → yield → price<br/>engine.pricing_step]
  P --> FL[flags + grade<br/>engine.flags / grading]
  FL --> E[backtest + report<br/>eval.*]
  CORE[(pricing core<br/>illiquidiq.core)] -.-> C
  CORE -.-> P
```

The pipeline predicts the **spread over the G-sec curve**, not the price. Only the conformal step turns model quantiles into intervals with a coverage guarantee. The pricing core then maps spread bounds to price bounds; price falls as spread rises, so the bounds swap and coverage carries over exactly. Dependencies point one way: `core/` imports nothing from the other layers.

| Package | Responsibility |
| --- | --- |
| `illiquidiq.core` | Pure bond math: day counts (5 conventions), schedules (EOM, stubs, BDC), cash flows (bullet, zero, amortising, step-up, record date), PCHIP/Nelson-Siegel curves, street-convention pricing (scalar and vectorised), Brent and vectorised yield solvers, duration, convexity, DV01 |
| `illiquidiq.data` | Pydantic schemas with reject codes, synthetic market generator, Parquet I/O with row accounting, issuer/time splits |
| `illiquidiq.features` | Trade cleaning (yield recompute, robust z-score, VWAP), bucket indices, own/issuer history, comparables with kNN fallback, all joined strictly before `as_of` |
| `illiquidiq.models` | Baselines (last trade, matrix pricing), quantile GBM on anchor residuals, CQR with issuer-aware Mondrian fallback, per-observation ACI, model registry |
| `illiquidiq.engine` | Valuator: validate grid → features → quantiles → intervals → prices → risk → flags → grade, with invariants asserted on every output |
| `illiquidiq.eval` | Backtest (exchangeable and time-ordered), metrics, stress slices, six plots, report |
| `illiquidiq.cli` / `pipeline` | Typer CLI and run orchestration with stage timings |
| `illiquidiq.api` | Optional FastAPI `POST /value` (not part of `make run`) |

More detail: [docs/architecture.md](docs/architecture.md).

## CLI

```bash
uv sync                                                    # install from uv.lock
uv run illiquidiq run-all  --config configs/fast.yaml --out out
uv run illiquidiq generate --config configs/fast.yaml --out data/generated
uv run illiquidiq train    --config configs/fast.yaml --data data/generated --out models/
uv run illiquidiq value    --config configs/fast.yaml --data data/generated --model models/ --as-of 2026-03-31 --out out/valuations_asof.parquet
uv run illiquidiq evaluate --config configs/fast.yaml --data data/generated --model models/ --out out/
uv run illiquidiq price    --isin INE000000011 --yield 8.1 --settle 2026-03-31 --data data/generated   # pricing-core demo
```

Every command supports `--help`. Exit codes: `2` empty or missing input (`NO_INPUT_ROWS`), `3` output not writable, `4` model bundle from another config or feature list.

REST (optional): `uv sync --group api`, then `ILLIQUIDIQ_DATA=out/data ILLIQUIDIQ_MODEL=out/models uv run uvicorn illiquidiq.api.app:app` and `POST /value {"isins": [...], "as_of": "2026-03-31"}`.

## Tests and benchmarks

```bash
make test             # full suite with coverage (~170 tests, ~75 s)
make test-invariants  # the 18 system invariants (INV-01..INV-18) for the panel
make lint             # ruff + ruff format --check + mypy --strict on core/
make bench            # pricing-core and engine throughput / latency
make verify           # clean clone -> timed `make run` (< 170 s) -> word count -> determinism hashes
```

| Layer | Folder | What it proves |
| --- | --- | --- |
| Unit | `tests/unit/` | Each module, including every edge case EC-xx (named in docstrings) |
| Property | `tests/property/` | INV-01..09 over 200 hypothesis examples each (`derandomize=True`) |
| Parity | `tests/parity/` | 1,000 random bonds vs QuantLib: year fractions, schedules, accrued, prices |
| Golden | `tests/golden/` | 10 hand-derived bonds; `derive_golden.py` never imports the engine |
| Invariant | `tests/invariants/` | No look-ahead, coverage, determinism, accounting, ordering/nesting, disjoint splits, no hardcoding |
| Integration | `tests/integration/` | CLI and exit codes, stress regime, out-of-sample generator shift, uncertainty ordering |

## Configs and your own data

| Config | Universe | Use |
| --- | --- | --- |
| `configs/fast.yaml` | 500 issuers, ~1,700 bonds, 375 days, ~72k trades | `make run` |
| `configs/default.yaml` | 1,200 issuers, ~4,200 bonds, 500 days | Full benchmark |
| `configs/test.yaml` | 80 issuers, ~330 bonds, 120 days | Tests |
| `configs/stress.yaml` | fast + double shock | Stress scenario |
| `configs/oos.yaml` | new seed, ratings −1 notch, spreads +30 %, liquidity halved | Out-of-sample check |

Every threshold (flags, grades, conformal levels, look-back windows, LightGBM parameters) lives in YAML. Generator parameters live under `generator:` and only `data/generator*.py` reads them; a test enforces this. To value real data, put `issuers`, `bonds`, `curves` and `trades` (Parquet or CSV) in a folder that follows the schema in SRS §5.1, then run `train`, `value` or `evaluate` with `--data <folder>`. Bad rows are rejected with a reason code and never stop the batch.
