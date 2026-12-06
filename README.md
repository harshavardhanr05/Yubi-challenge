# **YUBI CHALLENGE 2: Illiquid Asset Valuation & Uncertainty Calibration**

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
| Linux / macOS without `make` | `./scripts/run.sh` |
| Windows PowerShell + Docker Desktop | `.\scripts\run.ps1` |

**Prefer clicking to reading?** `make ui` (or `./scripts/ui.sh`, `.\scripts\ui.ps1`) starts the **Valuation Studio** at <http://127.0.0.1:8000>: value any bond on any date, value a *new bond that has never traded*, drag a spread shock and watch the price move, and see the evidence tables. See [Valuation Studio](#valuation-studio-gui).

It builds the image (cold build about 1–2 min: dependencies come from `uv.lock`, base images are pinned by digest, amd64 and arm64), then runs the whole pipeline with `--network none` in about 70 s. When it finishes, it prints a summary table and writes everything to `./out`. **Open `out/report.html`.**

Every push is checked by GitHub Actions (`.github/workflows/ci.yml`): lint and all tests, then `make verify` on linux/amd64 and linux/arm64. `make verify` is a clean clone, a timed cold `make run` (< 170 s), the SUBMISSION.md word count and a byte-identical rerun.

Other scenarios use the same container: `./scripts/run.sh run-all --config configs/stress.yaml --out /app/out` (double shock) or `configs/oos.yaml` (shifted market). To run without Docker, use `make run-local`, which needs [uv](https://docs.astral.sh/uv/).

`make run` generates a seeded synthetic market, validates it, trains, calibrates, values and backtests, then writes the results to `./out`.

## Requirements checklist (Yubi brief)

| Requirement | Where it is met |
| --- | --- |
| Repository schema: `README.md`, `SUBMISSION.md`, `Dockerfile`, `src/`, `tests/` | [Repository layout](#repository-layout) below |
| 1. One-command run in under 3 minutes | `make run` (or `./scripts/run.sh`, `.\scripts\run.ps1`): measured in Docker, cold build about 70 s plus run about 56 s with `--network none` |
| 2. Strict dependency pinning | `uv.lock` plus exact `==` pins in `pyproject.toml`; Docker base images pinned by digest; `uv sync --frozen` |
| 3. Empirical proof via invariants | `make test-invariants` (18 invariants), property tests, QuantLib parity on 1,000 bonds, golden bonds, corruption fuzz test |
| 4. Dynamic and adversarial generalisation | no-hardcoding test, `configs/oos.yaml` and `configs/stress.yaml`, frozen-model scenarios in every run (see the last section) |
| 5. Codebase freeze after the cutoff | the submitted SHA is in `SUBMISSION.md`; no later commits |
| `SUBMISSION.md`: 8-section template, at most 800 words | [SUBMISSION.md](SUBMISSION.md); word count checked by `make verify` |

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

## Repository layout

```
yubi-challenge-p2/             # repository root (any name)
├── README.md                  # execution flow, run commands, architecture diagram
├── SUBMISSION.md              # 8-section write-up (at most 800 words)
├── Dockerfile                 # production container, base images pinned by digest
├── Makefile                   # run / ui / test / lint / bench / verify
├── pyproject.toml  uv.lock    # exact pinned dependencies
├── configs/                   # default, fast (make run), test, stress, oos
├── src/illiquidiq/            # core data features models engine eval ui api utils, cli.py, pipeline.py
├── tests/                     # unit property parity golden invariants integration
├── benchmarks/  docs/         # throughput benchmarks; architecture notes and AI audit log
├── scripts/                   # run/ui launchers (sh, PowerShell) for machines without make, verify.sh
└── .github/workflows/ci.yml   # lint, tests, make verify on amd64 and arm64
```

## Valuation Studio (GUI)

```bash
make ui          # Linux / macOS / WSL      (or ./scripts/ui.sh)
.\scripts\ui.ps1  # Windows PowerShell + Docker Desktop
# without Docker:  uv run illiquidiq serve --out out     then open http://127.0.0.1:8000
```

It reuses the trained run in `./out` (or trains first, about a minute) and needs no extra dependency: a standard-library web server plus one self-contained page, no internet. Three tabs:

| Tab | What you can do |
| --- | --- |
| **Value a bond** | Pick any ISIN (searchable) and drag the date: spread, yield, clean price with 80/90/95 % intervals, grade, and a plain-English reason for every flag. The history chart shows the true value (synthetic) and observed trades. A spread-shock slider reprices the bond through the pricing core. |
| **Value a new bond** | The actual illiquid-asset case: choose an issuer, describe a term sheet (tenor, coupon, frequency, day count, size, seniority) and get a fair spread, yield and price with calibrated intervals, next to the issuer's existing bonds. Nothing is stored. |
| **Evidence** | MAE against both baselines, coverage per level, and the frozen-model scenario table. |

## What was built: screenshots

Captured from a real run (`configs/fast.yaml`: 2,725 bonds, 800 issuers).

**Value a new bond** is a bond that has never traded, priced from its term sheet alone: fair spread 363 bp, price 94.18, calibrated 80/90/95 % intervals, grade C, flag `NO_OWN_HISTORY` with its reason, and the issuer's existing bonds for comparison.

![Valuation Studio, Value a new bond tab](docs/images/studio-new-bond.png)

**Value a bond** shows the point estimate, the nested intervals, the true value (synthetic) and the stress window. The spread-shock slider (+100 bp here) reprices the bond through the pricing core.

![Valuation Studio, Value a bond tab](docs/images/studio-value-bond.png)

**`out/report.html`** is the offline backtest report. Its bond explorer shows observed trades against the intervals, with a grade and the reason for each flag.

![Backtest report, bond explorer](docs/images/report-explorer.png)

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
  FL --> E[backtest + report<br/>eval.backtest / report]
  Q --> S[frozen-model scenarios<br/>eval.scenarios]
  S --> E
  FL --> U[Valuation Studio GUI<br/>ui.service / server]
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
| `illiquidiq.eval` | Backtest (exchangeable and time-ordered), metrics, stress slices, frozen-model scenario suite, seven plots, report |
| `illiquidiq.cli` / `pipeline` | Typer CLI and run orchestration with stage timings |
| `illiquidiq.ui` | Valuation Studio GUI: service layer, stdlib HTTP server, single-page front end (`illiquidiq serve`) |
| `illiquidiq.api` | Optional FastAPI `POST /value` (not part of `make run`) |

More detail: [docs/architecture.md](docs/architecture.md).

## Key equations

Notation: bond cash flows $CF_k$ at period $k$, coupon frequency $f$, yield $y$, first-period fraction $w$, G-sec curve yield $c(T)$ at time to maturity $T$.

**Pricing** (street convention, `core/pricing`; dirty = clean + accrued):

$$P_{\text{dirty}}(y)=\sum_k \frac{CF_k}{(1+y/f)^{k+w}},\qquad P_{\text{clean}}=P_{\text{dirty}}-\text{Accrued}$$

**Spread target.** The model predicts $s=y-c(T)$ in bp. A predicted spread becomes a price through $y=c(T)+s/10^4$, then $P(y)$.
Price is decreasing in yield, so swapping the spread bounds gives the price bounds and coverage carries over exactly:
$P_{lo}=P(c+s_{hi}/10^4)$ and $P_{hi}=P(c+s_{lo}/10^4)$.

**Risk** (`core/risk`, exact derivatives of the pricing function; $t_k=e_k/f$):

$$D_{\text{mac}}=\frac{\sum_k t_k\,PV_k}{P},\quad D_{\text{mod}}=\frac{D_{\text{mac}}}{1+y/f},\quad C=\frac{\sum_k PV_k\,t_k\,(t_k+1/f)}{P\,(1+y/f)^2},\quad DV01=D_{\text{mod}}\,P\,10^{-4}$$

**Quantile model.** Seven LightGBM models minimise the pinball loss at $\tau\in\{0.025,0.05,0.10,0.50,0.90,0.95,0.975\}$, with $\rho_\tau(u)=u\,(\tau-\mathbf 1[u<0])$. They predict the correction $s-\text{anchor}$, where the anchor is an index-adjusted last trade, issuer or comparable level. Trade weights are $(1+\ln(1+\text{volume}))$ times an outlier down-weight.

**Conformalised quantile regression** (`models/conformal`). With calibration scores $E_i=\max\{\hat q_{lo}(x_i)-y_i,\;y_i-\hat q_{hi}(x_i)\}$ and $Q_\alpha$ the $\lceil (n+1)(1-\alpha)\rceil$-th smallest $E_i$:

$$\big[\hat q_{lo}(x)-Q_\alpha,\;\hat q_{hi}(x)+Q_\alpha\big],\qquad \Pr\{y\in\text{interval}\}\ge 1-\alpha$$

This holds in finite samples for exchangeable data, with no distributional assumption. If the rank exceeds $n$, $Q_\alpha=\infty$ and the interval is capped and flagged.

**Mondrian groups.** $Q_\alpha$ is computed separately for each rating band × liquidity tier. A group is used only with at least 50 scores and 10 issuers, otherwise it falls back to its parent group.

**Adaptive conformal inference** (`models/aci`, online, once per observed outcome, $\gamma=0.005$):

$$\alpha_{t+1}=\alpha_t+\gamma\,n_t\,(\alpha-\text{err}_t),\qquad \text{err}_t=\mathbf 1[y_t\notin \text{interval}_t]$$

After a miss $\alpha_t$ falls, so intervals widen. After hits it rises, so they narrow, and the long-run miss rate converges to $\alpha$.

**Evaluation.**
- Fair-value error: $\text{MAE}=\frac1N\sum_i|\hat s_i-s^{\text{true}}_i|$, with an issuer-level bootstrap CI.
- Coverage: $\widehat{\text{cov}}=\frac1N\sum_i \mathbf 1[y_i\in I_i]$, tested against $1-\alpha$ with a 3σ binomial tolerance, $3\sqrt{\alpha(1-\alpha)/N}$.
- Width quality: Spearman correlation of interval width with $|\text{error}|$.

## CLI

```bash
uv sync                                                    # install from uv.lock
uv run illiquidiq run-all  --config configs/fast.yaml --out out
uv run illiquidiq generate --config configs/fast.yaml --out data/generated
uv run illiquidiq train    --config configs/fast.yaml --data data/generated --out models/
uv run illiquidiq value    --config configs/fast.yaml --data data/generated --model models/ --as-of 2026-03-31 --out out/valuations_asof.parquet
uv run illiquidiq evaluate --config configs/fast.yaml --data data/generated --model models/ --out out/
uv run illiquidiq price    --isin INE000000011 --yield 8.1 --settle 2026-03-31 --data data/generated   # pricing-core demo
uv run illiquidiq serve    --out out                                                                   # Valuation Studio GUI
```

Every command supports `--help`. Exit codes: `2` empty or missing input (`NO_INPUT_ROWS`), `3` output not writable, `4` model bundle from another config or feature list.

REST (optional): `uv sync --group api`, then `ILLIQUIDIQ_DATA=out/data ILLIQUIDIQ_MODEL=out/models uv run uvicorn illiquidiq.api.app:app` and `POST /value {"isins": [...], "as_of": "2026-03-31"}`.

## Tests and benchmarks

```bash
make test             # full suite with coverage (~210 tests, ~90 s)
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
| `configs/fast.yaml` | 800 issuers, ~2,700 bonds, 375 days, ~95k trades | `make run` |
| `configs/default.yaml` | 1,200 issuers, ~4,200 bonds, 500 days | Full benchmark |
| `configs/test.yaml` | 80 issuers, ~330 bonds, 120 days | Tests |
| `configs/stress.yaml` | fast + double shock | Stress scenario |
| `configs/oos.yaml` | new seed, ratings −1 notch, spreads +30 %, liquidity halved | Out-of-sample check |

Every threshold (flags, grades, conformal levels, look-back windows, LightGBM parameters) lives in YAML. Generator parameters live under `generator:` and only `data/generator*.py` reads them; a test enforces this. To value real data, put `issuers`, `bonds`, `curves` and `trades` (Parquet or CSV) in a folder that follows the schema in SRS §5.1, then run `train`, `value` or `evaluate` with `--data <folder>`. Bad rows are rejected with a reason code and never stop the batch.

## How realistic is the synthetic market, and does it generalise?

The generator (`data/generator*.py`, parameters only in `configs/*.yaml`) is deliberately not a clean additive formula the model could memorise. The true spread has a fat-tailed market credit factor with calm/turbulent volatility regimes, sector factors with an **uneven** stress shock (realty, NBFC and MFI gap wider; PSU barely moves), a tenor-dependent market beta, an illiquidity premium that doubles in stress, decaying idiosyncratic credit events, and spreads that **widen before a downgrade** (spread leads rating). The trade tape is thin and bursty, dries up in stress, prints at bid or offer with sellers dominating in stress, and contains stale prints, fat-fingers and heavy-tailed noise.

Generalisation is tested three ways, none of which retrains the model:

1. **Frozen-model scenarios** (`eval/scenarios.py`, `scenarios:` in the config; part of every `make run`): the trained model and calibrators are applied unchanged to freshly generated markets (new draw, weaker credit, sector shock, double stress, liquidity drought, credit-event wave, +250 bp rate shock). The report shows error against both baselines and coverage with the frozen calibration versus online ACI. Scenarios are skipped, and the skip is recorded, once 60 % of the run-time budget is spent.
2. **Out-of-sample configs** (`configs/oos.yaml`, `configs/stress.yaml`) and the shifted-generator test (EC-62).
3. **Hostile input**: a seeded fuzz test overwrites 3 % of every table with garbage; bad rows are rejected with a reason code and the batch continues (NFR-05).
