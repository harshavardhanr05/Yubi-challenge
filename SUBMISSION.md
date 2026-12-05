**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration

**Candidate Name:** Harshavardhan R

**Institution & Roll Identifier:** VIT-Chennai | 23BDS1044

**GitHub Repository Link:** https://github.com/harshavardhanr05/Yubi-challenge

**Target Commit Hash:** <COMMIT_SHA>

## 1. Problem Definition

Most Indian corporate bonds rarely trade, so prices must be inferred. For every bond and date we need a point valuation plus an interval whose stated confidence actually holds, and a signal when evidence is thin.

## 2. Solution Approach with usecase

A desk values 2,700 bonds daily:

1. Load and validate inputs; bad rows get a reason code.
2. Clean the tape: recompute yields, drop fat-fingers, VWAP same-day trades.
3. Predict the **spread** over G-sec from own, issuer, sector and comparable history, strictly before the valuation date.
4. Calibrate 80/90/95 % intervals with conformal prediction; convert to yield and price.
5. Each row gets flags (`NO_OWN_HISTORY`, `OOD_FEATURE`, …) and an A–D grade.

Decision trade-offs and rationale:
- Spread target: removes the known rate level, so trees learn credit only.
- Synthetic market: no public tape exists and fair value needs known truth; deliberately hard (fat tails, sector shocks, credit events, thin tape); real files load via the same schema.
- Conformal over parametric bands: finite-sample guarantee, no distribution assumption.

## 3. User Interface Design wherever applicable

`make ui` opens the offline **Valuation Studio** (127.0.0.1:8000): any bond and date with intervals, grade and flag reasons; a spread-shock slider that reprices; **valuation of a never-traded bond from a term sheet**. `make run` writes `out/report.html` (bond explorer, seven plots), `valuations.parquet`, `metrics.json`.

## 4. System Architecture & Technical Approach

Layers: `core` (pure bond math) ← `data` ← `features` ← `models` ← `engine` ← `eval` ← `cli`/`ui`.

- **Pricing:** street convention, `P = Σ CFₖ/(1+y/f)^(k+w)`; 5 day counts, EOM, stubs, amortising, step-up, record dates; Brent solver; vectorised `CashflowMatrix`.
- **Model:** 7 LightGBM quantile models on `spread − anchor` (index-adjusted last trade / issuer / comparables) plus a sector-residual index.
- **Uncertainty:** CQR, `Q = E₍⌈(n+1)(1−α)⌉₎`; Mondrian per rating × liquidity, parent fallback unless ≥50 points **and** ≥10 issuers; ACI `αₜ₊₁ = αₜ + γ·nₜ·(α − errₜ)` online.
- **Why these:** trees handle mixed, missing features in seconds; conformal wraps any model; padded matrices price bonds in bulk.

## 5. Invariants, Concurrency & Edge Conditions

18 invariants, each a test (`make test-invariants`): pricing (monotone, round-trip, dirty = clean + accrued, duration = bumps); **no look-ahead**; lo ≤ point ≤ hi, 80 ⊆ 90 ⊆ 95, price bounds = swapped spread bounds; coverage ≥ 1−α−3σ; byte-identical reruns; row accounting; disjoint issuer splits. Adversarial: **fuzz test** corrupts 3 % of every table (batch continues); seven **frozen-model scenarios**; 30/360 31st, ISDA leap year, stubs, record dates, stale curves. QuantLib parity on 1,000 bonds; 10 golden bonds. Concurrency: single-process batch, fixed LightGBM threads; the GUI serialises engine calls with one lock.

## 6. Empirical Benchmarks & Performance Metrics

`configs/fast.yaml`: seed 20261206, 800 issuers, 2,725 bonds, 375 days, 95k trades; 160 held-out issuers; baselines: last trade carried, rating × tenor matrix. Docker (WSL2), 8 threads, Python 3.11.

- **Fair-value MAE vs true spread (bp):** GBM+conformal **29.6** [95 % issuer-bootstrap CI 27.8, 31.6] vs last trade 40.0 vs matrix 59.7.
- **Coverage of held-out trades at 80 / 90 / 95 %:** exchangeable (n = 9,505) 0.810 / 0.905 / 0.952; test period incl. stress, with ACI (n = 3,756) 0.801 / 0.897 / 0.949.
- ACI recovers coverage after the shock in 15 vs 29 days; Mondrian worst-group gap 0.028 (pooled 0.079); width–error Spearman 0.45.
- Run 56 s, peak 1.0 GB, cold build 69 s. Pricing 1.6 M bonds/s (12× scalar); 1,000-bond batch p50/p99 0.48/0.52 s. Calibration curves: `out/plots/reliability.png`.

**Frozen model, no retraining, on shifted markets** (MAE model / last trade / matrix; 90 % coverage frozen → ACI): liquidity drought 85 / 100 / 88, 0.64 → 0.85; rate +250 bp 42 / 55 / 71, 0.90 → 0.90.

ACI restores the coverage frozen calibration loses; the rate shock flags `OOD_FEATURE` everywhere.

## 7. Trade-Off Analysis & Scalability Limits

float64 over Decimal (speed, 1e-12 error); padded cash-flow matrices trade memory for vectorised speed; batch CLI plus a thin GUI. 800 issuers over 500: 100 test issuers made clustered coverage noisy. At 10× (50k bonds, 2M trades) as-of joins and pricing-state build dominate → incremental daily features, DuckDB/Polars joins, partition by rating band, cached marks.

## 8. AI Assistance Audit Log (Mandatory)

Claude Code (Anthropic; Opus 5.5, Sonnet 5.5) for scaffolding, code and tests; math checked against QuantLib. Log: `docs/ai_audit_log.md`.

- **Solver:** vectorised Newton/bisection overwrote converged roots (~230 bp zero-coupon error); caught by `PRICE_YIELD_MISMATCH`.
- **Mondrian:** 8-issuer groups calibrated on correlated scores; fixed with an issuer minimum.
- **ACI:** once-per-day update ~25× too slow; now per-outcome.
- **Validation:** `inf` tenor and `record_days = 10**18` crashed the batch; the fuzz test found both.
