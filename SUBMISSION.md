**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** Harshavardhan R
**Institution & Roll Identifier:** VIT | <ROLL_NUMBER>
**GitHub Repository Link:** <REPO_URL>
**Target Commit Hash:** <COMMIT_SHA>

## 1. Problem Definition

Most Indian corporate bonds rarely trade, so prices must be inferred. For every bond and date we need a point valuation plus an interval whose stated confidence actually holds, and a signal when evidence is thin.

## 2. Solution Approach with use case

A desk values 1,700 bonds at end of day:
1. Load issuers, bonds, G-sec curves, trades; bad rows are rejected with a reason code.
2. Clean the tape: recompute yields, drop fat-fingers, VWAP same-day trades.
3. Predict the **spread** (not price) from own, issuer and comparable history, strictly before the valuation date.
4. Calibrate 80/90/95 % intervals with conformal prediction; convert to yield and price.
5. Each row gets flags (`NO_OWN_HISTORY`, `OOD_FEATURE`, …) and an A–D grade.

Trade-offs: spread target (removes the known rate level); synthetic market with known truth (no public tape) plus a same-schema loader for real files.

## 3. User Interface Design

`make run` → `out/report.html`: offline interactive bond explorer (bands, flags, risk table), six plots; `valuations.parquet`, `metrics.json`. Typer CLI (`generate/train/value/evaluate/run-all/price`); optional `POST /value`.

## 4. System Architecture & Technical Approach

Layers: `core` (pure bond math) ← `data` ← `features` ← `models` ← `engine` ← `eval` ← `cli`.

- **Pricing:** street convention, `P = Σ CFₖ/(1+y/f)^(k+w)`; 5 day counts, EOM, stubs, amortising, step-up, record dates. Brent solver on a bracket; `CashflowMatrix` prices bonds as one padded numpy expression.
- **Model:** 7 LightGBM quantile models on `spread − anchor` (anchor = index-adjusted last trade / issuer / comparables), so level shifts pass through trees.
- **Uncertainty:** CQR, `Q = E₍⌈(n+1)(1−α)⌉₎`; Mondrian per rating × liquidity, falling back unless the group has ≥50 points **and** ≥10 issuers; ACI `αₜ₊₁ = αₜ + γ·nₜ·(α − errₜ)` online.
- **Why:** LightGBM handles mixed/missing features in seconds; conformal gives a distribution-free finite-sample guarantee.

## 5. Invariants, Concurrency & Edge Conditions

18 invariants, each a test (`make test-invariants`): price monotone in yield; price→yield→price round-trip < 1e-8; dirty = clean + accrued; principal sums to face; analytic duration/convexity = bumps (1e-6); **no look-ahead** (future trades/curves/ratings perturbed → identical features); lo ≤ point ≤ hi, 80 ⊆ 90 ⊆ 95, price bounds = swapped spread bounds; coverage ≥ 1−α−3σ; byte-identical reruns; row accounting; disjoint issuer splits; finite outputs. Edge cases: 30/360 on the 31st, leap-year ISDA, stubs, settle on coupon/record date, negative/distressed spreads, empty files, stale curves. QuantLib parity on 1,000 bonds; 10 hand-derived golden bonds. 169 tests; 98 % coverage (core 99 %). Single-process batch; fixed LightGBM threads.

## 6. Empirical Benchmarks & Performance Metrics

`configs/fast.yaml`: 500 issuers, 1,675 bonds, 375 days, 72k trades, seed 20261206; 100 held-out issuers. i7-6820HQ, 8 threads, 32 GB, Python 3.11.

| Fair-value MAE vs true spread (bps) | GBM+conformal | Last trade | Matrix |
|---|---|---|---|
| MAE (95 % issuer-bootstrap CI) | **24.1** [22.1, 26.2] | 32.9 | 47.5 |

| Coverage on held-out trades | 80 % | 90 % | 95 % |
|---|---|---|---|
| Exchangeable (n = 7,028) | 0.809 | 0.905 | 0.953 |
| Test period incl. stress, ACI (n = 2,844) | 0.797 | 0.899 | 0.946 |

- Stress (+150 bp shock): shock-week 90 % coverage static 0.33 → ACI 0.77; rolling coverage recovers in 9 vs 22 trading days.
- Worst Mondrian-group gap 0.036 (pooled 0.064). Width–error Spearman 0.39; never-traded bonds get 40 % wider intervals.
- Runtime: run 33 s (train 13.6 s). Pricing 1.3 M bonds/s vectorised (10–17× scalar), 1,000-bond batch p50 0.75 ms; engine ≈3,000 valuations/s.

## 7. Trade-Off Analysis & Scalability Limits

float64 over Decimal (1e-12 error ≪ 0.01 bp tick, vectorisable); batch CLI over a live service (fits the 3-minute budget). At 10× (50k bonds, 2M trades): the (bond × date) as-of joins and per-row pricing-state build dominate memory/CPU → incremental daily features, DuckDB/Polars as-of joins, partition by rating band; train quantile models nightly in parallel; serve end-of-day marks from a cache, recomputing only bonds with new trades.

## 8. AI Assistance Audit Log

Tool: Claude Code (Anthropic) for scaffolding, implementation and tests; core math checked against hand calculations and QuantLib. Log: `docs/ai_audit_log.md`.

- **Solver bug:** the AI's vectorised Newton/bisection solver overwrote converged roots with a bisection step (strict `newton > a` failed on the bracket edge), mispricing zero-coupons by ~230 bp. Caught when `PRICE_YIELD_MISMATCH` jumped after a refactor; scalar Brent disagreed. Fixed; regression test added.
- **Mondrian flaw:** groups sized by rows let 8-issuer HY groups calibrate on correlated scores; Mondrian was worse than pooled. Fixed with an issuer minimum.
- **ACI flaw:** a once-per-day update was ~25× too slow; switched to per-outcome steps.
- **Overflow:** `int16` MultiIndex codes overflowed a dedupe key.
