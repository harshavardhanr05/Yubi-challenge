**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration
**Candidate Name:** Harshavardhan R
**Institution & Roll Identifier:** VIT-Chennai | 23BDS1044
**GitHub Repository Link:** <REPO_URL>
**Target Commit Hash:** <COMMIT_SHA>

## 1. Problem Definition

Most Indian corporate bonds rarely trade, so prices must be inferred. For every bond and date we need a point valuation plus an interval whose stated confidence actually holds, and a signal when evidence is thin.

## 2. Solution Approach with use case

A desk values 2,700 bonds at end of day:

1. Load and validate inputs; bad rows get a reason code.
2. Clean the tape: recompute yields, drop fat-fingers, VWAP same-day trades.
3. Predict the **spread** (not price) from own, issuer, sector and comparable history, strictly before the valuation date.
4. Calibrate 80/90/95 % intervals with conformal prediction; convert to yield and price.
5. Each row gets flags (`NO_OWN_HISTORY`, `OOD_FEATURE`, …) and an A–D grade.

Trade-offs: spread target (removes the rate level); a synthetic market with known truth (no public tape), made deliberately hard (fat tails, sector shocks, credit events, spread-leads-rating, thin tape), plus a real-file loader.

## 3. User Interface Design

`make ui` opens the offline **Valuation Studio** (127.0.0.1:8000): any bond and date with intervals, grade and flag reasons; a spread-shock slider that reprices; **valuation of a never-traded bond from a term sheet**; evidence tab. `make run` writes `out/report.html` (bond explorer, seven plots), `valuations.parquet`, `metrics.json`.

## 4. System Architecture & Technical Approach

Layers: `core` (pure bond math) ← `data` ← `features` ← `models` ← `engine` ← `eval` ← `cli`/`ui`.

- **Pricing:** street convention, `P = Σ CFₖ/(1+y/f)^(k+w)`; 5 day counts, EOM, stubs, amortising, step-up, record dates; Brent solver; vectorised `CashflowMatrix`.
- **Model:** 7 LightGBM quantile models on `spread − anchor` (index-adjusted last trade / issuer / comparables), plus a sector-residual index that sees sector shocks.
- **Uncertainty:** CQR, `Q = E₍⌈(n+1)(1−α)⌉₎`; Mondrian per rating × liquidity with parent fallback (≥50 points **and** ≥10 issuers); ACI `αₜ₊₁ = αₜ + γ·nₜ·(α − errₜ)` online.

## 5. Invariants, Concurrency & Edge Conditions

18 invariants, each a test (`make test-invariants`): pricing (monotone, round-trip, dirty = clean + accrued, duration = bumps); **no look-ahead** (perturbed future data → identical features); lo ≤ point ≤ hi, 80 ⊆ 90 ⊆ 95, price bounds = swapped spread bounds; coverage ≥ 1−α−3σ; byte-identical reruns; row accounting; disjoint issuer splits. Adversarial: a seeded **fuzz test** corrupts 3 % of every table (batch continues); seven **frozen-model scenarios** (below); 30/360 on the 31st, leap-year ISDA, stubs, record dates, stale curves. QuantLib parity on 1,000 bonds; 10 golden bonds.

## 6. Empirical Benchmarks & Performance Metrics

`configs/fast.yaml`: 800 issuers, 2,725 bonds, 375 days, 95k trades; 160 held-out issuers. Docker (WSL2), 8 threads.

| Fair-value MAE vs true spread (bp) | GBM+conformal         | Last trade | Matrix |
| ---------------------------------- | --------------------- | ---------- | ------ |
| MAE (95 % issuer-bootstrap CI)     | **29.6** [27.8, 31.6] | 40.0       | 59.7   |

| Coverage of held-out trades           | 80 %  | 90 %  | 95 %  |
| ------------------------------------- | ----- | ----- | ----- |
| Exchangeable (n = 9,505)              | 0.810 | 0.905 | 0.952 |
| Test period incl. stress, ACI (3,756) | 0.801 | 0.897 | 0.949 |

- ACI recovers coverage after the shock in 15 vs 29 days; Mondrian worst-group gap 0.028 (pooled 0.079); width–error Spearman 0.45.
- Run 56 s, peak 1.0 GB, cold build 69 s. Pricing 1.6 M bonds/s (12× scalar); 1,000-bond batch p50 0.48 s.

**Frozen model on shifted markets** (MAE model / last trade / matrix; 90 % coverage frozen → ACI):

| Scenario          | MAE              | 90 % cov    |
| ----------------- | ---------------- | ----------- |
| liquidity drought | 85 / 100 / 88    | 0.64 → 0.85 |
| rate +250 bp      | 42 / 55 / 71     | 0.90 → 0.90 |

Frozen calibration degrades under shift; ACI restores most coverage; the rate shock trips `OOD_FEATURE` on every row.

## 7. Trade-Off Analysis & Scalability Limits

float64 over Decimal; batch CLI plus a thin GUI. 800 issuers over 500: on the harder market 100 test issuers made issuer-clustered coverage noisy. At 10× (50k bonds, 2M trades) as-of joins and pricing-state build dominate → incremental daily features, DuckDB/Polars joins, partition by rating band, cached marks.

## 8. AI Assistance Audit Log

Claude Code (Anthropic) for scaffolding, implementation and tests; math checked against QuantLib. Log: `docs/ai_audit_log.md` (12 entries).

- **Solver:** vectorised Newton/bisection overwrote converged roots (~230 bp zero-coupon error); caught by `PRICE_YIELD_MISMATCH`.
- **Mondrian:** 8-issuer groups calibrated on correlated scores; fixed with an issuer minimum.
- **ACI:** once-per-day update ~25× too slow; now per-outcome.
- **Validation:** `inf` tenor and `record_days = 10**18` crashed the batch; the fuzz test found both.
