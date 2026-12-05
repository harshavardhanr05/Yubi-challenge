# Architecture notes

## Data flow (`run-all`)

1. **generate**: `data.generator` builds issuers (latent issuer effect), bonds (bullet, zero, amortising, step-up, callable), daily Nelson-Siegel G-sec curves, monthly Markov rating migrations, the true spread process of SRS 7.4 with a stress jump, and a sparse noisy trade tape priced through the core.
2. **load / validate**: `data.io.load_market` validates every table row by row (pydantic). Rejections carry a code, and `rows_in = accepted + rejected` is asserted for every table.
3. **features context**: the tape is cleaned once. For each trade the core recomputes the yield from the clean price (vectorised Newton/bisection) and the spread over the trade-date curve; outliers are dropped or down-weighted by a robust z-score; same-day trades are VWAP-aggregated. Daily bucket indices are built as end-of-day values. Every cleaned row depends only on its own day's data, so cleaning once is look-ahead safe.
4. **split**: issuers 60/20/20 into train / calibration / test; the first 70 % of days for train and calibration; the last 30 % (with the stress window) is test-only.
5. **train / calibrate**: 7 LightGBM quantile models are fitted on `spread − anchor`. The anchor is the point-in-time reference: own last trade, else issuer mean, else comparables, else index, each re-levelled by the bucket index. Then CQR offsets per alpha, per Mondrian group.
6. **value / backtest**: held-out issuers. Pre-cut trade days are exchangeable with calibration (static CQR). The post-cut period runs in date order with ACI updated from each day's observed trades.
7. **evaluate**: metrics, plots and the report.

## Point-in-time rule

Every time join goes through `features.common.asof_strict`, which wraps `merge_asof(..., allow_exact_matches=False)`. Trades, bucket indices, ratings and the curve used for features all come from strictly earlier dates. `tests/invariants/test_no_lookahead.py` perturbs trades, curves and ratings dated on or after `as_of` and asserts that the features and spread intervals are unchanged. Price conversion uses the G-sec curve published on `as_of`: the curve is liquid and treated as known; if it is missing, the latest earlier curve is used and the row is flagged `CURVE_STALE`.

## Design decisions beyond the SRS

| Decision | Why |
| --- | --- |
| GBM target is `spread − anchor` | Trees cannot extrapolate beyond the training target range; a +150 bp level shift passes through the market-tracking anchor instead of being clipped |
| Mondrian group needs ≥ 10 distinct issuers as well as ≥ 50 rows | Calibration scores are correlated within an issuer; row counts overstate the effective sample size (worst-group gap 0.073 → 0.036) |
| ACI step applied per outcome in the daily batch | Matches Gibbs & Candès' per-observation step; a once-per-day step was about 25× too slow to react (recovery 22 → 9 trading days) |
| Native `lgb.train` instead of the sklearn wrapper | Avoids a scikit-learn dependency in the container |
| Width-bucketed vector pricing | Rows are grouped by power-of-two flow counts so a single 30-year monthly bond does not pad 72k rows to 360 columns (solver 26 s → 1 s) |

## Conventions and known differences

- Pricing uses the street convention `(1 + y/f)^-(k + w)`. QuantLib agrees exactly for ACT/ACT ICMA, and for 30/360 when coupons do not fall on the 31st. For ACT/365F QuantLib discounts on actual year fractions; that is a convention difference documented in the parity test.
- The EOM rule applies to calendar month-ends (QuantLib applies it to the last business day when a calendar is attached).
- Embedded options are ignored (flag `EMBEDDED_OPTION_IGNORED`); floating-rate and perpetual bonds are rejected (`OUT_OF_SCOPE_INSTRUMENT`).

## Market dynamics, scenarios and the GUI (added after the first full run)

- **Why the generator got harder.** The first generator was an additive formula (rating level + sector + tenor + size + AR(1) terms) that the gradient-boosted model could learn almost exactly. `data/generator_dynamics.py` adds the structure a real tape has: fat-tailed market factor with volatility regimes, sector factors with an uneven stress shock, decaying credit events, spread-leads-rating widening, bursty liquidity with a stress drought, bid/offer side with sell pressure in stress, and stale prints. Every parameter is in `configs/default.yaml`; setting the new knobs to zero recovers the old process. The model gets one new signal to see sector shocks: the rolling median *residual* of each sector against its rating x tenor bucket (`sector_resid`, `sector_resid_change_5d`), joined strictly before `as_of` like every other feature.
- **Why 800 issuers.** On the harder market 500 issuers left only 100 test issuers, and issuer-clustered errors made 80 % coverage land at 0.78 (inside the cluster-adjusted CI but outside the SRS row-binomial tolerance). With 160 test issuers the intervals pass at all three levels and the Mondrian gap is clearly below pooled. The extra time is the cheapest accuracy available.
- **Frozen-model scenarios** (`eval/scenarios.py`): the trained bundle is applied, unchanged, to freshly generated shifted markets. The orchestrator injects the generator function so the eval layer never imports it (NFR-04). Scenarios are skipped, with the reason recorded, after `scenarios.budget_frac` of the run budget so a slow machine still finishes inside the limit.
- **Valuation Studio** (`ui/`): `service.py` wraps the trained `Valuator` (history, what-if repricing through the pricing core, a hypothetical bond attached to an existing issuer), `server.py` is a standard-library `ThreadingHTTPServer` (no new dependency, nothing to pin), `page.py` is one self-contained page. One lock serialises engine calls; history is cached per bond. URLs use `127.0.0.1` because `localhost` can resolve to IPv6 first and add a two-second fallback.
