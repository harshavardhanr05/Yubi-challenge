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
