# AI assistance audit log

Raw notes that feed SUBMISSION.md section 8. Each entry: what the AI produced, what
was wrong, how it was caught, and the fix.

Tools used: Claude Code (Anthropic) as a coding assistant in VS Code for
scaffolding, implementation and test drafting. All core math was reviewed against
hand calculations, QuantLib parity and the golden set.

## 1. Wrong expectation for a distressed yield (core/solver tests)

- **Produced:** a test asserting that a clean price of 20 on a 5.4-year 7.75 % bond
  needs the solver bracket widened past 100 % yield.
- **Wrong:** the true yield is about 55.6 %, inside the initial `[-5 %, 100 %]`
  bracket. The AI guessed the magnitude instead of computing it.
- **Caught by:** the test failing against the (correct) solver.
- **Fix:** checked `P(y = 100 %) > 4` first, then used a price of 4 to exercise the
  widening branch; kept price 20 as a plain distressed case.

## 2. QuantLib parity harness reused a stale day counter

- **Produced:** a smoke script that built `ActualActual(ISMA, schedule)` once and
  reused it inside the loop over coupon frequencies.
- **Wrong:** for frequencies 2/4/12 the day counter carried the annual schedule, so
  QuantLib's accrued looked 0.02 off, which suggested a bug in our ICMA code.
- **Caught by:** a hand calculation (8.25 × 129 / (2 × 184) = 2.891984) that agreed
  with our engine, not with the harness.
- **Fix:** construct the day counter per bond from that bond's schedule.

## 3. Swapped Schedule arguments in the parity test

- **Produced:** `ql.Schedule(..., cal, ql.Unadjusted, bdc, ...)`.
- **Wrong:** QuantLib's order is `(convention, terminationDateConvention)`, so only
  the maturity date was rolled; intermediate payment dates looked wrong.
- **Caught by:** the parity test failing on a Saturday coupon.
- **Fix:** pass the convention in both positions.

## 4. 30/360 street price vs QuantLib on the 31st (convention, not a bug)

- **Observed:** prices differed by about 0.02 for 30/360 bonds with coupons on the 31st
  (EOM schedules) or with settlement on the 31st.
- **Diagnosis:** QuantLib discounts on 30/360 times from settlement to each payment
  date; with Bond Basis the D2 = 31 rule adds a day, so those times are not exactly
  `(k + w) / f`. On a 31st settlement, accrued (30/30) + remaining (1/30) exceed one
  period. SRS 7.2 specifies the street `(k + w) / f` exponents.
- **Fix:** parity compares prices only where both conventions coincide (ICMA; 30/360
  with coupon days ≤ 28 and settlement not on the 31st). Accrued parity still covers
  every case. The difference is documented in the parity test docstring.

## 5. Vectorised yield solver replaced converged roots (real bug)

- **Produced:** an active-set Newton/bisection solver that retires a row when
  `|P(y) - target| < 1e-12`, after computing the next step.
- **Wrong:** at convergence the Newton step lands exactly on the bracket edge `a`
  (just set to the current `y`), so the strict test `newton > a` failed and a
  bisection step `(a + b) / 2` overwrote the converged root. It was then retired
  as "done". Zero-coupon bonds came back about 230 bp off.
- **Caught by:** the cleaning stage's `PRICE_YIELD_MISMATCH` count jumping from 1 to
  6 after a performance refactor; the scalar Brent solver disagreed on those rows.
- **Fix:** a converged row keeps its current yield; the bracket test is inclusive.
  Regression test `test_vector_solver_keeps_converged_root_for_zero_coupon`.

## 6. Integer overflow in a de-duplication key (real bug)

- **Produced:** `codes[0] * (n_levels + 1) + codes[1]` to build one key per
  `(isin, settlement date)` from a pandas `MultiIndex`.
- **Wrong:** MultiIndex codes are `int16` for small level counts, so the product
  overflowed and unrelated trades shared a pricing state (19,508 false
  `PRICE_YIELD_MISMATCH` warnings).
- **Caught by:** the cleaning summary log line.
- **Fix:** cast codes to `int64` before combining.

## 7. Mondrian groups sized by rows, not by independent issuers (design flaw)

- **Produced:** the SRS rule "fall back when a group has under 50 calibration points",
  implemented literally as a row count.
- **Wrong:** calibration scores are strongly correlated within an issuer (shared
  hidden issuer effect), so a HY group with 300 rows from about 8 issuers had a noisy
  conformal quantile. Mondrian then did *worse* than pooled calibration on HY_NR
  (worst-group 90 % gap 0.073 vs 0.064), failing FR-16.
- **Caught by:** the per-group Wilson table in the backtest report.
- **Fix:** a group also needs `min_group_issuers` (10) distinct issuers, otherwise it
  falls back to the parent band, then the pool. The gap fell to 0.036 on the Windows dev machine (0.044 in the Linux container; LightGBM differs slightly across platforms).

## 8. ACI updated once per day instead of once per outcome (design flaw)

- **Produced:** `alpha_t += gamma * (alpha - err_t)` applied once per trading day
  with that day's error rate.
- **Wrong:** Gibbs & Candès' guarantee and step size are per observation. With about
  25 test trades a day, the daily update was about 25x too slow: ACI recovered no
  faster than static CQR after the +150 bp shock (22 trading days each; shock-week
  coverage 35 % vs 33 %).
- **Caught by:** the gamma-sensitivity table, which showed almost no response to gamma.
- **Fix:** apply the step once per outcome in the daily batch
  (`alpha += gamma * n_t * (alpha - err_t)`), still using only days before t.
  ACI recovery dropped to 9 trading days and shock-week coverage rose to 77 %.

## 9. Schema validation accepted non-finite numbers and absurd record windows (missing guard)

- **Produced:** `parse_float` converted strings with `float()` and returned numbers
  unchanged; `record_days` had only a lower bound. Both passed the "row accepted"
  tests the AI wrote, because those tests used sensible bad values (negative coupon,
  malformed date), not hostile ones.
- **Wrong:** `"1e999"` (inf) as a curve tenor reached `PchipInterpolator`
  (`ValueError: x must contain only finite values`) and `record_days = 10**18`
  reached `timedelta` (`OverflowError`). One bad row killed the whole batch, which
  violates NFR-05.
- **Caught by:** a seeded fuzz test (`tests/integration/test_fuzz_corruption.py`)
  that overwrites 3 % of every table's cells with garbage and runs validation plus
  valuation; it failed on the first seed.
- **Fix:** reject NaN/inf in `parse_float` (`SCHEMA_BAD_TYPE`), treat a NaN optional
  trade yield as missing, and bound `record_days` to [0, 366] (`RANGE_VIOLATION`).
  The fuzz test passes for the committed seeds and for a 20-seed, 6 % sweep.

## 10. Broadcasting bug in the new spread generator (shape error)

- **Produced:** `beta[:, None] * (1 + tenor_beta * log1p(ttm)) * m[None, :]`, when `beta`
  is already (bonds, days) because it is built from the per-day rating path.
- **Wrong:** the extra axis broadcast to (1675, 1675, 375): a 7.8 GiB allocation and a crash
  on the first smoke test, instead of a silent wrong answer only because it was so large.
- **Fix:** drop the `[:, None]`; smoke-test every new generator term on the fast config
  before wiring it into the pipeline.

## 11. Test fixtures that assumed an independent, dense tape

- **Produced:** helpers that picked "the busiest day" and used its first three rows as three
  different bonds, and a tiny-market stress test that needed more than 20 shock-week trades.
- **Wrong:** the bursty, thinner tape puts two trades of one bond on a busy day (the VWAP
  of 150 and -50 bp is 50 bp) and the stress drought leaves 12 shock-week trades.
- **Caught by:** four existing tests failing right after the generator change.
- **Status:** the stress-test sample size was fixed in `configs/test.yaml` (no drought in the
  tiny market). The remaining test edits were not applied without review; see the hand-off.

## 12. GUI latency that was not the engine

- **Produced:** a GUI whose every call took two seconds; the AI first suspected the engine.
- **Wrong:** profiling showed 9 ms for the pricing call. The client resolved `localhost` to
  IPv6, the server listened on IPv4 only, and every request paid a two-second fallback.
- **Fix:** documented and printed `127.0.0.1` URLs; slider moves are served from the cached
  history without any server call; first-use caches are warmed at start-up.
