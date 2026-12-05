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
