"""Property tests for pricing-core invariants INV-01 .. INV-09."""

from __future__ import annotations

from datetime import date, timedelta

import pytest
from hypothesis import HealthCheck, assume, given, settings
from hypothesis import strategies as st

from illiquidiq.core import (
    Calendar,
    DayCount,
    NoYieldSolution,
    accrued_interest,
    build_cashflows,
    clean_price_from_yield,
    coupon_dates,
    dirty_price_from_yield,
    pricing_state,
    remaining_cashflows,
    risk_measures,
    year_fraction,
    yield_from_clean_price,
)
from tests.strategies import bond_specs, settle_dates, yields

CAL = Calendar()
PROFILE = settings(
    max_examples=200,
    derandomize=True,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large],
)


@PROFILE
@given(spec=bond_specs(), data=st.data(), y1=yields(), y2=yields())
def test_inv01_price_decreases_in_yield(spec, data, y1, y2) -> None:  # type: ignore[no-untyped-def]
    """INV-01: y1 < y2 => P(y1) > P(y2)."""
    assume(abs(y1 - y2) > 1e-6)
    cfs = build_cashflows(spec, CAL)
    s = data.draw(settle_dates(spec))
    lo, hi = sorted((y1, y2))
    assert dirty_price_from_yield(spec, cfs, s, lo) > dirty_price_from_yield(spec, cfs, s, hi)


@PROFILE
@given(spec=bond_specs(), data=st.data(), y=st.floats(-0.02, 0.30))
def test_inv02_round_trip(spec, data, y) -> None:  # type: ignore[no-untyped-def]
    """INV-02: price -> yield -> price within 1e-8 per 100 face."""
    cfs = build_cashflows(spec, CAL)
    s = data.draw(settle_dates(spec))
    p = clean_price_from_yield(spec, cfs, s, y)
    assume(p > 1e-3)
    try:
        y_back = yield_from_clean_price(spec, cfs, s, p)
    except NoYieldSolution:  # pragma: no cover - would be a failure below
        pytest.fail("round trip lost the root")
    assert abs(clean_price_from_yield(spec, cfs, s, y_back) - p) < 1e-8


@PROFILE
@given(spec=bond_specs(), data=st.data(), y=yields())
def test_inv03_dirty_is_clean_plus_accrued(spec, data, y) -> None:  # type: ignore[no-untyped-def]
    """INV-03: dirty = clean + accrued within 1e-10."""
    cfs = build_cashflows(spec, CAL)
    s = data.draw(settle_dates(spec))
    dirty = dirty_price_from_yield(spec, cfs, s, y)
    clean = clean_price_from_yield(spec, cfs, s, y)
    assert abs(dirty - (clean + accrued_interest(spec, cfs, s))) < 1e-10


@PROFILE
@given(spec=bond_specs(allow_zero=False), data=st.data())
def test_inv04_accrued_bounds(spec, data) -> None:  # type: ignore[no-untyped-def]
    """INV-04: 0 <= accrued < full coupon of the period; zero on coupon dates."""
    cfs = build_cashflows(spec, CAL)
    s = data.draw(settle_dates(spec))
    acc = accrued_interest(spec, cfs, s)
    cur = remaining_cashflows(cfs, s)[0]
    assert acc >= 0.0
    assert acc < cur.coupon + 1e-12 or cur.coupon == 0.0
    for cf in cfs[:-1]:
        if cf.accrual_end > spec.issue_date:
            assert accrued_interest(spec, cfs, cf.accrual_end) == 0.0
            break


@PROFILE
@given(spec=bond_specs())
def test_inv05_principal_sums_to_face(spec) -> None:  # type: ignore[no-untyped-def]
    """INV-05: principal flows sum to face; outstanding never negative."""
    cfs = build_cashflows(spec, CAL)
    assert abs(sum(cf.principal for cf in cfs) - spec.face) < 1e-9
    assert all(cf.outstanding >= -1e-12 for cf in cfs)


@PROFILE
@given(spec=bond_specs())
def test_inv06_schedule_increasing_ends_at_maturity(spec) -> None:  # type: ignore[no-untyped-def]
    """INV-06: schedule dates strictly increase and end at maturity."""
    sched = [u for u, _ in coupon_dates(spec, CAL)]
    assert all(a < b for a, b in zip(sched, sched[1:], strict=False))
    assert sched[-1] == spec.maturity_date and sched[0] == spec.issue_date


@PROFILE
@given(
    d=st.dates(date(2000, 1, 1), date(2060, 1, 1)),
    a=st.integers(0, 4000),
    b=st.integers(0, 4000),
    dc=st.sampled_from(list(DayCount)),
)
def test_inv07_year_fraction(d, a, b, dc) -> None:  # type: ignore[no-untyped-def]
    """INV-07: yf(d, d) = 0, non-negative, additive for ACT/365F."""
    m, e = d + timedelta(days=a), d + timedelta(days=a + b)
    assert year_fraction(d, d, dc) == 0.0
    assert year_fraction(d, e, dc) >= 0.0
    lhs = year_fraction(d, e, DayCount.ACT365F)
    assert abs(lhs - year_fraction(d, m, DayCount.ACT365F) - year_fraction(m, e, DayCount.ACT365F)) < 1e-12


@PROFILE
@given(spec=bond_specs(), data=st.data(), y=st.floats(0.0, 0.30))
def test_inv08_macaulay_bounded_by_maturity(spec, data, y) -> None:  # type: ignore[no-untyped-def]
    """INV-08: Macaulay duration <= time to final flow; equal for zero-coupon bonds."""
    cfs = build_cashflows(spec, CAL)
    s = data.draw(settle_dates(spec))
    st_ = pricing_state(spec, cfs, s)
    t_last = float(st_.exponents[-1]) / st_.freq
    mac = risk_measures(spec, cfs, s, y).macaulay
    assert mac <= t_last + 1e-12
    if spec.is_zero:
        assert abs(mac - t_last) < 1e-12


@PROFILE
@given(spec=bond_specs(), data=st.data(), y=st.floats(0.0, 0.25))
def test_inv09_analytic_risk_matches_bumps(spec, data, y) -> None:  # type: ignore[no-untyped-def]
    """INV-09: analytic modified duration and convexity agree with 1 bp bumps to 1e-6 relative.

    Five-point stencils (bump h = 1 bp) remove the O(h^2) truncation error that a
    plain central difference would leave for long-duration bonds.
    """
    cfs = build_cashflows(spec, CAL)
    s = data.draw(settle_dates(spec))
    h = 1e-4

    def p(dy: float) -> float:
        return dirty_price_from_yield(spec, cfs, s, y + dy)

    p0 = p(0.0)
    d1 = (8 * (p(h) - p(-h)) - (p(2 * h) - p(-2 * h))) / (12 * h)
    d2 = (-p(2 * h) + 16 * p(h) - 30 * p0 + 16 * p(-h) - p(-2 * h)) / (12 * h * h)
    r = risk_measures(spec, cfs, s, y)
    assert abs(r.modified - (-d1 / p0)) <= 1e-6 * max(1.0, r.modified)
    assert abs(r.convexity - d2 / p0) <= 1e-6 * max(1.0, r.convexity)
