"""Hypothesis strategies shared by the property tests."""

from __future__ import annotations

from datetime import date, timedelta

from hypothesis import strategies as st

from illiquidiq.core import BDC, BondSpec, DayCount

DAY_COUNTS = list(DayCount)


@st.composite
def bond_specs(draw: st.DrawFn, *, allow_zero: bool = True, allow_amort: bool = True) -> BondSpec:
    freq = draw(st.sampled_from([0, 1, 2, 4, 12] if allow_zero else [1, 2, 4, 12]))
    issue = date(2015, 1, 1) + timedelta(days=draw(st.integers(0, 3650)))
    tenor_days = draw(st.integers(40, 40 * 365))
    maturity = issue + timedelta(days=tenor_days)
    coupon = 0.0 if freq == 0 else draw(st.floats(0.0, 0.20))
    dc = draw(st.sampled_from(DAY_COUNTS))
    amort: tuple[tuple[date, float], ...] = ()
    if allow_amort and freq and draw(st.booleans()) and tenor_days > 3 * 365:
        k = draw(st.integers(2, 4))
        step = tenor_days // (k + 1)
        dates = [issue + timedelta(days=step * (i + 1)) for i in range(k - 1)] + [maturity]
        fracs = [round(1.0 / k, 6)] * (k - 1)
        fracs.append(1.0 - sum(fracs))
        amort = tuple(zip(dates, fracs, strict=True))
    return BondSpec(
        isin="INE000000001",
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=coupon,
        coupon_freq=freq,
        day_count=dc,
        pay_bdc=draw(st.sampled_from(list(BDC))),
        amortization=amort,
    )


def settle_dates(spec: BondSpec) -> st.SearchStrategy[date]:
    span = (spec.maturity_date - spec.issue_date).days
    return st.integers(0, span - 1).map(lambda d: spec.issue_date + timedelta(days=d))


def yields() -> st.SearchStrategy[float]:
    return st.floats(-0.02, 0.40)
