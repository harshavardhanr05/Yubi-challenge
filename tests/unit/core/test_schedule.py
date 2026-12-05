from datetime import date

from illiquidiq.core import BDC, BondSpec, Calendar, DayCount, build_cashflows, coupon_dates


def _spec(**kw: object) -> BondSpec:
    base: dict[str, object] = dict(
        isin="INE000000001",
        issue_date=date(2025, 1, 31),
        maturity_date=date(2027, 1, 31),
        coupon_rate=0.08,
        coupon_freq=4,
        day_count=DayCount.ACTACT_ICMA,
    )
    base.update(kw)
    return BondSpec(**base)  # type: ignore[arg-type]


def test_month_end_issue_with_eom_rule() -> None:
    """EC-20: 31 Jan issue, quarterly, EOM: 30 Apr, 31 Jul, 31 Oct, 31 Jan."""
    sched = [u for u, _ in coupon_dates(_spec(), Calendar())]
    assert sched[:5] == [
        date(2025, 1, 31),
        date(2025, 4, 30),
        date(2025, 7, 31),
        date(2025, 10, 31),
        date(2026, 1, 31),
    ]
    assert sched[-1] == date(2027, 1, 31)


def test_eom_rule_off_for_non_month_end_maturity() -> None:
    sched = [
        u
        for u, _ in coupon_dates(
            _spec(issue_date=date(2025, 2, 28), maturity_date=date(2027, 2, 28), coupon_freq=2), Calendar()
        )
    ]
    assert date(2025, 8, 31) in sched  # Feb 28 2027 is a month end -> EOM keeps 31 Aug
    sched2 = [
        u
        for u, _ in coupon_dates(
            _spec(issue_date=date(2025, 2, 28), maturity_date=date(2028, 2, 28), coupon_freq=2), Calendar()
        )
    ]
    assert date(2025, 8, 28) in sched2  # Feb 28 2028 is not a month end (leap year)


def test_weekend_coupon_payment_rolled_accrual_unadjusted() -> None:
    """EC-19: a Saturday coupon pays Monday (FOLLOWING) but accrual stays unadjusted."""
    spec = _spec(issue_date=date(2024, 5, 31), maturity_date=date(2027, 5, 31), coupon_freq=1)
    pairs = coupon_dates(spec, Calendar())
    sat = [(u, a) for u, a in pairs if u == date(2025, 5, 31)][0]
    assert sat[1] == date(2025, 6, 2)
    cf = [c for c in build_cashflows(spec, Calendar()) if c.accrual_end == date(2025, 5, 31)][0]
    assert cf.pay_date == date(2025, 6, 2)
    assert cf.coupon == 8.0  # full regular ICMA coupon despite the roll


def test_short_first_coupon_uses_notional_period() -> None:
    """EC-23: short stub accrues over a notional regular period (ICMA)."""
    spec = _spec(issue_date=date(2025, 6, 1), maturity_date=date(2028, 3, 15), coupon_freq=2)
    cfs = build_cashflows(spec, Calendar())
    first = cfs[0]
    assert (first.accrual_start, first.accrual_end) == (date(2025, 6, 1), date(2025, 9, 15))
    assert first.ref_start == date(2025, 3, 15)
    expected = 0.08 * 100 * (date(2025, 9, 15) - date(2025, 6, 1)).days / (2 * 184)
    assert abs(first.coupon - expected) < 1e-12


def test_explicit_long_first_coupon() -> None:
    """EC-24: first_coupon_date more than one period after issue forms a long first period."""
    spec = _spec(
        issue_date=date(2024, 11, 1),
        maturity_date=date(2028, 3, 15),
        coupon_freq=2,
        first_coupon_date=date(2025, 9, 15),
    )
    cfs = build_cashflows(spec, Calendar())
    assert (cfs[0].accrual_start, cfs[0].accrual_end) == (date(2024, 11, 1), date(2025, 9, 15))
    head = (date(2025, 3, 15) - date(2024, 11, 1)).days / (2 * (date(2025, 3, 15) - date(2024, 9, 15)).days)
    assert abs(cfs[0].coupon - 8.0 * (head + 0.5)) < 1e-12
    assert cfs[1].accrual_start == date(2025, 9, 15)


def test_zero_coupon_schedule_and_dates_increase() -> None:
    spec = _spec(coupon_rate=0.0, coupon_freq=0, pay_bdc=BDC.UNADJUSTED)
    assert coupon_dates(spec, Calendar()) == [(spec.issue_date, spec.issue_date), (spec.maturity_date,) * 2]
