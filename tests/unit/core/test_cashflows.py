from datetime import date

import pytest

from illiquidiq.core import (
    BondSpec,
    Calendar,
    DayCount,
    accrued_interest,
    build_cashflows,
    clean_price_from_yield,
    dirty_price_from_yield,
    remaining_cashflows,
    risk_measures,
)

CAL = Calendar()


def _bullet(**kw: object) -> BondSpec:
    base: dict[str, object] = dict(
        isin="INE000000001",
        issue_date=date(2024, 3, 15),
        maturity_date=date(2029, 3, 15),
        coupon_rate=0.09,
        coupon_freq=2,
        day_count=DayCount.ACTACT_ICMA,
    )
    base.update(kw)
    return BondSpec(**base)  # type: ignore[arg-type]


def test_settlement_on_coupon_date() -> None:
    """EC-15: accrued is zero and that coupon is not in the remaining flows."""
    spec = _bullet()
    cfs = build_cashflows(spec, CAL)
    settle = date(2025, 9, 15)
    assert accrued_interest(spec, cfs, settle) == 0.0
    rem = remaining_cashflows(cfs, settle)
    assert rem[0].accrual_start == settle
    assert all(cf.accrual_end > settle for cf in rem)


def test_amortising_three_redemptions() -> None:
    """EC-26: coupons on outstanding, principal sums to face, duration below a bullet."""
    amort = ((date(2027, 3, 15), 0.3333), (date(2028, 3, 15), 0.3333), (date(2029, 3, 15), 0.3334))
    spec = _bullet(amortization=amort)
    cfs = build_cashflows(spec, CAL)
    assert sum(cf.principal for cf in cfs) == pytest.approx(100.0, abs=1e-12)
    after_first = [cf for cf in cfs if cf.accrual_start >= date(2027, 3, 15)][0]
    assert after_first.outstanding == pytest.approx(66.67)
    assert after_first.coupon == pytest.approx(0.09 / 2 * 66.67)
    assert min(cf.outstanding for cf in cfs) >= 0
    settle = date(2025, 6, 10)
    d_amort = risk_measures(spec, cfs, settle, 0.08).modified
    bullet = _bullet()
    d_bullet = risk_measures(bullet, build_cashflows(bullet, CAL), settle, 0.08).modified
    assert d_amort < d_bullet


def test_step_up_uses_rate_at_period_start() -> None:
    """EC-27: each period uses the rate in force at its start."""
    spec = _bullet(step_schedule=((date(2026, 3, 15), 0.10), (date(2027, 6, 1), 0.11)))
    cfs = build_cashflows(spec, CAL)
    by_start = {cf.accrual_start: cf for cf in cfs}
    assert by_start[date(2025, 9, 15)].rate == 0.09
    assert by_start[date(2026, 3, 15)].rate == 0.10
    assert by_start[date(2027, 3, 15)].rate == 0.10  # step date mid-period -> next period
    assert by_start[date(2027, 9, 15)].rate == 0.11


def test_record_date_window() -> None:
    """EC-28 / FR-08: inside the record window the next coupon is excluded and accrued is negative."""
    spec = _bullet(record_days=15)
    cfs = build_cashflows(spec, CAL)
    settle = date(2025, 9, 5)  # 10 days before the 15 Sep coupon
    acc = accrued_interest(spec, cfs, settle)
    assert acc == pytest.approx(-4.5 * 10 / 184)
    clean = clean_price_from_yield(spec, cfs, settle, 0.09)
    dirty = dirty_price_from_yield(spec, cfs, settle, 0.09)
    assert dirty == pytest.approx(clean + acc, abs=1e-10)
    cum = _bullet()
    dirty_cum = dirty_price_from_yield(cum, build_cashflows(cum, CAL), settle, 0.09)
    assert dirty_cum - dirty == pytest.approx(4.5 / (1 + 0.045) ** (10 / 184), rel=1e-12)
    # outside the window behaves normally
    assert accrued_interest(spec, cfs, date(2025, 8, 20)) > 0


def test_accrued_errors_outside_life() -> None:
    spec = _bullet()
    cfs = build_cashflows(spec, CAL)
    with pytest.raises(ValueError, match="maturity"):
        accrued_interest(spec, cfs, date(2029, 3, 15))
    with pytest.raises(ValueError, match="before"):
        accrued_interest(spec, cfs, date(2024, 1, 1))


def test_bond_spec_validation() -> None:
    with pytest.raises(ValueError):
        _bullet(maturity_date=date(2020, 1, 1))
    with pytest.raises(ValueError):
        _bullet(coupon_freq=3)
    with pytest.raises(ValueError):
        _bullet(amortization=((date(2029, 3, 15), 0.995),))
    with pytest.raises(ValueError):
        _bullet(face=0.0)
