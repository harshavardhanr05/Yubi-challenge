from datetime import date

import numpy as np
import pytest

from illiquidiq.core import (
    BondSpec,
    Calendar,
    DayCount,
    InterpolatedCurve,
    accrued_interest,
    build_cashflows,
    clean_price_from_yield,
    dirty_price_from_yield,
    price_from_spread,
    risk_measures,
)

CAL = Calendar()


def test_zero_coupon_closed_form() -> None:
    """EC-25: no coupon flows, P = F/(1+y)^T, Macaulay duration equals T."""
    spec = BondSpec("INE000000002", date(2024, 1, 10), date(2029, 1, 10), 0.0, 0, DayCount.ACT365F)
    cfs = build_cashflows(spec, CAL)
    assert len(cfs) == 1 and cfs[0].coupon == 0.0
    settle = date(2025, 4, 1)
    t = (date(2029, 1, 10) - settle).days / 365
    assert dirty_price_from_yield(spec, cfs, settle, 0.08) == pytest.approx(100 / 1.08**t, rel=1e-14)
    assert accrued_interest(spec, cfs, settle) == 0.0
    assert risk_measures(spec, cfs, settle, 0.08).macaulay == pytest.approx(t, rel=1e-14)


def test_par_bond_on_coupon_date() -> None:
    spec = BondSpec("INE000000001", date(2024, 3, 15), date(2034, 3, 15), 0.08, 2, DayCount.THIRTY_360)
    cfs = build_cashflows(spec, CAL)
    assert clean_price_from_yield(spec, cfs, date(2025, 3, 15), 0.08) == pytest.approx(100.0, abs=1e-10)


def test_price_from_spread_uses_curve_at_maturity() -> None:
    curve = InterpolatedCurve([0.5, 1, 5, 10], [0.065, 0.066, 0.069, 0.071])
    spec = BondSpec("INE000000001", date(2024, 3, 15), date(2030, 3, 15), 0.085, 2, DayCount.ACTACT_ICMA)
    cfs = build_cashflows(spec, CAL)
    settle = date(2025, 3, 17)
    res = price_from_spread(spec, cfs, settle, curve, 150.0)
    ttm = (spec.maturity_date - settle).days / 365
    assert res.curve_yield == pytest.approx(float(curve.yield_at(ttm)))
    assert res.yield_ == pytest.approx(res.curve_yield + 0.015)
    assert res.dirty == pytest.approx(res.clean + res.accrued, abs=1e-12)
    wider = price_from_spread(spec, cfs, settle, curve, 250.0)
    assert wider.clean < res.clean


def test_yield_domain_error() -> None:
    spec = BondSpec("INE000000001", date(2024, 3, 15), date(2030, 3, 15), 0.085, 2, DayCount.ACTACT_ICMA)
    cfs = build_cashflows(spec, CAL)
    with pytest.raises(ValueError):
        dirty_price_from_yield(spec, cfs, date(2025, 1, 1), -3.0)
    with pytest.raises(ValueError):
        dirty_price_from_yield(spec, cfs, date(2025, 1, 1), float(np.nan))
