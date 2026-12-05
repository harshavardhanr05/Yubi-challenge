from datetime import date

import numpy as np
import pytest

from illiquidiq.core import (
    BondSpec,
    Calendar,
    DayCount,
    build_cashflow_matrix,
    build_cashflows,
    dirty_price_from_yield,
    pricing_state,
    risk_measures,
    risk_vector,
)

CAL = Calendar()
SPEC = BondSpec("INE000000001", date(2021, 4, 1), date(2031, 4, 1), 0.08, 2, DayCount.THIRTY_360)
CFS = build_cashflows(SPEC, CAL)


def test_analytic_matches_finite_difference() -> None:
    settle, y, h = date(2025, 8, 19), 0.0812, 1e-4
    r = risk_measures(SPEC, CFS, settle, y)
    p0 = dirty_price_from_yield(SPEC, CFS, settle, y)
    up = dirty_price_from_yield(SPEC, CFS, settle, y + h)
    dn = dirty_price_from_yield(SPEC, CFS, settle, y - h)
    assert r.modified == pytest.approx(-(up - dn) / (2 * h) / p0, rel=1e-6)
    assert r.convexity == pytest.approx((up - 2 * p0 + dn) / (h * h) / p0, rel=1e-5)
    assert r.dv01 == pytest.approx(r.modified * p0 * 1e-4)


def test_very_short_remaining_life_is_finite() -> None:
    """EC-35: under 7 days to maturity, risk values stay finite and small."""
    r = risk_measures(SPEC, CFS, date(2031, 3, 28), 0.07)
    assert all(np.isfinite([r.macaulay, r.modified, r.convexity, r.dv01]))
    assert 0 < r.macaulay < 7 / 360 + 1e-12


def test_vector_risk_matches_scalar() -> None:
    settles = [date(2022, 1, 3), date(2025, 8, 19), date(2031, 3, 28)]
    cfm = build_cashflow_matrix([pricing_state(SPEC, CFS, s) for s in settles])
    ys = np.array([0.05, 0.0812, 0.2])
    rv = risk_vector(cfm, ys)
    for i, s in enumerate(settles):
        r = risk_measures(SPEC, CFS, s, float(ys[i]))
        assert rv["modified"][i] == pytest.approx(r.modified, rel=1e-12)
        assert rv["convexity"][i] == pytest.approx(r.convexity, rel=1e-12)
        assert rv["dv01"][i] == pytest.approx(r.dv01, rel=1e-12)


def test_risk_domain_errors() -> None:
    with pytest.raises(ValueError):
        risk_measures(SPEC, CFS, date(2025, 1, 1), -4.0)
