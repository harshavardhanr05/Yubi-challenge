from datetime import date

import numpy as np
import pytest

from illiquidiq.core import (
    BondSpec,
    Calendar,
    DayCount,
    NoYieldSolution,
    build_cashflow_matrix,
    build_cashflows,
    clean_price_from_yield,
    pricing_state,
    yield_from_clean_price,
    yield_vector,
)

CAL = Calendar()
SPEC = BondSpec("INE000000001", date(2020, 6, 30), date(2030, 6, 30), 0.0775, 2, DayCount.ACTACT_ICMA)
CFS = build_cashflows(SPEC, CAL)


def test_round_trip() -> None:
    settle = date(2025, 2, 11)
    for y in (-0.01, 0.0, 0.05, 0.12, 0.6):
        p = clean_price_from_yield(SPEC, CFS, settle, y)
        assert yield_from_clean_price(SPEC, CFS, settle, p) == pytest.approx(y, abs=1e-11)


def test_one_day_before_maturity() -> None:
    """EC-16: price finite (~100 + last coupon discounted one day) and solver converges."""
    settle = date(2030, 6, 29)
    p = clean_price_from_yield(SPEC, CFS, settle, 0.08)
    assert np.isfinite(p) and 99.9 < p < 100.1
    assert yield_from_clean_price(SPEC, CFS, settle, p) == pytest.approx(0.08, abs=1e-8)


def test_price_above_maximum_raises_with_bracket() -> None:
    """EC-31: target above max possible price -> NoYieldSolution naming the bracket."""
    with pytest.raises(NoYieldSolution, match=r"bracket"):
        yield_from_clean_price(SPEC, CFS, date(2025, 2, 11), 250.0)
    with pytest.raises(NoYieldSolution):
        yield_from_clean_price(SPEC, CFS, date(2025, 2, 11), -5.0)


def test_distressed_price_needs_widening() -> None:
    """EC-32: distressed prices solve (20 -> ~56%; 4 needs the bracket widened past 100%)."""
    settle = date(2025, 2, 11)
    y20 = yield_from_clean_price(SPEC, CFS, settle, 20.0)
    assert 0.10 < y20 < 1.0  # spread far above the 1,000 bp DISTRESSED threshold
    assert clean_price_from_yield(SPEC, CFS, settle, y20) == pytest.approx(20.0, abs=1e-8)
    assert clean_price_from_yield(SPEC, CFS, settle, 1.0) > 4.0  # 4 is outside [-5%, 100%]
    y4 = yield_from_clean_price(SPEC, CFS, settle, 4.0)
    assert y4 > 1.0
    assert clean_price_from_yield(SPEC, CFS, settle, y4) == pytest.approx(4.0, abs=1e-8)
    with pytest.raises(NoYieldSolution, match="below minimum"):
        yield_from_clean_price(SPEC, CFS, date(2025, 2, 11), 0.001)


def test_vector_solver_matches_scalar() -> None:
    settles = [date(2025, 2, 11), date(2026, 7, 1), date(2029, 12, 30)]
    states = [pricing_state(SPEC, CFS, s) for s in settles] * 2
    targets = np.array([95.0, 101.3, 99.0, 20.0, 250.0, 100.0])
    ys = yield_vector(build_cashflow_matrix(states), targets)
    for i, s in enumerate(settles * 2):
        try:
            ref = yield_from_clean_price(SPEC, CFS, s, float(targets[i]))
        except NoYieldSolution:
            assert np.isnan(ys[i])
            continue
        assert ys[i] == pytest.approx(ref, abs=1e-10)


def test_vector_solver_keeps_converged_root_for_zero_coupon() -> None:
    """Regression: a converged Newton step on the bracket edge must not be replaced by bisection."""
    z = BondSpec("INE000000002", date(2025, 7, 18), date(2038, 7, 18), 0.0, 0, DayCount.ACT365F)
    zc = build_cashflows(z, CAL)
    settle = date(2026, 1, 1)
    ref = yield_from_clean_price(z, zc, settle, 14.5352)
    got = yield_vector(build_cashflow_matrix([pricing_state(z, zc, settle)]), np.array([14.5352]))
    assert got[0] == pytest.approx(ref, abs=1e-12)
