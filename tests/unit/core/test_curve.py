from datetime import date

import numpy as np
import pytest

from illiquidiq.core import CurveBook, InterpolatedCurve, NelsonSiegelCurve

TENORS = [0.25, 1, 2, 5, 10, 30]


def test_reproduces_points_exactly() -> None:
    ys = [0.060, 0.064, 0.066, 0.069, 0.071, 0.073]
    c = InterpolatedCurve(TENORS, ys)
    assert np.allclose(c.yield_at(np.array(TENORS)), ys, atol=0, rtol=1e-15)


def test_flat_extrapolation_beyond_last_tenor() -> None:
    """EC-34: a 40-year maturity uses the 30-year yield and is reported as extrapolated."""
    c = InterpolatedCurve(TENORS, [0.06, 0.064, 0.066, 0.069, 0.071, 0.073])
    assert c.yield_at(40.0) == pytest.approx(0.073)
    assert c.yield_at(0.01) == pytest.approx(0.060)
    assert c.is_extrapolated(40.0) and not c.is_extrapolated(12.0)


def test_kinked_curve_has_no_overshoot() -> None:
    """EC-48: PCHIP stays within neighbouring points on an inverted/kinked curve."""
    ys = [0.070, 0.072, 0.066, 0.066, 0.068, 0.067]
    c = InterpolatedCurve(TENORS, ys)
    grid = np.linspace(TENORS[0], TENORS[-1], 2000)
    vals = c.yield_at(grid)
    idx = np.searchsorted(TENORS, grid, side="right") - 1
    idx = np.clip(idx, 0, len(TENORS) - 2)
    lo = np.minimum(np.take(ys, idx), np.take(ys, idx + 1))
    hi = np.maximum(np.take(ys, idx), np.take(ys, idx + 1))
    assert np.all(vals >= lo - 1e-15) and np.all(vals <= hi + 1e-15)


def test_bad_curves_rejected() -> None:
    with pytest.raises(ValueError):
        InterpolatedCurve([1, 1, 2], [0.1, 0.1, 0.1])
    with pytest.raises(ValueError):
        InterpolatedCurve([1], [0.1])
    with pytest.raises(ValueError):
        InterpolatedCurve([1, 2], [0.1, np.nan])
    with pytest.raises(ValueError):
        NelsonSiegelCurve(0.07, -0.01, 0.01, 0.0)


def test_nelson_siegel_limits() -> None:
    ns = NelsonSiegelCurve(0.072, -0.012, 0.004, 2.0)
    assert ns.yield_at(1e-9) == pytest.approx(0.072 - 0.012, abs=1e-8)
    assert ns.yield_at(1e4) == pytest.approx(0.072, abs=1e-3)
    assert ns.yield_at(np.array([1.0, 5.0])).shape == (2,)


def test_curve_book_stale_lookup() -> None:
    """EC-47: no curve on the date -> latest earlier curve, marked stale."""
    c1 = InterpolatedCurve([1, 10], [0.06, 0.07])
    c2 = InterpolatedCurve([1, 10], [0.065, 0.075])
    book = CurveBook({date(2026, 1, 23): c1, date(2026, 1, 27): c2})
    assert book.get(date(2026, 1, 27)) == (c2, date(2026, 1, 27), False)
    curve, cd, stale = book.get(date(2026, 1, 26))
    assert curve is c1 and cd == date(2026, 1, 23) and stale
    assert book.get(date(2026, 1, 27), strictly_before=True)[0] is c1
    with pytest.raises(KeyError):
        book.get(date(2026, 1, 1))
    assert len(book) == 2
