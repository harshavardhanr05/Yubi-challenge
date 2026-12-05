"""Government (G-sec) yield curves (FR-07). Yields are decimals, tenors in years."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from datetime import date
from typing import Protocol, overload

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import PchipInterpolator

FloatArray = NDArray[np.float64]


class YieldCurve(Protocol):
    @overload
    def yield_at(self, t_years: float) -> float: ...
    @overload
    def yield_at(self, t_years: FloatArray) -> FloatArray: ...
    def yield_at(self, t_years: float | FloatArray) -> float | FloatArray: ...


def _ns_loadings(t: FloatArray, lam: float) -> tuple[FloatArray, FloatArray]:
    x = np.maximum(t, 1e-8) / lam
    slope = (1.0 - np.exp(-x)) / x
    return slope, slope - np.exp(-x)


class NelsonSiegelCurve:
    """y(t) = b0 + b1 * (1-e^{-t/l})/(t/l) + b2 * ((1-e^{-t/l})/(t/l) - e^{-t/l})."""

    __slots__ = ("beta0", "beta1", "beta2", "lam")

    def __init__(self, beta0: float, beta1: float, beta2: float, lam: float) -> None:
        if lam <= 0:
            raise ValueError("Nelson-Siegel lambda must be positive")
        self.beta0, self.beta1, self.beta2, self.lam = beta0, beta1, beta2, lam

    @overload
    def yield_at(self, t_years: float) -> float: ...
    @overload
    def yield_at(self, t_years: FloatArray) -> FloatArray: ...
    def yield_at(self, t_years: float | FloatArray) -> float | FloatArray:
        t = np.asarray(t_years, dtype=np.float64)
        l1, l2 = _ns_loadings(t, self.lam)
        y = self.beta0 + self.beta1 * l1 + self.beta2 * l2
        return float(y) if np.ndim(t_years) == 0 else y


class InterpolatedCurve:
    """Monotone cubic (PCHIP) through (tenor, yield) points, flat beyond both ends."""

    __slots__ = ("_interp", "max_tenor", "min_tenor", "tenors", "yields")

    def __init__(self, tenors: FloatArray | list[float], yields: FloatArray | list[float]) -> None:
        t = np.asarray(tenors, dtype=np.float64)
        y = np.asarray(yields, dtype=np.float64)
        if t.ndim != 1 or t.shape != y.shape or t.size < 2:
            raise ValueError("curve needs at least two (tenor, yield) points of equal length")
        if np.any(np.diff(t) <= 0) or t[0] <= 0:
            raise ValueError("curve tenors must be positive and strictly increasing")
        if not np.all(np.isfinite(y)):
            raise ValueError("curve yields must be finite")
        self.tenors, self.yields = t, y
        self.min_tenor, self.max_tenor = float(t[0]), float(t[-1])
        self._interp = PchipInterpolator(t, y, extrapolate=False)

    @overload
    def yield_at(self, t_years: float) -> float: ...
    @overload
    def yield_at(self, t_years: FloatArray) -> FloatArray: ...
    def yield_at(self, t_years: float | FloatArray) -> float | FloatArray:
        t = np.clip(np.asarray(t_years, dtype=np.float64), self.min_tenor, self.max_tenor)
        y = np.asarray(self._interp(t), dtype=np.float64)
        return float(y) if np.ndim(t_years) == 0 else y

    def is_extrapolated(self, t_years: float) -> bool:
        """True when the tenor lies beyond the last curve point (flat extrapolation used)."""
        return t_years > self.max_tenor


class CurveBook:
    """Daily curves keyed by date; lookups fall back to the latest earlier curve."""

    __slots__ = ("_curves", "_dates")

    def __init__(self, curves: dict[date, InterpolatedCurve]) -> None:
        self._dates = sorted(curves)
        self._curves = dict(curves)

    def __len__(self) -> int:
        return len(self._dates)

    def get(self, d: date, *, strictly_before: bool = False) -> tuple[InterpolatedCurve, date, bool]:
        """Return ``(curve, curve_date, stale)``; stale means no curve on ``d`` itself."""
        idx = bisect_left(self._dates, d) if strictly_before else bisect_right(self._dates, d)
        if idx == 0:
            raise KeyError(f"no curve available on or before {d}")
        cd = self._dates[idx - 1]
        return self._curves[cd], cd, cd != d
