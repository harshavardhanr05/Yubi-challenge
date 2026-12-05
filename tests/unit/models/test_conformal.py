"""CQR, Mondrian fallback and capping (FR-15, FR-16, EC-52, EC-53)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from illiquidiq.models.conformal import ROOT, CQRCalibrator, conformal_quantile


def test_conformal_quantile_rank() -> None:
    s = np.arange(1, 20, dtype=float)  # n = 19
    assert conformal_quantile(s, 0.10) == 18.0  # ceil(20 * 0.9) = 18th smallest
    assert conformal_quantile(s, 0.04) == math.inf  # ceil(20 * 0.96) = 20 > n
    assert conformal_quantile(np.array([]), 0.1) == math.inf


def test_small_calibration_set_is_capped() -> None:
    """EC-52: n < 1/alpha - 1 -> infinite Q -> width capped at max_width_bps."""
    cal = CQRCalibrator(0.05, min_group_size=1, max_width_bps=800).fit(
        np.zeros(10), np.zeros(10), np.linspace(-1, 1, 10), None
    )
    lo, hi, capped = cal.interval(np.array([90.0]), np.array([110.0]), None, center=np.array([100.0]))
    assert capped.all() and hi[0] - lo[0] == pytest.approx(800) and lo[0] == pytest.approx(-300)


def test_group_with_12_points_falls_back() -> None:
    """EC-53: a 12-point Mondrian group uses its parent band and is marked as a fallback."""
    rng = np.random.default_rng(0)
    groups = np.array(["AA|LIQUID"] * 300 + ["AA|ILLIQUID"] * 12 + ["BBB|LIQUID"] * 100, dtype=object)
    y = rng.normal(0, 1, len(groups))
    cal = CQRCalibrator(0.1, min_group_size=50).fit(np.zeros(len(y)), np.zeros(len(y)), y, groups)
    assert cal.resolve("AA|ILLIQUID") == ("AA", True)
    assert cal.resolve("AA|LIQUID") == ("AA|LIQUID", False)
    assert cal.resolve("HY_NR|LOW") == (ROOT, True)
    _, fb = cal.offsets(np.array(["AA|ILLIQUID", "AA|LIQUID"], dtype=object))
    assert list(fb) == [True, False]


def test_group_needs_enough_issuers() -> None:
    """A group of 300 rows from 3 issuers is too few independent units: fall back."""
    groups = np.array(["HY|LIQUID"] * 300 + ["AA|LIQUID"] * 300, dtype=object)
    issuers = np.array([f"I{i % 3}" for i in range(300)] + [f"J{i % 40}" for i in range(300)], dtype=object)
    y = np.random.default_rng(1).normal(0, 1, 600)
    cal = CQRCalibrator(0.1, 50, min_group_clusters=10).fit(np.zeros(600), np.zeros(600), y, groups, issuers)
    assert cal.resolve("HY|LIQUID") == (ROOT, True)
    assert cal.resolve("AA|LIQUID") == ("AA|LIQUID", False)


def test_cqr_marginal_coverage_on_exchangeable_data() -> None:
    """Finite-sample guarantee: held-out coverage >= 1 - alpha - 3 sigma."""
    rng = np.random.default_rng(3)
    n = 4000
    y = rng.standard_t(4, n) * 10
    q_lo, q_hi = np.full(n, -5.0), np.full(n, 5.0)  # deliberately too narrow quantiles
    cal = CQRCalibrator(0.1).fit(q_lo[:2000], q_hi[:2000], y[:2000], None)
    lo, hi, _ = cal.interval(q_lo[2000:], q_hi[2000:], None)
    cov = np.mean((y[2000:] >= lo) & (y[2000:] <= hi))
    assert cov >= 0.9 - 3 * math.sqrt(0.09 / 2000)


def test_negative_offset_shrinks_overwide_quantiles() -> None:
    y = np.random.default_rng(4).normal(0, 1, 500)
    cal = CQRCalibrator(0.1).fit(np.full(500, -50.0), np.full(500, 50.0), y, None)
    q, _ = cal.offsets(None)
    assert q[0] < 0
