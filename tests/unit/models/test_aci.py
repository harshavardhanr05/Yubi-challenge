"""Adaptive conformal inference (FR-17, EC-55)."""

from __future__ import annotations

import numpy as np

from illiquidiq.models.aci import AdaptiveConformal, aci_replay
from illiquidiq.models.conformal import CQRCalibrator


def test_alpha_clamped_at_floor() -> None:
    """EC-55: persistent misses drive alpha to alpha_min, where it is clamped."""
    a = AdaptiveConformal(0.1, gamma=0.05, alpha_min=1e-3, per_observation=False)
    for _ in range(50):
        a.update(np.zeros(10, dtype=bool))
    assert a.current_alpha() == 1e-3 and a.clamped > 0


def test_update_direction_and_empty_days() -> None:
    a = AdaptiveConformal(0.1, gamma=0.01, per_observation=True)
    a.update(np.array([True] * 10))  # no errors -> alpha rises (narrower)
    assert a.current_alpha() > 0.1
    before = a.current_alpha()
    a.update(np.array([], dtype=bool))
    assert a.current_alpha() == before
    b = AdaptiveConformal(0.1, gamma=0.01, per_observation=False)
    b.update(np.array([True] * 10))
    assert a.history[1] - 0.1 == 10 * (b.history[1] - 0.1)


def test_replay_restores_coverage_after_shift() -> None:
    """A level shift breaks static coverage; ACI restores it using only past days."""
    rng = np.random.default_rng(0)
    cal = CQRCalibrator(0.1).fit(np.zeros(2000), np.zeros(2000), rng.normal(0, 1, 2000), None)
    days = np.repeat(np.arange(200), 20)
    y = rng.normal(0, 1, len(days)) + np.where(days >= 50, 1.0, 0.0)
    z = np.zeros(len(days))
    g = np.full(len(days), "x", dtype=object)
    _, _, cov_static, _ = aci_replay(days, z, z, g, y, cal, 0.1, gamma=0.0)
    _, _, cov_aci, path = aci_replay(days, z, z, g, y, cal, 0.1, gamma=0.005)
    late = days >= 100
    assert cov_static[late].mean() < 0.8
    assert abs(cov_aci[late].mean() - 0.9) < 0.03
    assert len(path) == 201
