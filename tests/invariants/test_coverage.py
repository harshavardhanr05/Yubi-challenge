"""INV-14: coverage on exchangeable held-out trades >= 1 - alpha - 3 sigma."""

from __future__ import annotations

import math

import pytest

from tests.conftest import Pipeline


@pytest.mark.parametrize(("level", "alpha"), [("80", 0.20), ("90", 0.10), ("95", 0.05)])
def test_inv14_exchangeable_coverage(tiny_pipeline: Pipeline, level: str, alpha: float) -> None:
    r = tiny_pipeline.result.rows
    ex = r[(r["period"] == "pre_cut") & r["y_trade"].notna()]
    n = len(ex)
    cov = ((ex["y_trade"] >= ex[f"static_lo_{level}"]) & (ex["y_trade"] <= ex[f"static_hi_{level}"])).mean()
    assert n > 200
    assert cov >= 1 - alpha - 3 * math.sqrt(alpha * (1 - alpha) / n), (level, cov, n)
