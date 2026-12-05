"""Quantile GBM: crossing removal (EC-51) and size-based sample weights (EC-49)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from illiquidiq.config import Config
from illiquidiq.data.market import MarketData
from illiquidiq.features.builder import prepare_context
from illiquidiq.models.quantile_gbm import QuantileGBM

PARAMS = {
    "n_estimators": 40,
    "learning_rate": 0.1,
    "num_leaves": 7,
    "min_child_samples": 10,
    "num_threads": 2,
}


def _data(n: int = 600, seed: int = 0) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"x": rng.uniform(0, 10, n), "sector": rng.integers(0, 3, n).astype(float)})
    y = 50 + 10 * X["x"].to_numpy() + rng.normal(0, 5 + X["x"].to_numpy(), n)
    return X, y


def test_predictions_sorted_per_row() -> None:
    """EC-51: quantile crossing removed by sorting each row."""
    X, y = _data()
    m = QuantileGBM([0.95, 0.05, 0.5], PARAMS, seed=1, categorical=("sector",)).fit(X, y)
    assert m.quantiles == (0.05, 0.5, 0.95)
    p = m.predict(X)
    assert p.shape == (len(X), 3) and np.all(np.diff(p, axis=1) >= 0)
    assert m.column(0.5) == 1


def test_offset_is_added_back_and_feature_guard() -> None:
    X, y = _data()
    off = np.full(len(y), 100.0)
    m = QuantileGBM([0.5], PARAMS, seed=1).fit(X, y, offset=off)
    assert np.median(m.predict(X, offset=off)[:, 0] - y) == pytest.approx(0, abs=5)
    with pytest.raises(ValueError):
        m.predict(X[["sector", "x"]])


def test_deterministic_fit() -> None:
    X, y = _data()
    a = QuantileGBM([0.1, 0.9], PARAMS, seed=7).fit(X, y).predict(X)
    b = QuantileGBM([0.1, 0.9], PARAMS, seed=7).fit(X, y).predict(X)
    assert np.array_equal(a, b)


def test_retail_lots_get_lower_weight(tiny_market: MarketData, test_cfg: Config) -> None:
    """EC-49: sample weight grows with log traded size."""
    clean = prepare_context(tiny_market, test_cfg)["clean"]
    full = clean[clean["ow"] == 1.0]
    small = full.nsmallest(50, "volume_cr")["sample_weight"].mean()
    large = full.nlargest(50, "volume_cr")["sample_weight"].mean()
    assert small < large
