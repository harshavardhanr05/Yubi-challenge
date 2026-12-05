"""Quantile gradient boosting (FR-14, FR-15, EC-49, EC-51).

One LightGBM model per quantile. The target is the spread minus a point-in-time
anchor (``offset``): trees cannot extrapolate beyond the target range seen in
training, so predicting the correction to a market-tracking anchor lets a level
shift (e.g. a +150 bp stress) pass through instead of being clipped.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Self

import lightgbm as lgb
import numpy as np
import pandas as pd


class QuantileGBM:
    def __init__(
        self, quantiles: Sequence[float], params: dict[str, Any], seed: int, categorical: Sequence[str] = ()
    ) -> None:
        self.quantiles = tuple(sorted(float(q) for q in quantiles))
        self.params = dict(params)
        self.seed = seed
        self.categorical = tuple(categorical)
        self.models: list[lgb.Booster] = []
        self.feature_names: list[str] = []

    def _params(self, q: float) -> tuple[dict[str, Any], int]:
        p = {k: v for k, v in self.params.items() if k != "n_estimators"}
        p.update(
            objective="quantile",
            alpha=q,
            seed=self.seed,
            deterministic=True,
            force_row_wise=True,
            num_threads=int(self.params.get("num_threads", 4)),
            verbose=-1,
        )
        return p, int(self.params.get("n_estimators", 200))

    def fit(
        self, X: pd.DataFrame, y: np.ndarray, w: np.ndarray | None = None, offset: np.ndarray | None = None
    ) -> Self:
        target = np.asarray(y, dtype=float) - (0.0 if offset is None else np.asarray(offset, dtype=float))
        self.feature_names = list(X.columns)
        cats = [c for c in self.categorical if c in X.columns]
        self.models = []
        for q in self.quantiles:
            params, rounds = self._params(q)
            ds = lgb.Dataset(
                X, label=target, weight=w, categorical_feature=cats or "auto", free_raw_data=False
            )
            self.models.append(lgb.train(params, ds, num_boost_round=rounds))
        return self

    def predict(self, X: pd.DataFrame, offset: np.ndarray | None = None) -> np.ndarray:
        """(n, n_quantiles) predictions; each row sorted to remove quantile crossing."""
        if list(X.columns) != self.feature_names:
            raise ValueError("feature columns differ from those used in training")
        raw = np.column_stack([m.predict(X) for m in self.models])
        if offset is not None:
            raw = raw + np.asarray(offset, dtype=float)[:, None]
        return np.sort(raw, axis=1)

    def column(self, q: float) -> int:
        return self.quantiles.index(min(self.quantiles, key=lambda x: abs(x - q)))
