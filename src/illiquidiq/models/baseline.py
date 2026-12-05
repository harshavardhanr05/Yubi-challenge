"""Baselines (FR-13): last trade carried forward, and rating x tenor matrix pricing."""

from __future__ import annotations

from typing import Self

import numpy as np
import pandas as pd


class LastTradeCarry:
    """Own last spread (index-adjusted), else comparable median, else a rating prior from training."""

    def __init__(self) -> None:
        self.prior: dict[float, float] = {}
        self.global_prior = 0.0

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> Self:
        df = pd.DataFrame({"r": X["rating_num"].to_numpy(), "y": y})
        self.prior = df.groupby("r")["y"].median().to_dict()
        self.global_prior = float(np.median(y))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        prior = X["rating_num"].map(self.prior).fillna(self.global_prior)
        out = X["own_last_spread_adj"].fillna(X["comp_median"]).fillna(prior)
        return out.to_numpy(dtype=float)


class MatrixPricer:
    """Median spread over the market level per rating notch x tenor bucket, linear in tenor.

    Fitting learns the matrix of ``spread - mkt_level`` medians; prediction adds the
    current (point-in-time) market level, so the matrix moves with the market.
    """

    def __init__(self, tenor_edges: list[float]) -> None:
        self.edges = np.asarray(tenor_edges, dtype=float)
        self.nodes: dict[float, tuple[np.ndarray, np.ndarray]] = {}
        self.ratings = np.empty(0)
        self.mkt_fill = 0.0

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> Self:
        mkt = X["mkt_level"].to_numpy(dtype=float)
        self.mkt_fill = float(np.nanmedian(mkt))
        rel = y - np.where(np.isnan(mkt), self.mkt_fill, mkt)
        bucket = np.clip(
            np.searchsorted(self.edges, X["tenor_rem"].to_numpy(), side="right") - 1, 0, len(self.edges) - 2
        )
        df = pd.DataFrame(
            {"r": X["rating_num"].to_numpy(), "b": bucket, "t": X["tenor_rem"].to_numpy(), "rel": rel}
        )
        for r, grp in df.groupby("r"):
            agg = grp.groupby("b").agg(t=("t", "median"), rel=("rel", "median")).sort_values("t")
            self.nodes[float(r)] = (agg["t"].to_numpy(), agg["rel"].to_numpy())
        self.ratings = np.array(sorted(self.nodes))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        r = X["rating_num"].to_numpy(dtype=float)
        t = X["tenor_rem"].to_numpy(dtype=float)
        out = np.empty(len(X))
        nearest = self.ratings[np.abs(r[:, None] - self.ratings[None, :]).argmin(axis=1)]
        for rr in np.unique(nearest):
            m = nearest == rr
            tn, vn = self.nodes[float(rr)]
            out[m] = np.interp(t[m], tn, vn)
        mkt = X["mkt_level"].to_numpy(dtype=float)
        return out + np.where(np.isnan(mkt), self.mkt_fill, mkt)
