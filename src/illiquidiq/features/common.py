"""Shared feature helpers: rating/sector/tenor bucketing and point-in-time joins."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from illiquidiq.data.schema import RATINGS, SECTORS, SENIORITIES

RATING_NUM = {r: i for i, r in enumerate(RATINGS)}
SECTOR_CODE = {s: i for i, s in enumerate(SECTORS)}
SENIORITY_CODE = {s: i for i, s in enumerate(SENIORITIES)}


def rating_band(ratings: pd.Series, cfg_features: dict[str, Any]) -> pd.Series:
    return ratings.map(cfg_features["rating_bands"]).fillna("HY_NR").astype(str)


def sector_group(sectors: pd.Series, cfg_features: dict[str, Any]) -> pd.Series:
    return sectors.map(cfg_features["sector_groups"]).fillna("OTHER").astype(str)


def tenor_bucket(tenor_years: np.ndarray | pd.Series, cfg_features: dict[str, Any]) -> np.ndarray:
    edges = np.asarray(cfg_features["tenor_bucket_edges"], dtype=float)
    idx = np.clip(
        np.searchsorted(edges, np.asarray(tenor_years, dtype=float), side="right") - 1, 0, len(edges) - 2
    )
    labels = np.array([f"T{edges[i]:g}-{edges[i + 1]:g}" for i in range(len(edges) - 1)], dtype=object)
    out: np.ndarray = labels[idx]
    return out


def liquidity_tier(count_90d: np.ndarray | pd.Series, cfg_features: dict[str, Any]) -> np.ndarray:
    lo, hi = (float(x) for x in cfg_features["liquidity_tier_edges"])
    c = np.asarray(count_90d, dtype=float)
    out: np.ndarray = np.where(c <= lo, "ILLIQUID", np.where(c <= hi, "LOW", "LIQUID")).astype(object)
    return out


def bucket_key(df: pd.DataFrame, keys: list[str]) -> pd.Series:
    out = df[keys[0]].astype(str)
    for k in keys[1:]:
        out = out + "|" + df[k].astype(str)
    return out


def years_between(a: pd.Series, b: pd.Series) -> np.ndarray:
    """ACT/365F years from ``a`` to ``b`` (datetime64 series)."""
    out: np.ndarray = (b.to_numpy() - a.to_numpy()).astype("timedelta64[D]").astype(np.int64) / 365.0
    return out


def asof_strict(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    left_on: str,
    right_on: str,
    by: str | None = None,
    suffix: str = "",
) -> pd.DataFrame:
    """``merge_asof`` that never sees rows dated on or after the left date (point-in-time rule)."""
    lsort = left.reset_index()
    lsort[left_on] = lsort[left_on].astype("datetime64[ns]")
    lsort = lsort.sort_values(left_on, kind="stable")
    rsort = right.copy()
    rsort[right_on] = rsort[right_on].astype("datetime64[ns]")
    rsort = rsort.sort_values(right_on, kind="stable")
    if by is not None:
        lsort[by] = lsort[by].astype(str)
        rsort[by] = rsort[by].astype(str)
    merged = pd.merge_asof(
        lsort,
        rsort,
        left_on=left_on,
        right_on=right_on,
        by=by,
        allow_exact_matches=False,
        direction="backward",
        suffixes=("", suffix),
    )
    return merged.set_index("index").sort_index()
