"""Comparables with kNN fallback (EC-41)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from illiquidiq.config import Config
from illiquidiq.features.comparables import comparables


def _clean() -> pd.DataFrame:
    rows = []
    for i in range(8):  # a well-populated AA|FIN|T3-5 bucket
        rows.append(("2025-03-0" + str(1 + i % 5), "AA", "FIN", "T3-5", 4.0, 3.0, 150.0 + i))
    rows.append(("2025-03-03", "A", "CORP", "T1-3", 2.0, 5.0, 400.0))  # sparse bucket: a single trade
    df = pd.DataFrame(
        rows,
        columns=[
            "date",
            "rating_band",
            "sector_group",
            "tenor_bucket",
            "tenor_rem",
            "rating_num",
            "spread_bps",
        ],
    )
    df["date"] = pd.to_datetime(df["date"]).astype("datetime64[ns]")
    return df


def test_bucket_stats_and_knn_fallback(test_cfg: Config) -> None:
    grid = pd.DataFrame(
        {
            "as_of": pd.to_datetime(["2025-03-20", "2025-03-20", "2025-03-01"]).astype("datetime64[ns]"),
            "comp_bucket": ["AA|FIN|T3-5", "A|CORP|T1-3", "AA|FIN|T3-5"],
            "rating_num": [3.0, 5.0, 3.0],
            "tenor_rem": [4.0, 2.0, 4.0],
            "sector_group": ["FIN", "CORP", "FIN"],
        }
    )
    out = comparables(_clean(), grid, test_cfg)
    assert out["comp_count"].iloc[0] == 8
    assert out["comp_median"].iloc[0] == pytest.approx(np.median(150.0 + np.arange(8)))
    # sparse bucket: raw count 1 (-> FEW_COMPARABLES) but kNN still yields an estimate
    assert out["comp_count"].iloc[1] == 1
    assert np.isfinite(out["comp_median"].iloc[1])
    # nothing traded strictly before 1 March -> no comparables at all
    assert out["comp_count"].iloc[2] == 0 and np.isnan(out["comp_median"].iloc[2])
