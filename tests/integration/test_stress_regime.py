"""EC-50 / FR-17: static CQR undercovers in the shock week; ACI adapts and recovers."""

from __future__ import annotations

import pandas as pd

from tests.conftest import Pipeline


def test_shock_week_and_recovery(tiny_pipeline: Pipeline) -> None:
    r = tiny_pipeline.result.rows
    t = r[r["y_trade"].notna()]
    shock = t[t["period"] == "shock_week"]
    assert len(shock) > 20

    def cov(df, kind):  # type: ignore[no-untyped-def]
        return ((df["y_trade"] >= df[f"{kind}_lo_90"]) & (df["y_trade"] <= df[f"{kind}_hi_90"])).mean()

    assert cov(shock, "static") < 0.9 - 0.1  # static calibration breaks under the regime shift
    assert cov(shock, "aci") > cov(shock, "static")
    after = t[t["period"].isin(["stress_rest", "post_shock"])]
    assert abs(cov(after, "aci") - 0.9) < 0.06
    rolling = tiny_pipeline.result.rolling
    window = int(tiny_pipeline.cfg.runtime["rolling_window_days"])
    last = t[t["as_of"] > t["as_of"].max() - pd.Timedelta(days=window * 7 // 5)]  # trades in the last window
    tol = 3 * (0.9 * 0.1 / max(len(last), 1)) ** 0.5  # 3-sigma binomial tolerance, as in FR-15
    assert rolling["aci_cov"].iloc[-1] >= 0.9 - tol
