"""EC-39 / EC-42: less evidence -> wider intervals on average; GBM beats baselines (FR-14)."""

from __future__ import annotations

from illiquidiq.eval.summary import evidence
from tests.conftest import Pipeline


def test_never_traded_bonds_get_wider_intervals(tiny_pipeline: Pipeline) -> None:
    r = tiny_pipeline.result.rows
    r = r.assign(w=r["aci_hi_90"] - r["aci_lo_90"], ev=evidence(r, 30.0))
    widths = r.groupby("ev")["w"].mean()
    assert widths["never traded"] > widths["traded recently"]
    assert widths["stale own trade"] > widths["traded recently"]
    assert (r.loc[r["ev"] == "never traded", "flags"].map(lambda f: "NO_OWN_HISTORY" in f)).all()


def test_gbm_beats_both_baselines(tiny_pipeline: Pipeline) -> None:
    r = tiny_pipeline.result.rows.dropna(subset=["y_true"])
    mae = {
        m: (r[c] - r["y_true"]).abs().mean()
        for m, c in (("gbm", "spread_bps"), ("carry", "carry"), ("matrix", "matrix"))
    }
    assert mae["gbm"] < mae["carry"] and mae["gbm"] < mae["matrix"]
