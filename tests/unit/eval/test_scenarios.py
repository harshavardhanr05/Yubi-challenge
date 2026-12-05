"""Frozen-model scenario suite: summaries, time-budget skipping, report blocks (brief mandate 4)."""

from __future__ import annotations

from typing import Any

import pytest

from illiquidiq.eval.scenarios import plot_scenarios, report_blocks, run_scenarios, scenario_config, summarise
from illiquidiq.utils.timing import Timings
from tests.conftest import Pipeline


def test_scenario_config_overrides_generator_only(test_cfg: Any) -> None:
    sc = {"name": "x", "generator": {"stress": {"jump_bps": 1.0}}}
    cfg = scenario_config(test_cfg, sc, {"n_issuers": 12, "n_days": 34})
    g = cfg.generator
    assert (g["n_issuers"], g["n_days"], g["stress"]["jump_bps"]) == (12, 34, 1.0)
    assert g["stress"]["vol_multiplier"] == test_cfg.generator["stress"]["vol_multiplier"]  # deep merge
    assert cfg.model == test_cfg.model  # nothing but the generator changes


def test_summarise_keys_and_ranges(tiny_pipeline: Pipeline) -> None:
    s = summarise(tiny_pipeline.result.rows)
    assert s["n_trades"] > 0 and set(s["mae_vs_true"]) == {"gbm", "carry", "matrix"}
    for lvl in ("80", "90", "95"):
        assert all(0.0 <= v <= 1.0 for v in s[f"coverage_{lvl}"].values())
    assert 0.0 <= s["share_ood_flag"] <= 1.0 and 0.0 <= s["share_grade_d"] <= 1.0


def test_scenarios_skipped_when_budget_spent(tiny_pipeline: Pipeline) -> None:
    def boom(*a: Any, **k: Any) -> Any:
        raise AssertionError("generator must not run once the budget share is spent")

    out = run_scenarios(tiny_pipeline.cfg, tiny_pipeline.bundle, Timings(budget_s=0.0), (), boom)
    assert out["frozen_model"] is True
    assert out["results"] and all("skipped" in r for r in out["results"])
    assert report_blocks(out) == []  # nothing to show when everything was skipped


@pytest.mark.slow
def test_run_scenarios_end_to_end(tiny_pipeline: Pipeline, tmp_path: Any) -> None:
    from illiquidiq.data.generator import generate_market
    from illiquidiq.pipeline import holidays

    out = run_scenarios(
        tiny_pipeline.cfg,
        tiny_pipeline.bundle,
        Timings(budget_s=1e6),
        holidays(tiny_pipeline.cfg),
        generate_market,
    )
    done = [r for r in out["results"] if "skipped" not in r]
    assert len(done) == len(out["results"]) >= 2
    blocks = report_blocks(out)
    assert [k for k, _ in blocks] == ["h2", "p", "table", "img"]
    plot_scenarios(out, tmp_path)
    assert (tmp_path / "scenario_coverage.png").exists()
