"""Frozen-model generalisation suite: out-of-distribution markets, no retraining (brief, mandate 4).

The model and conformal calibrators fitted on the base market are applied unchanged to freshly
generated markets whose generator parameters are shifted (new draw, weaker credit, sector shock,
double stress, liquidity drought, credit-event wave, rate shock). Every scenario reports point
error against the true spread, the three baselines, and 80/90/95 % coverage of observed trades
for the frozen calibration and for online ACI. Scenarios are config-driven (``scenarios:``) and
are skipped, with the reason recorded, once the run has spent its time budget share.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from illiquidiq.config import Config, deep_merge
from illiquidiq.data.io import load_market, write_market
from illiquidiq.data.splits import Splits
from illiquidiq.eval.backtest import run_backtest
from illiquidiq.models.registry import ModelBundle
from illiquidiq.utils.logging import log_event
from illiquidiq.utils.timing import Timings

LEVELS = (("80", 0.80), ("90", 0.90), ("95", 0.95))


def scenario_config(cfg: Config, sc: dict[str, Any], base: dict[str, Any]) -> Config:
    gen = deep_merge({"n_issuers": base["n_issuers"], "n_days": base["n_days"]}, sc.get("generator", {}))
    return cfg.with_overrides({"generator": gen})


def _all_test_splits(market: Any, cut_frac: float) -> Splits:
    days = np.sort(market.curves["date"].unique())
    cut = pd.Timestamp(days[int(cut_frac * len(days))])
    return Splits(
        train_issuers=frozenset(),
        cal_issuers=frozenset(),
        test_issuers=frozenset(market.issuers["issuer_id"].astype(str)),
        start=pd.Timestamp(days[0]),
        cut_date=cut,
        end=pd.Timestamp(days[-1]),
    )


def _cover(y: pd.Series, lo: pd.Series, hi: pd.Series) -> float:
    return float(((y >= lo) & (y <= hi)).mean())


def summarise(rows: pd.DataFrame) -> dict[str, Any]:
    """Scenario metrics from backtest rows: error vs truth, coverage of trades, frozen vs ACI."""
    tru = rows[rows["y_true"].notna()]
    mae = {
        m: float(np.mean(np.abs(tru[c] - tru["y_true"])))
        for m, c in (("gbm", "spread_bps"), ("carry", "carry"), ("matrix", "matrix"))
    }
    t = rows[(rows["period"] != "pre_cut") & rows["y_trade"].notna()]
    out: dict[str, Any] = {"n_trades": int(len(t)), "mae_vs_true": mae}
    for name, _ in LEVELS:
        y = t["y_trade"]
        out[f"coverage_{name}"] = {
            "frozen": _cover(y, t[f"static_lo_{name}"], t[f"static_hi_{name}"]),
            "aci": _cover(y, t[f"aci_lo_{name}"], t[f"aci_hi_{name}"]),
        }
    out["mean_width_90"] = {
        "frozen": float((t["static_hi_90"] - t["static_lo_90"]).mean()),
        "aci": float((t["aci_hi_90"] - t["aci_lo_90"]).mean()),
    }
    flags = rows["flags"]
    out["share_ood_flag"] = float(np.mean([("OOD_FEATURE" in f) for f in flags]))
    out["share_grade_d"] = float((rows["grade"] == "D").mean())
    return out


def run_scenarios(
    cfg: Config,
    bundle: ModelBundle,
    timings: Timings,
    hols: tuple[Any, ...],
    generate: Callable[..., Any],
) -> dict[str, Any]:
    """``generate(cfg, seed=...)`` is injected by the orchestrator; the eval layer never imports the generator."""
    sc_cfg = cfg.raw["scenarios"]
    results: list[dict[str, Any]] = []
    for i, sc in enumerate(sc_cfg["list"]):
        if timings.elapsed > float(sc_cfg["budget_frac"]) * timings.budget_s:
            results.append({"name": sc["name"], "skipped": "run-time budget share spent"})
            log_event("scenarios", "skipped", scenario=sc["name"])
            continue
        scfg = scenario_config(cfg, sc, sc_cfg)
        seed = cfg.seed + int(sc_cfg["seed_offset"]) + i
        with tempfile.TemporaryDirectory() as tmp:
            write_market(generate(scfg, seed=seed), Path(tmp))
            market = load_market(Path(tmp), hols)
            res = run_backtest(market, _all_test_splits(market, float(sc_cfg["cut_frac"])), bundle, cfg)
        results.append(
            {
                "name": sc["name"],
                "description": sc.get("description", ""),
                "seed": seed,
                **summarise(res.rows),
            }
        )
        log_event("scenarios", "done", scenario=sc["name"])
    return {"frozen_model": True, "results": results}


def _done(scn: dict[str, Any] | None) -> list[dict[str, Any]]:
    return [r for r in (scn or {}).get("results", []) if "skipped" not in r]


def plot_scenarios(scn: dict[str, Any] | None, plot_dir: Path) -> None:
    from illiquidiq.eval import plots

    rows = pd.DataFrame(
        [
            {"name": r["name"], "frozen": r["coverage_90"]["frozen"], "aci": r["coverage_90"]["aci"]}
            for r in _done(scn)
        ]
    )
    if len(rows):
        plots.scenario_coverage(rows, plot_dir / "scenario_coverage.png")


def report_blocks(scn: dict[str, Any] | None) -> list[tuple[str, Any]]:
    done = _done(scn)
    if not done:
        return []
    head = [
        "scenario",
        "trades",
        "MAE GBM",
        "MAE last trade",
        "MAE matrix",
        "cov90 frozen",
        "cov90 ACI",
        "cov95 ACI",
        "OOD share",
    ]
    rows = [
        [
            r["name"],
            r["n_trades"],
            r["mae_vs_true"]["gbm"],
            r["mae_vs_true"]["carry"],
            r["mae_vs_true"]["matrix"],
            r["coverage_90"]["frozen"],
            r["coverage_90"]["aci"],
            r["coverage_95"]["aci"],
            r["share_ood_flag"],
        ]
        for r in done
    ]
    skipped = [r["name"] for r in scn["results"] if "skipped" in r] if scn else []
    notes = "Each row is a freshly generated market whose generator parameters differ from training; the model and calibrators are NOT retrained. "
    notes += "Coverage is of observed trades after the first 35% of the window; ACI adapts online, frozen does not."
    if skipped:
        notes += f" Skipped for run-time budget: {', '.join(skipped)}."
    return [
        ("h2", "7. Generalisation: frozen model on shifted markets"),
        ("p", notes),
        ("table", (head, rows)),
        ("img", "scenario_coverage"),
    ]
