"""End-to-end orchestration used by ``illiquidiq run-all`` (and therefore ``make run``)."""

from __future__ import annotations

import json
import os
import platform
import subprocess
from datetime import date
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pandas as pd

from illiquidiq import __version__
from illiquidiq.config import Config
from illiquidiq.data.generator import generate_market
from illiquidiq.data.io import load_market, write_market, write_parquet
from illiquidiq.data.market import MarketData
from illiquidiq.data.splits import make_splits
from illiquidiq.engine.training import fit_bundle
from illiquidiq.engine.valuator import Valuator
from illiquidiq.eval.backtest import run_backtest
from illiquidiq.eval.bench import bench_engine, bench_pricing
from illiquidiq.eval.report import write_report
from illiquidiq.eval.scenarios import run_scenarios
from illiquidiq.eval.summary import build_metrics
from illiquidiq.features.builder import prepare_context
from illiquidiq.models.registry import ModelBundle, save_bundle
from illiquidiq.utils.timing import Timings


def holidays(cfg: Config) -> tuple[date, ...]:
    return tuple(date.fromisoformat(h) for h in cfg.runtime.get("holidays", []))


def environment(cfg: Config) -> dict[str, Any]:
    sha = os.environ.get("ILLIQUIDIQ_GIT_SHA", "")
    if not sha:
        try:
            sha = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            ).stdout.strip()
        except OSError:
            sha = ""
    libs = {p: version(p) for p in ("numpy", "pandas", "lightgbm", "scipy", "pyarrow")}
    return {
        "illiquidiq": __version__,
        "git_sha": sha or "unknown",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "seed": cfg.seed,
        "config": cfg.source,
        "config_hash": cfg.hash,
        **{f"lib_{k}": v for k, v in libs.items()},
    }


def stage_generate(cfg: Config, data_dir: Path) -> dict[str, Any]:
    gm = generate_market(cfg)
    write_market(gm, data_dir)
    return gm.meta


def stage_train(market: MarketData, cfg: Config, model_dir: Path | None) -> tuple[ModelBundle, Any]:
    splits = make_splits(market, cfg)
    bundle, info = fit_bundle(market, splits, cfg)
    if model_dir is not None:
        bundle = save_bundle(
            model_dir, bundle.models, bundle.calibrators, bundle.feature_list, bundle.cfg_hash, bundle.extra
        )
    return bundle, splits


def stage_evaluate(
    market: MarketData, bundle: ModelBundle, splits: Any, cfg: Config, out: Path, timings: Timings
) -> dict[str, Any]:
    with timings.timed("backtest"):
        res = run_backtest(market, splits, bundle, cfg)
    with timings.timed("metrics"):
        data = {
            "load": market.cache.get("load_counts", {}),
            "cleaning": prepare_context(market, cfg)["clean_stats"],
            "rejections_by_code": pd.concat([market.rejections, res.rejections])["code"]
            .value_counts()
            .sort_index()
            .to_dict(),
        }
        metrics, aux = build_metrics(res, cfg, {**bundle.extra, "version": bundle.version, "data": data})
    with timings.timed("write_outputs"):
        write_parquet(res.valuations, out / "valuations.parquet", sort_by=["isin", "as_of"])
        rej = pd.concat([market.rejections.assign(as_of=pd.NaT), res.rejections], ignore_index=True)
        rej["row"] = rej["row"].astype("int64")
        rej["as_of"] = pd.to_datetime(rej["as_of"]).astype("datetime64[ns]")
        write_parquet(
            rej.astype({"key": str, "detail": str, "code": str, "table": str}),
            out / "rejections.parquet",
            sort_by=["table", "row", "code"],
        )
    with timings.timed("benchmark"):
        perf = {
            "pricing": bench_pricing(market),
            "engine": bench_engine(Valuator(bundle, cfg), market, res.rows[["isin", "as_of"]]),
        }
    with timings.timed("scenarios"):
        metrics["scenarios"] = run_scenarios(cfg, bundle, timings, holidays(cfg), generate_market)
    with timings.timed("report"):
        env = environment(cfg)
        write_report(res, metrics, aux, {**timings.as_dict()}, env, out)
    metrics["_perf"] = perf
    metrics["_env"] = env
    return metrics


def run_all(cfg: Config, out: Path, data_dir: Path) -> dict[str, Any]:
    timings = Timings(budget_s=float(cfg.runtime["time_budget_s"]))
    with timings.timed("generate"):
        stage_generate(cfg, data_dir)
    with timings.timed("load_validate"):
        market = load_market(data_dir, holidays(cfg))
    with timings.timed("features_context"):
        prepare_context(market, cfg)
    with timings.timed("train_calibrate"):
        bundle, splits = stage_train(market, cfg, out / "models")
    metrics = stage_evaluate(market, bundle, splits, cfg, out, timings)
    perf, env = metrics.pop("_perf"), metrics.pop("_env")
    t = timings.as_dict()
    (out / "timings.json").write_text(
        json.dumps({**t, "performance": perf, "environment": env}, indent=2) + "\n"
    )
    return {"metrics": metrics, "timings": t, "performance": perf}


def _scenario_line(m: dict[str, Any]) -> list[str]:
    ok = [r for r in m.get("scenarios", {}).get("results", []) if "skipped" not in r]
    if not ok:
        return []
    lo = min(ok, key=lambda r: r["coverage_90"]["aci"])
    return [
        f" Frozen-model scenarios    {len(ok)} run | worst 90% coverage: ACI "
        f"{lo['coverage_90']['aci']:.3f} / frozen {lo['coverage_90']['frozen']:.3f} ({lo['name']})"
    ]


def summary_table(result: dict[str, Any]) -> str:
    m, t = result["metrics"], result["timings"]
    p = m["point"]["y_true"]
    ex = m["interval"]["exchangeable_trades"]
    rec = m["calibration_under_shift"]["recovery"]
    lines = [
        "=" * 64,
        " IlliquidIQ run summary",
        "=" * 64,
        f" MAE vs true spread (bps)   GBM {p['gbm']['mae']:7.2f} | last trade {p['carry']['mae']:7.2f}"
        f" | matrix {p['matrix']['mae']:7.2f}",
        " Coverage, held-out trades  "
        + " | ".join(f"{n}%: {ex[f'static_{n}']['coverage']:.3f}" for n in ("80", "90", "95")),
        f" Worst-group gap (90%)      pooled {m['interval']['worst_group_gap_90']['pooled']:.3f} | Mondrian "
        f"{m['interval']['worst_group_gap_90']['mondrian']:.3f}",
        f" Stress recovery (days)     static {rec.get('static', {}).get('days_to_recover')} | ACI "
        f"{rec.get('aci', {}).get('days_to_recover')}",
        *_scenario_line(m),
        f" Pricing core               {result['performance']['pricing']['vector_bonds_per_s']:,.0f} bonds/s (vector)",
        f" Total runtime              {t['total_s']:.1f} s  (budget {t['budget_s']:.0f} s)",
        "=" * 64,
    ]
    return "\n".join(lines)
