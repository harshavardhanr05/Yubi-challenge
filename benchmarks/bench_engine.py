"""Valuation-engine throughput and batch latency (FR-23).

uv run python benchmarks/bench_engine.py [--config configs/fast.yaml]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from illiquidiq.config import load_config
from illiquidiq.data.generator import generate_market
from illiquidiq.data.io import load_market, write_market
from illiquidiq.engine.valuator import Valuator
from illiquidiq.features.builder import prepare_context
from illiquidiq.pipeline import holidays, stage_train
from illiquidiq.utils.logging import set_logging


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/fast.yaml")
    ap.add_argument("--data", default="data/generated")
    args = ap.parse_args()
    set_logging(False)
    cfg = load_config(args.config)
    data = Path(args.data)
    if not (data / "bonds.parquet").exists():
        write_market(generate_market(cfg), data)
    md = load_market(data, holidays(cfg))
    t0 = time.perf_counter()
    prepare_context(md, cfg)
    t_ctx = time.perf_counter() - t0
    t0 = time.perf_counter()
    bundle, _ = stage_train(md, cfg, None)
    t_train = time.perf_counter() - t0
    val = Valuator(bundle, cfg)
    as_of = md.curves["date"].iloc[-1]
    bonds = md.bonds[
        (md.bonds["issue_date"] < as_of) & (md.bonds["maturity_date"] > as_of + pd.Timedelta(days=7))
    ]
    grid = pd.DataFrame({"isin": bonds["isin"], "as_of": as_of})
    val.value(md, grid.head(50))  # warm caches
    lat = {}
    for size in (100, 1000, len(grid)):
        g = grid.head(size)
        runs = []
        for _ in range(5):
            t0 = time.perf_counter()
            val.value(md, g)
            runs.append(time.perf_counter() - t0)
        lat[size] = runs
    full = len(grid)
    out = {
        "tape_clean_and_index_s": t_ctx,
        "train_calibrate_s": t_train,
        "batch_1000_p50_s": float(np.percentile(lat[1000], 50)),
        "batch_1000_p99_s": float(np.percentile(lat[1000], 99)),
        "batch_100_p50_s": float(np.percentile(lat[100], 50)),
        f"full_universe_{full}_p50_s": float(np.percentile(lat[full], 50)),
        "valuations_per_s": full / float(np.median(lat[full])),
    }
    print(json.dumps({k: round(v, 4) for k, v in out.items()}, indent=2))


if __name__ == "__main__":
    main()
