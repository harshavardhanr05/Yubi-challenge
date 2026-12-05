"""Pricing-core throughput: scalar loop vs vectorised CashflowMatrix (FR-23).

uv run python benchmarks/bench_pricing.py [--config configs/fast.yaml] [--batch 100000]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from illiquidiq.config import load_config
from illiquidiq.core import build_cashflow_matrix, price_vector, pricing_state
from illiquidiq.core.pricing import dirty_from_state
from illiquidiq.data.generator import generate_market
from illiquidiq.data.io import load_market, write_market
from illiquidiq.pipeline import holidays
from illiquidiq.utils.logging import set_logging


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/fast.yaml")
    ap.add_argument("--data", default="data/generated")
    ap.add_argument("--batch", type=int, default=100_000)
    args = ap.parse_args()
    set_logging(False)
    cfg = load_config(args.config)
    data = Path(args.data)
    if not (data / "bonds.parquet").exists():
        write_market(generate_market(cfg), data)
    md = load_market(data, holidays(cfg))
    specs, cfs = md.specs(), md.cashflows()
    settle = pd.Timestamp(md.curves["date"].max()).date()
    live = [i for i, s in specs.items() if s.issue_date < settle < s.maturity_date]
    t0 = time.perf_counter()
    states = [pricing_state(specs[i], cfs[i], settle) for i in live]
    t_state = time.perf_counter() - t0
    reps = max(1, args.batch // len(states))
    batch = states * reps
    y = np.full(len(batch), 0.085)
    t0 = time.perf_counter()
    for s in batch[:20_000]:
        dirty_from_state(s, 0.085)
    scalar_rate = min(len(batch), 20_000) / (time.perf_counter() - t0)
    cfm = build_cashflow_matrix(batch)
    lat = []
    for _ in range(10):
        t0 = time.perf_counter()
        price_vector(cfm, y)
        lat.append(time.perf_counter() - t0)
    one_k = build_cashflow_matrix(batch[:1000])
    lat_1k = []
    for _ in range(200):
        t0 = time.perf_counter()
        price_vector(one_k, y[:1000])
        lat_1k.append(time.perf_counter() - t0)
    out = {
        "bonds_in_batch": len(batch),
        "pricing_state_build_per_bond_us": 1e6 * t_state / len(states),
        "scalar_bonds_per_s": scalar_rate,
        "vector_bonds_per_s": len(batch) / float(np.median(lat)),
        "vector_speedup": (len(batch) / float(np.median(lat))) / scalar_rate,
        "batch_1000_p50_ms": 1e3 * float(np.percentile(lat_1k, 50)),
        "batch_1000_p99_ms": 1e3 * float(np.percentile(lat_1k, 99)),
    }
    print(json.dumps({k: round(v, 3) for k, v in out.items()}, indent=2))


if __name__ == "__main__":
    main()
