"""EC-37: the vectorised pricer reproduces the scalar path to 1e-10 for a large batch."""

from datetime import date, timedelta

import numpy as np

from illiquidiq.core import (
    BondSpec,
    Calendar,
    DayCount,
    build_cashflow_matrix,
    build_cashflows,
    dirty_price_from_yield,
    price_vector,
    pricing_state,
)


def test_large_batch_vector_matches_scalar() -> None:
    rng = np.random.default_rng(7)
    cal = Calendar()
    dcs = list(DayCount)
    specs, states, settles = [], [], []
    for i in range(400):
        freq = int(rng.choice([0, 1, 2, 4, 12]))
        issue = date(2018, 1, 1) + timedelta(days=int(rng.integers(0, 2000)))
        mat = issue + timedelta(days=int(rng.integers(400, 30 * 365)))
        spec = BondSpec(
            f"INE{i:08d}1",
            issue,
            mat,
            0.0 if freq == 0 else float(rng.uniform(0, 0.15)),
            freq,
            dcs[i % len(dcs)],
        )
        cfs = build_cashflows(spec, cal)
        settle = issue + timedelta(days=int(rng.integers(0, (mat - issue).days)))
        specs.append((spec, cfs))
        settles.append(settle)
        states.append(pricing_state(spec, cfs, settle))
    # replicate to a 100k batch: the vector path has no per-bond Python loop
    reps = 250
    cfm = build_cashflow_matrix(states * reps)
    ys = rng.uniform(0.0, 0.2, size=len(states))
    vec = price_vector(cfm, np.tile(ys, reps))
    assert vec.shape == (100_000,)
    for i, ((spec, cfs), s) in enumerate(zip(specs, settles, strict=True)):
        ref = dirty_price_from_yield(spec, cfs, s, float(ys[i]))
        assert abs(vec[i] - ref) < 1e-10
        assert abs(vec[i + len(states) * (reps - 1)] - ref) < 1e-10
    # (n, k) yields price several spreads at once
    multi = price_vector(build_cashflow_matrix(states), np.stack([ys, ys + 0.01], axis=1), clean=True)
    assert multi.shape == (len(states), 2) and np.all(multi[:, 0] > multi[:, 1])
