"""Market dynamics of the synthetic generator: uneven stress, spread-leads-rating, bursts, microstructure.

These are properties of the generator (SRS 7.4 extension, EC-62 realism); the model never sees them.
"""

from __future__ import annotations

import copy

import numpy as np

from illiquidiq.config import Config
from illiquidiq.data.generator_dynamics import (
    credit_event_addon,
    execution_spread,
    market_factors,
    trade_intensity,
)

SECTORS = ["BANK", "NBFC", "PSU", "REALTY"]


def test_factors_deterministic_and_stress_is_uneven(test_cfg: Config) -> None:
    g = test_cfg.generator
    a = market_factors(g, 200, SECTORS, np.random.default_rng(1))
    b = market_factors(g, 200, SECTORS, np.random.default_rng(1))
    assert np.array_equal(a.market, b.market) and np.array_equal(a.sector["REALTY"], b.sector["REALTY"])
    s0, s1 = a.window
    assert a.stress.sum() == s1 - s0 + 1 == int(g["stress"]["length_days"])
    # realty is hit harder than PSU by roughly the configured difference of sector jumps
    gap = a.sector["REALTY"][s0] - a.sector["PSU"][s0]
    configured = g["stress"]["sector_jump_bps"]["REALTY"] - g["stress"]["sector_jump_bps"]["PSU"]
    assert gap > 0.6 * configured


def test_market_factor_has_fat_tails(test_cfg: Config) -> None:
    g = copy.deepcopy(test_cfg.generator)
    g["stress"]["jump_bps"] = 0.0
    m = market_factors(g, 3000, SECTORS, np.random.default_rng(3)).market
    d = np.diff(m)
    kurt = np.mean((d - d.mean()) ** 4) / d.var() ** 2
    assert kurt > 3.3  # Student-t innovations: heavier than Gaussian (kurtosis 3)


def test_spread_leads_downgrade(test_cfg: Config) -> None:
    g = copy.deepcopy(test_cfg.generator)
    g["credit_events"]["rate_per_issuer_year"] = 0.0  # isolate the pre-downgrade ramp
    lead = int(g["downgrade_precursor"]["lead_days"])
    path = np.full((1, 120), 3, dtype=np.int64)
    path[0, 80:] = 4  # one-notch downgrade on day 80
    add = credit_event_addon(g, path[:, 0], path, np.random.default_rng(0))[0]
    assert np.all(add[: 80 - lead] == 0) and add[80] == 0
    ramp = add[80 - lead : 80]
    assert np.all(np.diff(ramp) > 0) and ramp[-1] < float(g["downgrade_precursor"]["bps_per_notch"])


def test_credit_events_decay_and_hit_lower_ratings_more(test_cfg: Config) -> None:
    g = copy.deepcopy(test_cfg.generator)
    g["credit_events"]["rate_per_issuer_year"] = 2.0
    path = np.vstack([np.zeros((400, 300), dtype=np.int64), np.full((400, 300), 10, dtype=np.int64)])
    add = credit_event_addon(g, path[:, 0], path, np.random.default_rng(5))
    assert add[400:].mean() > add[:400].mean()  # hazard rises with the rating index
    assert add.min() >= 0.0


def test_trade_intensity_mean_and_drought(test_cfg: Config) -> None:
    g = test_cfg.generator
    stress = np.zeros(400, dtype=bool)
    stress[300:340] = True
    p = trade_intensity(g, np.full(600, 0.1), stress, np.random.default_rng(2))
    assert abs(p[:, :300].mean() - 0.1) < 0.02  # bursts preserve the base rate
    assert (
        p[:, 300:340].mean() < 0.75 * p[:, :300].mean()
        if g["liquidity"]["stress_multiplier"] <= 0.5
        else True
    )
    assert p.max() <= float(g["liquidity"]["max_p"])


def test_execution_spread_sell_pressure_and_stale(test_cfg: Config) -> None:
    g = copy.deepcopy(test_cfg.generator)
    n = 20000
    z, q = np.zeros(n), np.ones(n)
    rng = np.random.default_rng(4)
    calm = execution_spread(g, z, z, q, np.zeros(n), z, rng)
    busy = execution_spread(g, z, z, q, np.ones(n), z, rng)
    assert abs(calm.mean()) < 0.15 * np.abs(calm).mean()  # symmetric around the mid when calm
    assert busy.mean() > 0.2 * np.abs(busy).mean()  # sellers dominate in stress: prints above mid
    g["microstructure"]["stale_share"] = 1.0
    stale = execution_spread(g, z, z, q, np.zeros(n), np.full(n, 50.0), rng)
    assert np.abs(stale - 50.0).max() < 2 * float(g["microstructure"]["half_spread_bps"]["base"]) + 1
