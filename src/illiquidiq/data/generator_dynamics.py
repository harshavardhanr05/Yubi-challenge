"""Market dynamics for the synthetic market: factors, credit events, trading microstructure.

Generator-only module (NFR-04): every parameter comes from ``cfg.generator``. The pieces are
what makes the tape look like a real corporate-bond market rather than an additive formula:

* a fat-tailed market credit factor with calm/turbulent volatility regimes and a stress window,
* sector factors whose stress shock is uneven (realty and NBFC hit hard, PSU barely moves),
* idiosyncratic credit events that decay slowly, and spreads that widen *before* a downgrade,
* a thin, bursty tape: liquidity dries up in stress, trades print at bid or offer (sellers
  dominate in stress), and some prints are stale.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Factors:
    market: np.ndarray  # (n_days,) market credit factor, bps
    sector: dict[str, np.ndarray]  # sector -> (n_days,) sector factor, bps
    stress: np.ndarray  # (n_days,) bool: inside the stress window
    window: tuple[int, int]


def _unit_t(rng: np.random.Generator, df: float, size: int | tuple[int, int]) -> np.ndarray:
    """Student-t innovations rescaled to unit variance (df <= 2 falls back to Gaussian)."""
    if df <= 2.0:
        return rng.standard_normal(size)
    return rng.standard_t(df, size) / np.sqrt(df / (df - 2.0))


def _regime(g: dict[str, Any], n_days: int, rng: np.random.Generator) -> np.ndarray:
    """Two-state (calm / turbulent) Markov chain returning a volatility multiplier per day."""
    rg = g["spread"]["market"]["regime"]
    p_in, p_out, mult = float(rg["p_enter"]), float(rg["p_exit"]), float(rg["vol_multiplier"])
    u = rng.random(n_days)
    state, out = False, np.ones(n_days)
    for t in range(n_days):
        state = (u[t] < p_in) if not state else (u[t] >= p_out)
        out[t] = mult if state else 1.0
    return out


def market_factors(g: dict[str, Any], n_days: int, sectors: list[str], rng: np.random.Generator) -> Factors:
    mk, st, sf = g["spread"]["market"], g["stress"], g["spread"]["sector_factor"]
    s0 = int(float(st["start_frac"]) * n_days)
    s1 = min(n_days - 1, s0 + int(st["length_days"]) - 1)
    stress = np.zeros(n_days, dtype=bool)
    stress[s0 : s1 + 1] = True
    vol = _regime(g, n_days, rng) * np.where(stress, float(st["vol_multiplier"]), 1.0)
    df = float(mk["t_df"])
    eps_m = _unit_t(rng, df, n_days)
    eps_s = _unit_t(rng, df, (len(sectors), n_days))
    m = np.zeros(n_days)
    fk = {k: np.zeros(n_days) for k in sectors}
    jumps = {k: float(st["sector_jump_bps"].get(k, 0.0)) for k in sectors}
    for t in range(1, n_days):
        m[t] = float(mk["phi"]) * m[t - 1] + float(mk["sigma_bps"]) * vol[t] * eps_m[t]
        for j, k in enumerate(sectors):
            fk[k][t] = float(sf["phi"]) * fk[k][t - 1] + float(sf["sigma_bps"]) * vol[t] * eps_s[j, t]
        if t == s0:
            m[t] += float(st["jump_bps"])
            for k in sectors:
                fk[k][t] += jumps[k]
    return Factors(m, fk, stress, (s0, s1))


def credit_event_addon(
    g: dict[str, Any], rating0: np.ndarray, path: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """(n_issuers, n_days) spread add-on: decaying idiosyncratic jumps plus pre-downgrade widening."""
    ce, pre = g["credit_events"], g["downgrade_precursor"]
    n_iss, n_days = path.shape
    hazard = (
        float(ce["rate_per_issuer_year"])
        / float(ce["trading_days_per_year"])
        * np.exp(float(ce["hazard_per_notch"]) * rating0)
    )
    hit = rng.random((n_iss, n_days)) < hazard[:, None]
    lo, hi = (float(x) for x in ce["jump_bps"])
    size = np.exp(rng.uniform(np.log(lo), np.log(hi), (n_iss, n_days)))
    decay = 0.5 ** (1.0 / float(ce["half_life_days"]))
    out = np.zeros((n_iss, n_days))
    for t in range(n_days):
        out[:, t] = (out[:, t - 1] * decay if t else 0.0) + hit[:, t] * size[:, t]
    lead, per_notch = int(pre["lead_days"]), float(pre["bps_per_notch"])
    notches = np.diff(path, axis=1, prepend=path[:, :1])
    for i, t in zip(*np.nonzero(notches > 0), strict=True):
        a = max(0, t - lead)
        out[i, a:t] += per_notch * notches[i, t] * np.linspace(0.0, 1.0, t - a, endpoint=False)
    return out


def trade_intensity(
    g: dict[str, Any], base_p: np.ndarray, stress: np.ndarray, rng: np.random.Generator
) -> np.ndarray:
    """(n_bonds, n_days) trade probability: AR(1) bursts around the bond's base rate, drought in stress."""
    lq = g["liquidity"]
    bu = lq["burst"]
    phi, sig = float(bu["phi"]), float(bu["sigma"])
    n_b, n_d = len(base_p), len(stress)
    z = np.zeros((n_b, n_d))
    eps = rng.standard_normal((n_b, n_d)) * sig
    for t in range(1, n_d):
        z[:, t] = phi * z[:, t - 1] + eps[:, t]
    norm = np.exp(-0.5 * sig**2 / (1.0 - phi**2))  # keeps the mean intensity at the base rate
    drought = np.where(stress, float(lq["stress_multiplier"]), 1.0)
    return np.clip(base_p[:, None] * np.exp(z) * norm * drought[None, :], 0.0, float(lq["max_p"]))


def execution_spread(
    g: dict[str, Any],
    s_true: np.ndarray,
    rating: np.ndarray,
    qty: np.ndarray,
    in_stress: np.ndarray,
    stale_value: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Observed spread before noise: bid/offer side, stress sell pressure and stale prints."""
    ms = g["microstructure"]
    hs = ms["half_spread_bps"]
    half = (float(hs["base"]) + float(hs["per_notch"]) * rating) * (qty / np.median(qty)) ** -float(
        hs["size_exp"]
    )
    p_sell = np.clip(float(ms["sell_prob"]) + float(ms["stress_sell_bias"]) * in_stress, 0.0, 1.0)
    side = np.where(rng.random(len(qty)) < p_sell, 1.0, -1.0)  # customer sells -> higher spread
    stale = rng.random(len(qty)) < float(ms["stale_share"])
    mid = np.where(stale, stale_value, s_true)
    return mid + side * half
