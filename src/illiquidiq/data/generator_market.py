"""True-spread process and trade tape for the synthetic market (SRS 7.4).

Generator-only module: reads ``cfg.generator`` parameters passed in by generator.py.
"""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from illiquidiq.core import (
    Calendar,
    InterpolatedCurve,
    NelsonSiegelCurve,
    build_cashflow_matrix,
    build_cashflows,
    price_vector,
    pricing_state,
)
from illiquidiq.data.generator_dynamics import (
    credit_event_addon,
    execution_spread,
    market_factors,
    trade_intensity,
)
from illiquidiq.data.market import bond_spec_from_row
from illiquidiq.data.schema import RATINGS


def gen_spreads(
    g: dict[str, Any],
    issuers: pd.DataFrame,
    path: np.ndarray,
    bonds: pd.DataFrame,
    days: list[date],
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, tuple[date, date]]:
    sp = g["spread"]
    n_days = len(days)
    sec_names = sorted(g["sector_mix"])
    fac = market_factors(g, n_days, sec_names, rng)
    m, (s0, s1) = fac.market, fac.window
    n_iss = len(issuers)
    drift = sp["issuer_drift"]
    v = np.zeros((n_iss, n_days))
    for t in range(1, n_days):
        v[:, t] = float(drift["phi"]) * v[:, t - 1] + float(drift["sigma_bps"]) * rng.standard_normal(n_iss)
    iss_idx = pd.Index(issuers["issuer_id"]).get_indexer(bonds["issuer_id"])
    r = path[iss_idx]  # (n_bonds, n_days) rating index
    level = np.array([float(sp["level_bps"][x]) for x in RATINGS])[r]
    theta = float(sp["slope_bps_per_log_year"]["base"]) + float(sp["slope_bps_per_log_year"]["per_notch"]) * r
    beta = float(sp["market"]["beta_base"]) + float(sp["market"]["beta_per_notch"]) * r
    sector = issuers["sector"].map(lambda k: float(sp["sector_premium_bps"][k])).to_numpy()[iss_idx]
    sec_row = pd.Index(sec_names).get_indexer(issuers["sector"])[iss_idx]
    sec_fac = float(sp["sector_factor"]["loading"]) * np.stack([fac.sector[k] for k in sec_names])[sec_row]
    credit = credit_event_addon(g, path[:, 0], path, rng)[iss_idx]
    senior = bonds["seniority"].map(lambda k: float(sp["seniority_bps"][k])).to_numpy()
    log_size = np.log(bonds["issue_size_cr"].to_numpy())
    illiq = float(sp["illiquidity_bps_per_log_size"]) * (log_size.mean() - log_size)
    e_b = rng.normal(0.0, float(sp["bond_sigma_bps"]), len(bonds))
    day_ns = pd.to_datetime(pd.Series(days)).to_numpy().astype("datetime64[D]")
    mat = pd.to_datetime(bonds["maturity_date"]).to_numpy().astype("datetime64[D]")
    iss = pd.to_datetime(bonds["issue_date"]).to_numpy().astype("datetime64[D]")
    ttm = np.maximum((mat[:, None] - day_ns[None, :]).astype(np.int64) / 365.0, 0.0)
    s = (
        level
        + sector[:, None]
        + theta * np.log1p(ttm)
        + issuers["u"].to_numpy()[iss_idx][:, None]
        + v[iss_idx]
        + beta * (1.0 + float(sp["market"]["tenor_beta"]) * np.log1p(ttm)) * m[None, :]
        + sec_fac
        + credit
        + illiq[:, None] * (1.0 + float(sp["illiquidity_stress_mult"]) * fac.stress[None, :])
        + (senior + e_b)[:, None]
    )
    s = np.maximum(float(sp["scale"]) * s, float(sp["floor_bps"]))
    alive = (iss[:, None] <= day_ns[None, :]) & (day_ns[None, :] < mat[:, None])
    b_idx, t_idx = np.nonzero(alive)
    out = pd.DataFrame(
        {
            "isin": bonds["isin"].to_numpy()[b_idx],
            "date": pd.to_datetime(day_ns[t_idx]),
            "spread_bps": np.round(s[b_idx, t_idx], 6),
        }
    )
    out.attrs["matrix"] = s
    out.attrs["alive"] = alive
    out.attrs["stress"] = fac.stress
    return out, (days[s0], days[s1])


def _published_curve(betas: np.ndarray, g: dict[str, Any]) -> InterpolatedCurve:
    tenors = np.array(g["curve"]["tenors"], dtype=float)
    ys = np.round(NelsonSiegelCurve(*betas, lam=float(g["curve"]["lam"])).yield_at(tenors), 6)
    return InterpolatedCurve(tenors, ys / 100.0)


def gen_trades(
    g: dict[str, Any],
    issuers: pd.DataFrame,
    path: np.ndarray,
    bonds: pd.DataFrame,
    days: list[date],
    true_spreads: pd.DataFrame,
    betas: np.ndarray,
    cal: Calendar,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Bernoulli(p_i) trading per bond-day; noisy observed spreads priced through the core."""
    lq, nz, ts = g["liquidity"], g["noise"], g["trade_size_cr"]
    s_mat: np.ndarray = true_spreads.attrs["matrix"]
    alive: np.ndarray = true_spreads.attrs["alive"]
    iss_idx = pd.Index(issuers["issuer_id"]).get_indexer(bonds["issuer_id"])
    size = bonds["issue_size_cr"].to_numpy()
    rating0 = path[iss_idx, 0]
    p = (
        float(lq["base_p"])
        * (size / np.median(size)) ** float(lq["size_elasticity"])
        * np.exp(float(lq["per_notch"]) * rating0)
        * np.exp(rng.normal(0, float(lq["dispersion"]), len(bonds)))
        * float(lq.get("multiplier", 1.0))
    )
    p = np.clip(p, 0.0, float(lq["max_p"]))
    stress: np.ndarray = true_spreads.attrs["stress"]
    traded = alive & (rng.random(alive.shape) < trade_intensity(g, p, stress, rng))
    b_ev, t_ev = np.nonzero(traded)
    extra = float(lq["extra_trade_p"])
    n_tr = 1 + (rng.random(len(b_ev)) < extra) + (rng.random(len(b_ev)) < extra / 2)
    b_tr, t_tr = np.repeat(b_ev, n_tr), np.repeat(t_ev, n_tr)
    ev_of_trade = np.repeat(np.arange(len(b_ev)), n_tr)
    n = len(b_tr)
    qty = np.exp(rng.normal(float(ts["log_mean"]), float(ts["log_sigma"]), n))
    in_stress = stress[t_tr].astype(float)
    scale = float(nz["sigma0_bps"]) * (1.0 + float(nz["kappa"]) / np.sqrt(qty))
    scale = scale * np.where(in_stress > 0, float(nz["stress_multiplier"]), 1.0)
    eta = rng.standard_t(int(nz["t_df"]), n) * scale
    out_mask = rng.random(n) < float(nz["outlier_share"])
    lo_o, hi_o = (float(x) for x in nz["outlier_bps"])
    eta += out_mask * rng.choice([-1.0, 1.0], n) * rng.uniform(lo_o, hi_o, n)
    lag = rng.integers(1, int(g["microstructure"]["stale_max_lag_days"]) + 1, n)
    stale_mid = s_mat[b_tr, np.maximum(t_tr - lag, 0)]
    spread = execution_spread(g, s_mat[b_tr, t_tr], rating0[b_tr], qty, in_stress, stale_mid, rng) + eta
    specs = [bond_spec_from_row(r) for r in bonds.to_dict(orient="records")]
    cfs = [build_cashflows(sp, cal) for sp in specs]
    curves: dict[int, InterpolatedCurve] = {}
    states, cy = [], np.empty(len(b_ev))
    settles = []
    for e, (b, t) in enumerate(zip(b_ev, t_ev, strict=True)):
        settle = cal.add_business_days(days[t], 1)
        if settle >= specs[b].maturity_date:
            settle = days[t]
        st = pricing_state(specs[b], cfs[b], settle)
        if t not in curves:
            curves[t] = _published_curve(betas[t], g)
        cy[e] = curves[t].yield_at(st.time_to_maturity)
        states.append(st)
        settles.append(settle)
    y = cy[ev_of_trade] + spread / 1e4
    cfm = build_cashflow_matrix([states[e] for e in ev_of_trade]) if n else None
    clean = price_vector(cfm, y, clean=True) if cfm is not None else np.empty(0)
    trades = pd.DataFrame(
        {
            "trade_id": [f"T{i:09d}" for i in range(n)],
            "isin": bonds["isin"].to_numpy()[b_tr],
            "trade_date": pd.to_datetime(np.array(days, dtype="datetime64[D]")[t_tr]),
            "settle_date": pd.to_datetime(np.array(settles, dtype="datetime64[D]")[ev_of_trade]) if n else [],
            "clean_price": np.round(clean, 4),
            "yield_pct": np.round(y * 100, 4),
            "quantity_cr": np.round(qty, 3),
        }
    )
    ok = (trades["clean_price"] > 0) & (trades["clean_price"] <= 300)
    return trades[ok].reset_index(drop=True)
