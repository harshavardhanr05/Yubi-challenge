"""Synthetic market with known ground truth (FR-09, SRS 7.4).

This is the ONLY module that reads ``cfg.generator`` (NFR-04): spread levels, rating
premia and noise parameters never reach the feature, model or engine layers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import numpy as np
import pandas as pd

from illiquidiq.config import Config
from illiquidiq.core import Calendar, NelsonSiegelCurve, add_months
from illiquidiq.data.generator_market import gen_spreads, gen_trades
from illiquidiq.data.schema import RATINGS, SECTORS, SENIORITIES
from illiquidiq.utils.seeding import child_rng

HY = RATINGS.index("BB_AND_BELOW")
NR = RATINGS.index("NR")


@dataclass
class GeneratedMarket:
    issuers: pd.DataFrame
    bonds: pd.DataFrame
    curves: pd.DataFrame
    true_spreads: pd.DataFrame
    trades: pd.DataFrame
    meta: dict[str, Any] = field(default_factory=dict)


def _choice(rng: np.random.Generator, mix: dict[Any, float], n: int) -> np.ndarray:
    keys = list(mix)
    p = np.array([float(mix[k]) for k in keys])
    return np.array(keys, dtype=object)[rng.choice(len(keys), size=n, p=p / p.sum())]


def _gen_issuers(g: dict[str, Any], rng: np.random.Generator) -> pd.DataFrame:
    n = int(g["n_issuers"])
    ratings = np.array([RATINGS.index(r) for r in _choice(rng, g["rating_mix"], n)])
    shift = int(g.get("rating_shift_notches", 0))
    ratings = np.where(ratings < HY, np.minimum(ratings + shift, HY), ratings)
    return pd.DataFrame(
        {
            "issuer_id": [f"ISS{i:05d}" for i in range(n)],
            "sector": _choice(rng, g["sector_mix"], n).astype(str),
            "rating0": ratings,
            "u": rng.normal(0.0, float(g["spread"]["issuer_sigma_bps"]), n),
        }
    )


def _gen_ratings(g: dict[str, Any], rating0: np.ndarray, n_days: int, rng: np.random.Generator) -> np.ndarray:
    """Monthly Markov migration: mostly diagonal with a small downgrade drift."""
    rc = g["ratings"]
    path = np.empty((len(rating0), n_days), dtype=np.int64)
    cur = rating0.copy()
    for t in range(n_days):
        if t > 0 and t % int(rc["transition_every_days"]) == 0:
            u = rng.random(len(cur))
            movable = cur != NR
            down = movable & (u < rc["p_downgrade"]) & (cur < HY)
            up = movable & (u > 1 - rc["p_upgrade"]) & (cur > 0)
            cur = cur + down.astype(np.int64) - up.astype(np.int64)
        path[:, t] = cur
    return path


def _rating_history(path: np.ndarray, days: list[date], start: date) -> list[str]:
    out = []
    for row in path:
        hist = [{"date": (start - timedelta(days=3650)).isoformat(), "rating": RATINGS[row[0]]}]
        changes = np.nonzero(np.diff(row))[0] + 1
        hist += [{"date": days[t].isoformat(), "rating": RATINGS[row[t]]} for t in changes]
        out.append(json.dumps(hist))
    return out


def _gen_curves(
    g: dict[str, Any], days: list[date], rng: np.random.Generator
) -> tuple[pd.DataFrame, np.ndarray]:
    """Nelson-Siegel betas follow a daily AR(1); returns the published table and betas."""
    cc = g["curve"]
    mean = np.array(cc["ns_mean"], dtype=float)
    sig = np.array(cc["ns_sigma"], dtype=float)
    betas = np.empty((len(days), 3))
    b = mean.copy()
    for t in range(len(days)):
        b = mean + float(cc["ns_phi"]) * (b - mean) + sig * rng.standard_normal(3)
        betas[t] = b
    tenors = np.array(cc["tenors"], dtype=float)
    missing = rng.random(len(days)) < float(cc.get("missing_share", 0.0))
    missing[0] = False
    rows = []
    for t, d in enumerate(days):
        if missing[t]:
            continue
        ns = NelsonSiegelCurve(*betas[t], lam=float(cc["lam"]))
        ys = np.round(ns.yield_at(tenors), 6)
        rows.extend(
            {"date": d, "tenor_years": float(k), "yield_pct": float(y)}
            for k, y in zip(tenors, ys, strict=True)
        )
    return pd.DataFrame(rows), betas


def _gen_bonds(
    g: dict[str, Any], issuers: pd.DataFrame, days: list[date], rng: np.random.Generator
) -> pd.DataFrame:
    ic, sp = g["instruments"], g["spread"]
    start, end = days[0], days[-1]
    lo, hi = (int(x) for x in g["bonds_per_issuer"])
    counts = rng.integers(lo, hi + 1, size=len(issuers))
    ns_mean = NelsonSiegelCurve(*(np.array(g["curve"]["ns_mean"]) / 100), lam=float(g["curve"]["lam"]))
    rows: list[dict[str, Any]] = []
    b = 0
    for iss, k in zip(issuers.itertuples(index=False), counts, strict=True):
        for _ in range(int(k)):
            long = rng.random() < float(ic["long_tenor_share"])
            years = float(ic["long_tenor_years"]) if long else rng.uniform(*ic["tenor_years"])
            months = max(12, int(round(years * 12)))
            if rng.random() < float(ic["issued_before_start_share"]):
                age = int(rng.uniform(0, max(1, months * 30.4 - 45)))
                issue = start - timedelta(days=age)
            else:
                issue = days[int(rng.integers(0, int(0.9 * len(days))))]
            maturity = add_months(issue, months)
            zero = rng.random() < float(ic["zero_share"])
            freq = 0 if zero else int(_choice(rng, ic["freq_mix"], 1)[0])
            dc = str(_choice(rng, ic["day_count_mix"], 1)[0])
            par = (
                float(ns_mean.yield_at(months / 12)) * 100
                + float(sp["level_bps"][RATINGS[iss.rating0]]) / 100
            )
            coupon = 0.0 if zero else round(par, 2)
            amort, step = "", ""
            if freq and months >= 36 and rng.random() < float(ic["amortizing_share"]):
                ds = [add_months(maturity, -24), add_months(maturity, -12), maturity]
                amort = json.dumps(
                    [
                        {"date": d.isoformat(), "pct_of_face": p}
                        for d, p in zip(ds, (33.33, 33.33, 33.34), strict=True)
                    ]
                )
            elif freq and rng.random() < float(ic["step_up_share"]):
                step = json.dumps(
                    [
                        {
                            "from_date": add_months(issue, months // 2).isoformat(),
                            "coupon_rate": round(coupon + 0.5, 2),
                        }
                    ]
                )
            size = float(np.exp(rng.normal(g["issue_size_cr"]["log_mean"], g["issue_size_cr"]["log_sigma"])))
            rows.append(
                {
                    "isin": f"INE{b:08X}{b % 10}",
                    "issuer_id": iss.issuer_id,
                    "issue_date": issue,
                    "maturity_date": maturity,
                    "first_coupon_date": None,
                    "coupon_rate": coupon,
                    "coupon_freq": freq,
                    "day_count": "ACT365F" if zero else dc,
                    "bdc": "FOLLOWING",
                    "face_value": 100.0,
                    "issue_size_cr": round(size, 2),
                    "amortization": amort,
                    "step_schedule": step,
                    "seniority": str(_choice(rng, g["seniority_mix"], 1)[0]),
                    "has_call": bool(rng.random() < float(ic["callable_share"])),
                    "has_put": False,
                    "is_perpetual": False,
                    "is_floating": False,
                    "record_days": 0,
                }
            )
            b += 1
    bonds = pd.DataFrame(rows)
    alive = (bonds["maturity_date"] > start + timedelta(days=7)) & (bonds["issue_date"] < end)
    return bonds[alive].reset_index(drop=True)


def generate_market(cfg: Config, seed: int | None = None) -> GeneratedMarket:
    g = cfg.generator
    seed = cfg.seed if seed is None else seed
    assert set(g["sector_mix"]) <= set(SECTORS) and set(g["seniority_mix"]) <= set(SENIORITIES)
    cal = Calendar(date.fromisoformat(h) for h in cfg.runtime.get("holidays", []))
    start = date.fromisoformat(str(g["start_date"]))
    days = cal.business_days(start, int(g["n_days"]))
    issuers = _gen_issuers(g, child_rng(seed, "issuers"))
    path = _gen_ratings(g, issuers["rating0"].to_numpy(), len(days), child_rng(seed, "ratings"))
    issuers["rating_history"] = _rating_history(path, days, start)
    curves, betas = _gen_curves(g, days, child_rng(seed, "curves"))
    bonds = _gen_bonds(g, issuers, days, child_rng(seed, "bonds"))
    true_spreads, stress = gen_spreads(g, issuers, path, bonds, days, child_rng(seed, "spreads"))
    trades = gen_trades(g, issuers, path, bonds, days, true_spreads, betas, cal, child_rng(seed, "trades"))
    meta = {
        "seed": seed,
        "config_hash": cfg.hash,
        "start": days[0].isoformat(),
        "end": days[-1].isoformat(),
        "n_days": len(days),
        "stress_start": stress[0].isoformat(),
        "stress_end": stress[1].isoformat(),
        "rows": {
            "issuers": len(issuers),
            "bonds": len(bonds),
            "curves": len(curves),
            "true_spreads": len(true_spreads),
            "trades": len(trades),
        },
    }
    return GeneratedMarket(
        issuers[["issuer_id", "sector", "rating_history"]], bonds, curves, true_spreads, trades, meta
    )
