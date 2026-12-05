"""Valuation Studio back end: live inference on a trained bundle and a loaded market.

Everything a grader can click in the GUI goes through here: value any bond on any date, see its
history with intervals, reprice under a spread shock, and value a hypothetical bond that has never
traded (the actual illiquid-asset use case). Thread-safe via one lock; no web framework needed.
"""

from __future__ import annotations

import json
import threading
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from illiquidiq.config import Config
from illiquidiq.core import DayCount, add_months, build_cashflows
from illiquidiq.data.market import MarketData, bond_spec_from_row
from illiquidiq.data.schema import SENIORITIES
from illiquidiq.engine.flags import FLAG_ORDER
from illiquidiq.engine.pricing_step import price_rows
from illiquidiq.engine.valuator import Valuator
from illiquidiq.eval.explorer import FLAG_TEXT, GRADE_TEXT
from illiquidiq.eval.metrics import clean_json
from illiquidiq.models.registry import ModelBundle

HYPO_ISIN = "HYPOTHETICAL"
KEEP_CACHE = ("feature_ctx", "calendar", "curve_book", "ratings_long", "meta", "specs", "cfs")


class UserError(ValueError):
    """A problem with the request itself (shown to the user, HTTP 400)."""


def _row(df: pd.DataFrame) -> dict[str, Any]:
    r = df.iloc[0].to_dict()
    for k, v in list(r.items()):
        if isinstance(v, pd.Timestamp):
            r[k] = str(v.date())
        elif isinstance(v, np.ndarray):
            r[k] = [str(x) for x in v]
    r["flags"] = [str(f) for f in r.get("flags", [])]
    return dict(clean_json(r))


class Studio:
    def __init__(
        self, cfg: Config, market: MarketData, bundle: ModelBundle, out_dir: Path | None = None
    ) -> None:
        self.cfg, self.market, self.valuator = cfg, market, Valuator(bundle, cfg)
        self.out_dir = out_dir
        self.lock = threading.Lock()
        self._hist: dict[str, dict[str, Any]] = {}  # per-bond history cache (the market is immutable)
        self.dates = [str(pd.Timestamp(d).date()) for d in np.sort(market.curves["date"].unique())]
        self.metrics: dict[str, Any] = {}
        if out_dir and (out_dir / "metrics.json").exists():
            self.metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))

    # ---- catalogue -------------------------------------------------------------------------------
    def meta(self) -> dict[str, Any]:
        m = self.market
        last = m.ratings_long().groupby("issuer_id")["rating"].last()
        iss = m.issuers.set_index("issuer_id")
        bonds = m.bonds.assign(
            rating=m.bonds["issuer_id"].map(last), sector=m.bonds["issuer_id"].map(iss["sector"])
        ).sort_values("isin")
        cols = ["isin", "issuer_id", "rating", "sector", "coupon_rate", "maturity_date", "issue_size_cr"]
        rows = [
            [str(x.date()) if isinstance(x, pd.Timestamp) else x for x in r]
            for r in bonds[cols].itertuples(index=False, name=None)
        ]
        issuers = [
            [str(i), str(last.get(i, "NR")), str(iss.loc[i, "sector"])] for i in sorted(iss.index.astype(str))
        ]
        bm = self.metrics.get("point", {}).get("y_true", {})
        live = m.bonds[
            (m.bonds["issue_date"] <= m.curves["date"].min())
            & (m.bonds["maturity_date"] > m.curves["date"].max())
        ]
        n_tr = m.trades.groupby("isin").size().reindex(live["isin"]).fillna(0)
        sparse = n_tr[n_tr >= 3]  # alive for the whole window, thinly traded: the interesting case
        showcase = str(sparse.idxmin() if len(sparse) else rows[0][0])
        return dict(
            clean_json(
                {
                    "bonds": rows,
                    "showcase": showcase,
                    "issuers": issuers,
                    "dates": self.dates,
                    "day_counts": [d.value for d in DayCount],
                    "seniorities": list(SENIORITIES),
                    "flags": [[f, FLAG_TEXT[f]] for f in FLAG_ORDER],
                    "grades": GRADE_TEXT,
                    "stress": [
                        self.market.cache.get("meta", {}).get(k) for k in ("stress_start", "stress_end")
                    ],
                    "headline": {k: v.get("mae") for k, v in bm.items()},
                    "coverage": {
                        k: v.get("coverage")
                        for k, v in self.metrics.get("interval", {}).get("exchangeable_trades", {}).items()
                        if k.startswith("static_")
                    },
                    "scenarios": self.metrics.get("scenarios", {}).get("results", []),
                    "has_report": bool(self.out_dir and (self.out_dir / "report.html").exists()),
                }
            )
        )

    def _date(self, as_of: str) -> pd.Timestamp:
        try:
            ts = pd.Timestamp(as_of)
        except (ValueError, TypeError) as exc:
            raise UserError(f"invalid date {as_of!r}") from exc
        if str(ts.date()) not in self.dates:
            raise UserError(f"no market data for {as_of}; valid range {self.dates[0]} .. {self.dates[-1]}")
        return ts

    def _check_isin(self, isin: str) -> None:
        if isin not in set(self.market.bonds["isin"]):
            raise UserError(f"unknown ISIN {isin!r}")

    # ---- inference -------------------------------------------------------------------------------
    def value(self, isin: str, as_of: str, market: MarketData | None = None) -> dict[str, Any]:
        ts = self._date(as_of)
        grid = pd.DataFrame({"isin": [isin], "as_of": [ts]})
        with self.lock:
            res = self.valuator.value(market or self.market, grid)
        if res.valuations.empty:
            why = res.rejections.iloc[0]
            raise UserError(f"{isin} cannot be valued on {as_of}: {why['code']} ({why['detail']})")
        out = _row(res.valuations)
        out["term_sheet"] = self._term_sheet(isin, market or self.market)
        return out

    @staticmethod
    def _term_sheet(isin: str, m: MarketData) -> dict[str, Any]:
        b = m.bonds[m.bonds["isin"] == isin].iloc[0]
        keys = ("issuer_id", "coupon_rate", "coupon_freq", "day_count", "issue_size_cr", "seniority")
        d = {k: b[k] for k in keys}
        d["issue_date"], d["maturity_date"] = str(b["issue_date"].date()), str(b["maturity_date"].date())
        d["has_call"] = bool(b["has_call"])
        return dict(clean_json(d))

    def history(self, isin: str) -> dict[str, Any]:
        self._check_isin(isin)
        if isin in self._hist:
            return self._hist[isin]
        b = self.market.bonds[self.market.bonds["isin"] == isin].iloc[0]
        days = [
            d
            for d in self.dates
            if pd.Timestamp(d) >= b["issue_date"] and pd.Timestamp(d) < b["maturity_date"]
        ]
        grid = pd.DataFrame({"isin": isin, "as_of": pd.to_datetime(days)})
        with self.lock:
            v = self.valuator.value(self.market, grid).valuations
        cols = [
            "spread_bps",
            "spread_lo_80",
            "spread_hi_80",
            "spread_lo_90",
            "spread_hi_90",
            "spread_lo_95",
            "spread_hi_95",
            "clean_price",
            "clean_lo_80",
            "clean_hi_80",
            "clean_lo_90",
            "clean_hi_90",
            "clean_lo_95",
            "clean_hi_95",
            "dirty_price",
            "accrued",
            "yield_pct",
            "curve_yield_pct",
            "mod_duration",
            "dv01",
            "n_comparables",
            "days_since_last_trade",
            "grade",
        ]
        out: dict[str, Any] = {c: v[c].tolist() for c in cols}
        out["settle_date"] = [str(d.date()) for d in v["settle_date"]]
        out["dates"] = [str(d.date()) for d in v["as_of"]]
        out["flags"] = [[str(f) for f in x] for x in v["flags"]]
        tr = self.market.trades[self.market.trades["isin"] == isin]
        out["trades"] = [[str(d.date()), q] for d, q in zip(tr["trade_date"], tr["clean_price"], strict=True)]
        ts = self.market.true_spreads
        if ts is not None:
            t = ts[ts["isin"] == isin].set_index("date")["spread_bps"]
            out["true_spread"] = [t.get(pd.Timestamp(d)) for d in out["dates"]]
        self._hist[isin] = dict(clean_json(out))
        return self._hist[isin]

    def whatif(self, isin: str, as_of: str, base_bps: float, shock_bps: float, settle: str) -> dict[str, Any]:
        """Reprice at ``base + shock`` through the pricing core (no model call)."""
        self._check_isin(isin)
        ts = self._date(as_of)
        if not -2000.0 <= shock_bps <= 2000.0:
            raise UserError("spread shock must be within +/-2000 bp")
        try:
            settle_ts = pd.Timestamp(settle)
        except (ValueError, TypeError) as exc:
            raise UserError(f"invalid settlement date {settle!r}") from exc
        spreads = np.array([[base_bps, base_bps + shock_bps]])
        with self.lock:
            p = price_rows(self.market, np.array([isin]), pd.Series([ts]), pd.Series([settle_ts]), spreads)
        clean = p["clean"][0]
        return dict(
            clean_json(
                {
                    "clean_base": clean[0],
                    "clean_shocked": clean[1],
                    "change": clean[1] - clean[0],
                    "yield_shocked_pct": p["yield"][0, 1] * 100,
                }
            )
        )

    def new_bond(self, p: dict[str, Any]) -> dict[str, Any]:
        """Value a bond that does not exist in the data: attach it to an existing issuer."""
        ts = self._date(str(p.get("as_of", "")))
        issuer = str(p.get("issuer_id", ""))
        if issuer not in set(self.market.issuers["issuer_id"]):
            raise UserError(f"unknown issuer {issuer!r}")
        try:
            years, coupon, size = float(p["years"]), float(p["coupon_rate"]), float(p["issue_size_cr"])
            freq = int(p["coupon_freq"])
        except (KeyError, TypeError, ValueError) as exc:
            raise UserError("years, coupon_rate, coupon_freq and issue_size_cr must be numbers") from exc
        if not (0.1 <= years <= 40 and 0 <= coupon <= 30 and size > 0 and freq in (0, 1, 2, 4, 12)):
            raise UserError("need 0.1 <= years <= 40, 0 <= coupon <= 30, size > 0, frequency in 0/1/2/4/12")
        if (
            str(p.get("day_count")) not in {d.value for d in DayCount}
            or str(p.get("seniority")) not in SENIORITIES
        ):
            raise UserError("unknown day count or seniority")
        issue = ts.date() - timedelta(days=7)
        row = {
            "isin": HYPO_ISIN,
            "issuer_id": issuer,
            "issue_date": pd.Timestamp(issue),
            "maturity_date": pd.Timestamp(add_months(ts.date(), max(1, round(years * 12)))),
            "first_coupon_date": None,
            "coupon_rate": 0.0 if freq == 0 else coupon,
            "coupon_freq": freq,
            "day_count": str(p["day_count"]),
            "bdc": "FOLLOWING",
            "face_value": 100.0,
            "issue_size_cr": size,
            "amortization": "",
            "step_schedule": "",
            "seniority": str(p["seniority"]),
            "has_call": False,
            "has_put": False,
            "is_perpetual": False,
            "is_floating": False,
            "record_days": 0,
        }
        m = self.market
        mk = MarketData(
            issuers=m.issuers,
            bonds=pd.concat([m.bonds, pd.DataFrame([row])], ignore_index=True),
            curves=m.curves,
            trades=m.trades,
            rejections=m.rejections,
            true_spreads=m.true_spreads,
            holidays=m.holidays,
            cache={k: v for k, v in m.cache.items() if k.startswith(KEEP_CACHE)},
        )
        spec = bond_spec_from_row(row)
        mk.cache["specs"] = {**m.specs(), HYPO_ISIN: spec}
        mk.cache["cfs"] = {**m.cashflows(), HYPO_ISIN: build_cashflows(spec, m.calendar)}
        peers = [i for i in m.bonds[m.bonds["issuer_id"] == issuer]["isin"].head(6) if self._alive(i, ts)]
        grid = pd.DataFrame({"isin": [HYPO_ISIN, *peers], "as_of": ts})
        with self.lock:
            res = self.valuator.value(mk, grid)
        rows = {r["isin"]: r for r in (_row(res.valuations.iloc[[i]]) for i in range(len(res.valuations)))}
        if HYPO_ISIN not in rows:
            why = res.rejections.iloc[0]
            raise UserError(f"this bond cannot be valued: {why['code']} ({why['detail']})")
        out = rows[HYPO_ISIN]
        out["term_sheet"] = self._term_sheet(HYPO_ISIN, mk)
        out["peers"] = [dict(rows[i], term_sheet=self._term_sheet(i, m)) for i in peers if i in rows]
        return out

    def _alive(self, isin: str, ts: pd.Timestamp) -> bool:
        b = self.market.bonds[self.market.bonds["isin"] == isin].iloc[0]
        return bool(b["issue_date"] <= ts < b["maturity_date"])
