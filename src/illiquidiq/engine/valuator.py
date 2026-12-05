"""Valuation engine: features -> quantiles -> conformal intervals -> prices -> flags -> grade (SRS 6.5)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from illiquidiq.config import Config
from illiquidiq.data.market import MarketData
from illiquidiq.data.schema import RejectCode
from illiquidiq.engine.flags import compute_flags
from illiquidiq.engine.grading import grade
from illiquidiq.engine.pricing_step import price_rows, settle_dates
from illiquidiq.engine.training import fill_anchor, level_columns, mondrian_groups
from illiquidiq.features.builder import FEATURES, build_features
from illiquidiq.models.aci import AdaptiveConformal
from illiquidiq.models.registry import ModelBundle

LEVELS = (("80", 0.20), ("90", 0.10), ("95", 0.05))
TruthFeed = Callable[[pd.Timestamp], pd.Series]


@dataclass
class ValuationResult:
    valuations: pd.DataFrame
    rejections: pd.DataFrame
    features: pd.DataFrame
    quantiles: np.ndarray
    static: dict[str, tuple[np.ndarray, np.ndarray]]
    aci_alpha: dict[str, list[float]] = field(default_factory=dict)


def _validate_grid(market: MarketData, grid: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    b = market.bonds.set_index("isin")
    g = grid.copy()
    g["as_of"] = pd.to_datetime(g["as_of"]).astype("datetime64[ns]")
    known = g["isin"].isin(b.index)
    mat = b["maturity_date"].reindex(g["isin"]).to_numpy()
    iss = b["issue_date"].reindex(g["isin"]).to_numpy()
    g["settle_date"] = settle_dates(market, g["as_of"], int(cfg.runtime["settle_lag_days"]))
    codes = np.where(
        ~known,
        RejectCode.ORPHAN_REFERENCE.value,
        np.where(
            g["settle_date"].to_numpy() >= mat,
            RejectCode.MATURED.value,
            np.where(iss > g["as_of"].to_numpy(), RejectCode.NOT_YET_ISSUED.value, ""),
        ),
    )
    bad = codes != ""
    rej = pd.DataFrame(
        {
            "table": "valuations",
            "row": g.index[bad],
            "key": g.loc[bad, "isin"].astype(str),
            "as_of": g.loc[bad, "as_of"],
            "code": codes[bad],
            "detail": "valuation-time check",
        }
    )
    return g[~bad], rej


def _nest(lo: dict[str, np.ndarray], hi: dict[str, np.ndarray], point: np.ndarray) -> None:
    """Enforce lo <= point <= hi and 80 within 90 within 95 (only ever widens)."""
    prev_lo, prev_hi = point, point
    for name, _ in LEVELS:
        lo[name] = np.minimum(lo[name], prev_lo)
        hi[name] = np.maximum(hi[name], prev_hi)
        prev_lo, prev_hi = lo[name], hi[name]


class Valuator:
    def __init__(self, bundle: ModelBundle, cfg: Config) -> None:
        self.bundle = bundle
        self.cfg = cfg
        self.quantiles: tuple[float, ...] = tuple(bundle.extra["quantiles"])

    def _intervals(
        self,
        q: np.ndarray,
        groups: np.ndarray,
        alphas: dict[str, float] | None,
        rows: np.ndarray | None = None,
    ) -> dict[str, Any]:
        point = q[:, self.quantiles.index(0.5)]
        lo, hi, capped, fallback = {}, {}, np.zeros(len(q), bool), np.zeros(len(q), bool)
        for name, alpha in LEVELS:
            cal = self.bundle.calibrators[f"{alpha:.2f}"]
            c_lo, c_hi = level_columns(alpha, self.quantiles)
            a = None if alphas is None else alphas[name]
            lo[name], hi[name], cap = cal.interval(q[:, c_lo], q[:, c_hi], groups, alpha=a, center=point)
            capped |= cap
            fallback |= cal.offsets(groups, a)[1]
        _nest(lo, hi, point)
        return {"point": point, "lo": lo, "hi": hi, "capped": capped, "fallback": fallback}

    def value(
        self,
        market: MarketData,
        grid: pd.DataFrame,
        *,
        online_aci: bool = False,
        truth_feed: TruthFeed | None = None,
    ) -> ValuationResult:
        cfg, ex = self.cfg, self.bundle.extra
        g, rejected = _validate_grid(market, grid, cfg)
        if g.empty:
            empty = pd.DataFrame(columns=["isin", "as_of"])
            return ValuationResult(
                empty,
                rejected.reset_index(drop=True),
                empty,
                np.empty((0, len(self.quantiles))),
                {n: (np.empty(0), np.empty(0)) for n, _ in LEVELS},
            )
        f = build_features(market, g, cfg)
        anchor = fill_anchor(f, ex["priors"], ex["global_prior"])
        q = self.bundle.models["gbm"].predict(f[list(FEATURES)], offset=anchor)
        groups = mondrian_groups(f, cfg)
        iv = self._intervals(q, groups, None)
        static = {n: (iv["lo"][n].copy(), iv["hi"][n].copy()) for n, _ in LEVELS}
        aci_path: dict[str, list[float]] = {}
        if online_aci:
            iv, aci_path = self._online(q, groups, f["as_of"], iv, truth_feed)
        spreads = np.column_stack([iv["point"]] + [iv[s][n] for n, _ in LEVELS for s in ("hi", "lo")])
        px = price_rows(market, f["isin"].to_numpy(), f["as_of"], g["settle_date"], spreads)
        flags = compute_flags(
            f,
            {
                **iv,
                "spread": iv["point"],
                "curve_stale": px["curve_stale"],
                "curve_extrapolated": px["curve_extrapolated"],
            },
            cfg,
            ex["train_ranges"],
        )
        w90 = iv["hi"]["90"] - iv["lo"]["90"]
        gr = grade(w90, f["rating_band"].to_numpy(), flags, ex["ref_widths"], **cfg.grading)
        out = self._assemble(f, g, iv, px, flags, gr)
        return ValuationResult(out, rejected.reset_index(drop=True), f, q, static, aci_path)

    def _online(
        self,
        q: np.ndarray,
        groups: np.ndarray,
        as_of: pd.Series,
        iv: dict[str, Any],
        truth_feed: TruthFeed | None,
    ) -> tuple[dict[str, Any], dict[str, list[float]]]:
        """ACI in date order: day t uses alpha_t from outcomes of days < t (SRS 7.7)."""
        ac = self.cfg.conformal["aci"]
        acis = {
            n: AdaptiveConformal(
                a, ac["gamma"], ac["alpha_min"], ac["alpha_max"], bool(ac.get("per_observation", True))
            )
            for n, a in LEVELS
        }
        out = {k: (dict(v) if isinstance(v, dict) else v.copy()) for k, v in iv.items()}
        dates = as_of.to_numpy()
        for d in np.unique(dates):
            rows = np.nonzero(dates == d)[0]
            day = self._intervals(q[rows], groups[rows], {n: a.current_alpha() for n, a in acis.items()})
            for name, _ in LEVELS:
                out["lo"][name][rows], out["hi"][name][rows] = day["lo"][name], day["hi"][name]
            out["capped"][rows] |= day["capped"]
            out["fallback"][rows] |= day["fallback"]
            if truth_feed is None:
                continue
            obs = truth_feed(pd.Timestamp(d))
            pos = {idx: k for k, idx in enumerate(as_of.index[rows])}
            sel = np.array([pos[i] for i in obs.index if i in pos], dtype=int)
            y = obs[[i for i in obs.index if i in pos]].to_numpy(dtype=float)
            for name, a in acis.items():
                lo, hi = day["lo"][name][sel], day["hi"][name][sel]
                a.update((y >= lo) & (y <= hi))
        return out, {n: a.history for n, a in acis.items()}

    def _assemble(
        self,
        f: pd.DataFrame,
        g: pd.DataFrame,
        iv: dict[str, Any],
        px: dict[str, Any],
        flags: pd.Series,
        gr: np.ndarray,
    ) -> pd.DataFrame:
        out = pd.DataFrame(
            {
                "isin": f["isin"].to_numpy(),
                "as_of": f["as_of"].to_numpy(),
                "settle_date": g["settle_date"].to_numpy(),
                "spread_bps": iv["point"],
            },
            index=f.index,
        )
        for name, _ in LEVELS:
            out[f"spread_lo_{name}"], out[f"spread_hi_{name}"] = iv["lo"][name], iv["hi"][name]
        out["curve_yield_pct"] = px["curve_yield"] * 100
        out["yield_pct"] = px["yield"][:, 0] * 100
        out["clean_price"], out["dirty_price"], out["accrued"] = px["clean"][:, 0], px["dirty"], px["accrued"]
        for k, (name, _) in enumerate(LEVELS):  # price low comes from spread high (columns hi, lo per level)
            out[f"clean_lo_{name}"] = px["clean"][:, 1 + 2 * k]
            out[f"clean_hi_{name}"] = px["clean"][:, 2 + 2 * k]
        out["mod_duration"], out["convexity"] = px["risk"]["modified"], px["risk"]["convexity"]
        out["dv01"] = px["risk"]["dv01"]
        out["n_comparables"] = f["comp_count"].to_numpy()
        out["days_since_last_trade"] = f["own_days_since"].fillna(-1.0).to_numpy()
        out["issuer_traded_recently"] = ~np.array(["NO_ISSUER_HISTORY" in x for x in flags], dtype=bool)
        out["grade"], out["flags"] = gr, flags.to_numpy()
        out["model_version"], out["config_hash"], out["seed"] = (
            self.bundle.version,
            self.cfg.hash,
            self.cfg.seed,
        )
        check_output_invariants(out)
        return out


def check_output_invariants(out: pd.DataFrame) -> None:
    """INV-10, INV-11, INV-12 (ordering), INV-17 (finite, graded) on the assembled output."""
    tol = 1e-9
    for name, _ in LEVELS:
        assert np.all(out[f"spread_lo_{name}"] <= out["spread_bps"] + tol), "INV-10 lo <= point"
        assert np.all(out["spread_bps"] <= out[f"spread_hi_{name}"] + tol), "INV-10 point <= hi"
        assert np.all(out[f"clean_lo_{name}"] <= out["clean_price"] + tol), "INV-12 clean_lo <= clean"
        assert np.all(out["clean_price"] <= out[f"clean_hi_{name}"] + tol), "INV-12 clean <= clean_hi"
    for inner, outer in (("80", "90"), ("90", "95")):
        assert np.all(out[f"spread_lo_{outer}"] <= out[f"spread_lo_{inner}"] + tol), "INV-11 nesting lo"
        assert np.all(out[f"spread_hi_{inner}"] <= out[f"spread_hi_{outer}"] + tol), "INV-11 nesting hi"
    num = out.select_dtypes(include=[np.number])
    assert np.all(np.isfinite(num.to_numpy(dtype=float))), "INV-17 non-finite output"
    assert out["grade"].isin(["A", "B", "C", "D"]).all(), "INV-17 every row graded"
