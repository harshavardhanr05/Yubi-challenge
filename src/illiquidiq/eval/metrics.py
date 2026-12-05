"""Point, interval and distribution metrics with statistical confidence (SRS 7.8, 10.2)."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd


def point_metrics(y: np.ndarray, yhat: np.ndarray) -> dict[str, float]:
    e = np.abs(np.asarray(yhat, dtype=float) - np.asarray(y, dtype=float))
    e = e[np.isfinite(e)]
    if e.size == 0:
        return {"n": 0, "mae": math.nan, "rmse": math.nan, "medae": math.nan, "p90_abs_err": math.nan}
    return {
        "n": int(e.size),
        "mae": float(e.mean()),
        "rmse": float(np.sqrt((e**2).mean())),
        "medae": float(np.median(e)),
        "p90_abs_err": float(np.quantile(e, 0.9)),
    }


def winkler(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float) -> np.ndarray:
    return (hi - lo) + (2 / alpha) * (lo - y) * (y < lo) + (2 / alpha) * (y - hi) * (y > hi)


def interval_metrics(y: np.ndarray, lo: np.ndarray, hi: np.ndarray, alpha: float) -> dict[str, float]:
    y, lo, hi = (np.asarray(a, dtype=float) for a in (y, lo, hi))
    m = np.isfinite(y)
    y, lo, hi = y[m], lo[m], hi[m]
    n = int(y.size)
    if n == 0:
        return {
            "n": 0,
            "coverage": math.nan,
            "mean_width": math.nan,
            "median_width": math.nan,
            "winkler": math.nan,
        }
    cov = float(((y >= lo) & (y <= hi)).mean())
    tol = 3 * math.sqrt(alpha * (1 - alpha) / n)
    return {
        "n": n,
        "coverage": cov,
        "target": 1 - alpha,
        "passes": bool(cov >= 1 - alpha - tol),
        "tolerance": tol,
        "mean_width": float((hi - lo).mean()),
        "median_width": float(np.median(hi - lo)),
        "winkler": float(winkler(y, lo, hi, alpha).mean()),
    }


def pinball(y: np.ndarray, qpred: np.ndarray, qs: tuple[float, ...]) -> float:
    return float(np.mean(pinball_per_quantile(y, qpred, qs)))


def pinball_per_quantile(y: np.ndarray, qpred: np.ndarray, qs: tuple[float, ...]) -> np.ndarray:
    y = np.asarray(y, dtype=float)[:, None]
    m = np.isfinite(y[:, 0])
    d = y[m] - qpred[m]
    q = np.asarray(qs)[None, :]
    out: np.ndarray = np.mean(np.maximum(q * d, (q - 1) * d), axis=0)
    return out


def crps_from_quantiles(y: np.ndarray, qpred: np.ndarray, qs: tuple[float, ...]) -> float:
    """CRPS approximated as twice the mean pinball loss over the quantile grid."""
    return 2.0 * pinball(y, qpred, qs)


def reliability_curve(y: np.ndarray, qpred: np.ndarray, qs: tuple[float, ...]) -> pd.DataFrame:
    y = np.asarray(y, dtype=float)
    m = np.isfinite(y)
    emp = [float((y[m] <= qpred[m, j]).mean()) for j in range(len(qs))]
    return pd.DataFrame({"nominal": list(qs), "empirical": emp})


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def coverage_by(df: pd.DataFrame, key: str, covered: str = "covered") -> pd.DataFrame:
    rows = []
    for g, grp in df.groupby(key, sort=True):
        n, k = len(grp), int(grp[covered].sum())
        lo, hi = wilson(k, n)
        rows.append({key: g, "n": n, "coverage": k / n if n else math.nan, "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


def bootstrap_ci(
    fn: Callable[..., float], *arrays: np.ndarray, blocks: np.ndarray, n: int = 1000, seed: int = 0
) -> tuple[float, float]:
    """95% CI of ``fn(*arrays)`` resampling whole issuer blocks with replacement."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(blocks, return_inverse=True)
    members = [np.nonzero(inv == i)[0] for i in range(len(uniq))]
    stats = []
    for _ in range(n):
        pick = rng.integers(0, len(uniq), len(uniq))
        idx = np.concatenate([members[i] for i in pick])
        stats.append(fn(*(a[idx] for a in arrays)))
    lo, hi = np.nanpercentile(stats, [2.5, 97.5])
    return float(lo), float(hi)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return math.nan
    ra = pd.Series(a[m]).rank().to_numpy()
    rb = pd.Series(b[m]).rank().to_numpy()
    return float(np.corrcoef(ra, rb)[0, 1])


def clean_json(obj: Any) -> Any:
    """Round floats (stable JSON bytes) and replace NaN/inf with None."""
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [clean_json(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, bool | np.bool_):
        return bool(obj)
    if isinstance(obj, float | np.floating):
        f = float(obj)
        return None if not math.isfinite(f) else round(f, 6)
    return obj
