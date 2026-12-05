"""The six report plots (SRS 10.3). Static PNGs via matplotlib's Agg backend."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Validated categorical slots, assigned in fixed order (never cycled).
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300")
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"
NEUTRAL = "#8a8984"

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "text.color": INK,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.linewidth": 2.0,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "legend.frameon": False,
        "svg.hashsalt": "illiquidiq",
    }
)


def _save(fig: Any, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=110, metadata={"Software": None})
    plt.close(fig)


def scenario_coverage(rows: pd.DataFrame, path: Path) -> None:
    """90% coverage of observed trades per out-of-distribution scenario: frozen calibration vs ACI."""
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(rows) + 1.6))
    y = np.arange(len(rows))
    ax.barh(y - 0.19, rows["frozen"], height=0.36, color=SERIES[1], label="frozen calibration")
    ax.barh(y + 0.19, rows["aci"], height=0.36, color=SERIES[0], label="online ACI")
    ax.axvline(0.9, color=INK, lw=1, ls="--")
    ax.text(0.9, -0.85, " target 0.90", fontsize=8, color=INK2, va="bottom")
    ax.set_yticks(y, rows["name"])
    ax.invert_yaxis()
    ax.set(
        xlim=(0.5, 1.0),
        xlabel="coverage of observed trades at the 90% level",
        title="Frozen model on shifted markets",
    )
    ax.legend(loc="lower left")
    _save(fig, path)


def reliability(rel: dict[str, pd.DataFrame], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4.2))
    ax.plot([0, 1], [0, 1], color=NEUTRAL, lw=1, ls="--", label="perfect calibration")
    for k, (name, df) in enumerate(rel.items()):
        ax.plot(df["nominal"], df["empirical"], marker="o", ms=5, color=SERIES[k], label=name)
    ax.set(
        xlabel="nominal quantile level",
        ylabel="empirical share below quantile",
        title="Reliability of raw model quantiles",
    )
    ax.legend(loc="upper left")
    _save(fig, path)


def coverage_by_group(tables: dict[str, pd.DataFrame], target: float, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    groups = sorted(set().union(*(t["group"] for t in tables.values())))
    x = np.arange(len(groups))
    width = 0.38
    for k, (name, t) in enumerate(tables.items()):
        t = t.set_index("group").reindex(groups)
        off = (k - 0.5) * width
        err = np.vstack([t["coverage"] - t["ci_lo"], t["ci_hi"] - t["coverage"]])
        ax.errorbar(
            x + off, t["coverage"], yerr=err, fmt="o", ms=5, color=SERIES[k], capsize=2, lw=1.2, label=name
        )
    ax.axhline(target, color=NEUTRAL, lw=1, ls="--", label=f"target {target:.0%}")
    ax.set_xticks(x, groups, rotation=60, ha="right")
    ax.set(ylabel="coverage at 90% (Wilson 95% CI)", title="Coverage by Mondrian group: pooled vs Mondrian")
    ax.legend(loc="lower left")
    _save(fig, path)


def rolling_coverage(roll: pd.DataFrame, target: float, stress: tuple[Any, Any] | None, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 3.8))
    if stress is not None:
        ax.axvspan(
            pd.Timestamp(stress[0]), pd.Timestamp(stress[1]), color="#f3e2d6", lw=0, label="stress window"
        )
    ax.plot(roll["as_of"], roll["static_cov"], color=SERIES[0], label="static CQR")
    ax.plot(roll["as_of"], roll["aci_cov"], color=SERIES[1], label="ACI")
    ax.axhline(target, color=NEUTRAL, lw=1, ls="--", label=f"target {target:.0%}")
    ax.set(ylabel="rolling 20-day coverage (90%)", title="Coverage through the stress window")
    ax.legend(loc="lower left", ncols=4)
    _save(fig, path)


def width_vs_error(df: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4.4))
    cats = (("traded recently", SERIES[0]), ("stale own trade", SERIES[1]), ("never traded", SERIES[2]))
    for name, color in cats:
        sub = df[df["evidence"] == name]
        ax.scatter(
            sub["width90"],
            sub["abs_err"],
            s=9,
            alpha=0.35,
            color=color,
            edgecolors="none",
            label=f"{name} (n={len(sub)})",
        )
    ax.set(
        xlabel="90% interval width (bps)",
        ylabel="|point - true spread| (bps)",
        title="Interval width tracks error",
    )
    ax.legend(loc="upper left", markerscale=2)
    _save(fig, path)


def mae_by_staleness(tab: pd.DataFrame, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    for k, model in enumerate(("gbm", "carry", "matrix")):
        ax.plot(
            tab["bucket"],
            tab[model],
            marker="o",
            ms=5,
            color=SERIES[k],
            label={"gbm": "GBM + conformal", "carry": "last trade", "matrix": "matrix pricing"}[model],
        )
    ax.set(xlabel="days since last own trade", ylabel="MAE vs true spread (bps)", title="Error by staleness")
    ax.legend(loc="upper left")
    _save(fig, path)


def example_bonds(rows: pd.DataFrame, isins: list[str], stress: tuple[Any, Any] | None, path: Path) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(11, 5.6), sharex=True)
    for ax, isin in zip(axes.ravel(), isins, strict=False):
        b = rows[rows["isin"] == isin].sort_values("as_of")
        if stress is not None:
            ax.axvspan(pd.Timestamp(stress[0]), pd.Timestamp(stress[1]), color="#f3e2d6", lw=0)
        ax.fill_between(
            b["as_of"],
            b["aci_lo_90"],
            b["aci_hi_90"],
            color=SERIES[0],
            alpha=0.18,
            lw=0,
            label="90% interval",
        )
        ax.plot(b["as_of"], b["spread_bps"], color=SERIES[0], lw=1.6, label="point estimate")
        ax.plot(b["as_of"], b["y_true"], color=INK2, lw=1.2, ls="--", label="true spread")
        tr = b[b["y_trade"].notna()]
        ax.scatter(tr["as_of"], tr["y_trade"], s=12, color=SERIES[1], zorder=3, label="trades")
        ax.set_title(f"{isin} ({b['rating_band'].iloc[0]})", fontsize=9)
        ax.tick_params(axis="x", labelrotation=45, labelsize=7)
    axes[0, 0].legend(loc="upper left", fontsize=7)
    fig.supylabel("spread (bps)", color=INK2, fontsize=9)
    _save(fig, path)
