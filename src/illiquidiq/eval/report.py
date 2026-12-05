"""Write metrics.json, plots, report.md and a self-contained report.html (FR-21)."""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from illiquidiq.eval import plots
from illiquidiq.eval.backtest import BacktestResult
from illiquidiq.eval.explorer import build_payload, explorer_html
from illiquidiq.eval.metrics import clean_json
from illiquidiq.eval.scenarios import plot_scenarios, report_blocks

Block = tuple[str, Any]


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool | np.bool_):
        return "yes" if v else "no"
    if isinstance(v, float | np.floating):
        return f"{v:,.3f}" if abs(v) < 10 else f"{v:,.1f}"
    return str(v)


def make_plots(res: BacktestResult, metrics: dict[str, Any], aux: dict[str, Any], out: Path) -> list[str]:
    pdir = out / "plots"
    pdir.mkdir(parents=True, exist_ok=True)
    d = metrics["distribution"]
    plots.reliability(
        {
            "held-out trades, calm (exchangeable)": pd.DataFrame(d["reliability_exchangeable"]),
            "test period incl. stress": pd.DataFrame(d["reliability_post_cut"]),
        },
        pdir / "reliability.png",
    )
    plots.coverage_by_group(
        {"pooled CQR": aux["group_tables"]["pooled"], "Mondrian CQR": aux["group_tables"]["static"]},
        0.9,
        pdir / "coverage_by_group.png",
    )
    meta = res.meta
    stress = (meta["stress_start"], meta["stress_end"]) if "stress_start" in meta else None
    plots.rolling_coverage(res.rolling, 0.9, stress, pdir / "rolling_coverage.png")
    plots.width_vs_error(aux["fair_value"], pdir / "width_vs_error.png")
    fv = aux["fair_value"]
    bins = [-1, 5, 15, 30, 60, 120, 10_000]
    labels = ["<=5", "6-15", "16-30", "31-60", "61-120", ">120"]
    days = fv["own_days_since"].fillna(10_000 - 1)
    fv = fv.assign(bucket=pd.cut(days, bins=bins, labels=labels))
    tab = (
        fv.groupby("bucket", observed=True)
        .apply(
            lambda g: pd.Series(
                {
                    m: float(np.mean(np.abs(g[c] - g["y_true"])))
                    for m, c in (("gbm", "spread_bps"), ("carry", "carry"), ("matrix", "matrix"))
                }
            )
        )
        .reset_index()
    )
    tab["bucket"] = tab["bucket"].astype(str)
    plots.mae_by_staleness(tab, pdir / "mae_by_staleness.png")
    post = res.rows[(res.rows["period"] != "pre_cut") & res.rows["on_stride"].astype(bool)]
    counts = post.groupby("isin")["y_trade"].count()
    rated = post.drop_duplicates("isin").set_index("isin")["rating_band"]
    picks = [
        str(i)
        for band in ("AAA", "AA", "A", "BBB", "HY_NR")
        for i in counts[rated.reindex(counts.index) == band].sort_values(ascending=False).index[:1]
    ]
    picks += [str(i) for i in counts.sort_values().index if str(i) not in picks][: 6 - len(picks)]
    plots.example_bonds(
        res.rows[res.rows["period"] != "pre_cut"], picks[:6], stress, pdir / "example_bonds.png"
    )
    plot_scenarios(metrics.get("scenarios"), pdir)
    return [
        "reliability",
        "coverage_by_group",
        "rolling_coverage",
        "width_vs_error",
        "mae_by_staleness",
        "example_bonds",
    ]


def _sections(m: dict[str, Any], timings: dict[str, Any], env: dict[str, Any]) -> list[Block]:
    p, iv, cs = m["point"], m["interval"], m["calibration_under_shift"]
    names = {"gbm": "GBM + conformal", "carry": "Last trade carried", "matrix": "Matrix pricing"}
    out: list[Block] = [
        ("h1", "IlliquidIQ backtest report"),
        (
            "p",
            "Valuation of held-out issuers' bonds: point spreads, conformal intervals and prices. Fair value is "
            "scored against the synthetic true spread; intervals are calibrated to observed trades.",
        ),
        ("table", (["environment", "value"], [[k, v] for k, v in env.items()])),
        ("h2", "1. Headline: three-way comparison (held-out issuers)"),
        (
            "table",
            (
                ["model", "MAE vs true (bps)", "RMSE vs true", "p90 abs err", "MAE vs trades"],
                [
                    [
                        names[k],
                        p["y_true"][k]["mae"],
                        p["y_true"][k]["rmse"],
                        p["y_true"][k]["p90_abs_err"],
                        p["y_trade"][k]["mae"],
                    ]
                    for k in names
                ],
            ),
        ),
        ("p", f"Clean price MAE vs true price: {_fmt(p['price_mae_per_100'])} per 100 face."),
        ("h2", "2. Interval coverage"),
    ]
    for sname, title in (
        ("exchangeable_trades", "Held-out trades before the time cut (exchangeable)"),
        ("post_cut_trades", "Test period trades (time-ordered, includes stress)"),
        ("post_cut_true", "Test period true spreads (conservative: trade noise in intervals)"),
    ):
        rows = [
            [
                k.replace("_", " "),
                v["n"],
                v["coverage"],
                v.get("target"),
                v.get("passes"),
                v["median_width"],
                v["winkler"],
            ]
            for k, v in iv[sname].items()
        ]
        out += [
            ("h3", title),
            (
                "table",
                (["interval", "n", "coverage", "target", "within 3 sigma", "median width", "Winkler"], rows),
            ),
        ]
    gap = iv["worst_group_gap_90"]
    out += [
        (
            "p",
            f"Worst-group 90% coverage shortfall (groups with n >= 30): pooled {_fmt(gap['pooled'])}, "
            f"Mondrian {_fmt(gap['mondrian'])}.",
        ),
        ("img", "coverage_by_group"),
        ("img", "reliability"),
        ("h2", "3. Calibration under the stress shock"),
        (
            "table",
            (
                ["method", "min rolling coverage", "trading days to recover"],
                [[k, v["min_rolling_coverage"], v["days_to_recover"]] for k, v in cs["recovery"].items()],
            ),
        ),
        (
            "table",
            (
                ["ACI gamma", "coverage (90%)", "shock-week coverage", "mean width"],
                [
                    [g["gamma"], g["coverage"], g["shock_week_coverage"], g["mean_width"]]
                    for g in cs["gamma_sensitivity"]
                ],
            ),
        ),
        ("img", "rolling_coverage"),
        ("h2", "4. Uncertainty quality"),
        (
            "p",
            f"Spearman correlation of 90% width with absolute error: "
            f"{_fmt(m['uncertainty_quality']['spearman_width_vs_abs_error'])}.",
        ),
        (
            "table",
            (
                ["evidence", "mean 90% width (bps)"],
                [[k, v] for k, v in m["uncertainty_quality"]["mean_width90_by_evidence"].items()],
            ),
        ),
        ("img", "width_vs_error"),
        ("img", "mae_by_staleness"),
        ("img", "example_bonds"),
        ("h2", "5. Statistical confidence"),
        (
            "table",
            (
                ["statistic", "95% issuer-block bootstrap CI"],
                [[k, f"[{_fmt(v[0])}, {_fmt(v[1])}]"] for k, v in m["statistical_confidence"].items()],
            ),
        ),
        ("h2", "6. Grades, acceptance checks and data accounting"),
        ("table", (["grade", "stride rows"], [[k, v] for k, v in m["grades_on_stride_rows"].items()])),
        ("table", (["check", "result"], [[k, json.dumps(v)] for k, v in m["acceptance"].items()])),
        ("pre", json.dumps(m["data"], indent=2)),
        *report_blocks(m.get("scenarios")),
        ("h2", "8. Stage timings"),
        ("table", (["stage", "seconds"], [[k, v] for k, v in timings.get("stages_s", {}).items()])),
    ]
    return out


def _md(blocks: list[Block]) -> str:
    lines: list[str] = []
    for kind, val in blocks:
        if kind in ("h1", "h2", "h3"):
            lines += ["#" * int(kind[1]) + " " + val, ""]
        elif kind == "p":
            lines += [val, ""]
        elif kind == "pre":
            lines += ["```json", val, "```", ""]
        elif kind == "img":
            lines += [f"![{val}](plots/{val}.png)", ""]
        elif kind == "table":
            head, rows = val
            lines += ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
            lines += ["| " + " | ".join(_fmt(c) for c in r) + " |" for r in rows] + [""]
    return "\n".join(lines)


def _html(blocks: list[Block], out: Path, explorer: tuple[str, str] = ("", "")) -> str:
    body: list[str] = []
    for n, (kind, val) in enumerate(blocks):
        if n == 2:  # after the title and intro paragraph
            body.append(explorer[1])
        if kind in ("h1", "h2", "h3"):
            body.append(f"<{kind}>{html.escape(val)}</{kind}>")
        elif kind == "p":
            body.append(f"<p>{html.escape(val)}</p>")
        elif kind == "pre":
            body.append(f"<pre>{html.escape(val)}</pre>")
        elif kind == "img":
            data = base64.b64encode((out / "plots" / f"{val}.png").read_bytes()).decode()
            body.append(f'<figure><img alt="{val}" src="data:image/png;base64,{data}"></figure>')
        elif kind == "table":
            head, rows = val
            th = "".join(f"<th>{html.escape(h)}</th>" for h in head)
            trs = "".join(
                "<tr>" + "".join(f"<td>{html.escape(_fmt(c))}</td>" for c in r) + "</tr>" for r in rows
            )
            body.append(f"<table><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>")
    css = (
        "body{font:14px/1.5 system-ui,sans-serif;max-width:1000px;margin:2rem auto;padding:0 16px;"
        "color:#0b0b0b;background:#fcfcfb}table{border-collapse:collapse;margin:.5rem 0 1rem;font-size:13px}"
        "th,td{border-bottom:1px solid #e4e3df;padding:4px 10px;text-align:right}th:first-child,td:first-child"
        "{text-align:left}th{color:#52514e}img{max-width:100%}pre{background:#f0efec;padding:8px;"
        "overflow:auto;font-size:12px}" + explorer[0]
    )
    return (
        f"<!doctype html><html lang=en><head><meta charset=utf-8><meta name=viewport "
        f"content='width=device-width,initial-scale=1'><title>IlliquidIQ report</title><style>{css}</style>"
        f"</head><body>{''.join(body)}</body></html>"
    )


def write_report(
    res: BacktestResult,
    metrics: dict[str, Any],
    aux: dict[str, Any],
    timings: dict[str, Any],
    env: dict[str, Any],
    out: Path,
) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(clean_json(metrics), indent=2, sort_keys=True) + "\n")
    make_plots(res, metrics, aux, out)
    blocks = _sections(clean_json(metrics), timings, env)
    (out / "report.md").write_text(_md(blocks), encoding="utf-8")
    (out / "report.html").write_text(_html(blocks, out, explorer_html(build_payload(res))), encoding="utf-8")
