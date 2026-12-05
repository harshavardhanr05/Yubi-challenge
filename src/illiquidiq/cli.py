"""Command-line interface (FR-22). ``run-all`` is what ``make run`` calls."""

from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

import pandas as pd
import typer

from illiquidiq.config import load_config
from illiquidiq.core import accrued_interest, clean_price_from_yield, coupon_dates, risk_measures
from illiquidiq.data.io import NoInputRows, load_market, write_parquet
from illiquidiq.engine.valuator import Valuator
from illiquidiq.models.registry import BundleMismatch, load_bundle
from illiquidiq.pipeline import holidays, run_all, stage_evaluate, stage_generate, stage_train, summary_table
from illiquidiq.utils.timing import Timings

app = typer.Typer(
    add_completion=False, no_args_is_help=True, help="IlliquidIQ: illiquid bond valuation engine."
)

CONFIG = typer.Option(Path("configs/fast.yaml"), "--config", "-c", help="YAML config file.")
DATA = typer.Option(Path("data/generated"), "--data", "-d", help="Directory with input tables.")
MODEL = typer.Option(Path("out/models"), "--model", "-m", help="Model bundle directory.")


def _writable(path: Path) -> Path:
    """Create ``path`` and prove it is writable; exit 3 naming the path otherwise (EC-61)."""
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_test"
        probe.write_text("ok")
        probe.unlink()
    except OSError as exc:
        typer.echo(f"OUTPUT_NOT_WRITABLE: cannot write to {path}: {exc.strerror or exc}", err=True)
        raise typer.Exit(code=3) from exc
    return path


def _guard(fn):  # type: ignore[no-untyped-def]
    """Map known failures to clean exit codes without stack traces (EC-01, EC-56)."""

    def run(*args, **kwargs):  # type: ignore[no-untyped-def]
        try:
            return fn(*args, **kwargs)
        except NoInputRows as exc:
            typer.echo(str(exc) if "NO_INPUT_ROWS" in str(exc) else f"NO_INPUT_ROWS: {exc}", err=True)
            raise typer.Exit(code=2) from exc
        except BundleMismatch as exc:
            typer.echo(f"BUNDLE_MISMATCH: {exc}", err=True)
            raise typer.Exit(code=4) from exc
        except FileNotFoundError as exc:
            typer.echo(f"MISSING_INPUT: {exc}", err=True)
            raise typer.Exit(code=2) from exc

    run.__name__, run.__doc__ = fn.__name__, fn.__doc__
    run.__wrapped__ = fn  # type: ignore[attr-defined]
    return run


@app.command()
def generate(config: Path = CONFIG, out: Path = typer.Option(Path("data/generated"), "--out")) -> None:
    """Generate the synthetic market (issuers, bonds, curves, true spreads, trades)."""
    cfg = load_config(config)
    meta = stage_generate(cfg, _writable(out))
    typer.echo(f"generated {meta['rows']} into {out}")


@app.command()
@_guard
def train(
    config: Path = CONFIG, data: Path = DATA, out: Path = typer.Option(Path("out/models"), "--out")
) -> None:
    """Fit baselines, quantile models and conformal calibrators; save a model bundle."""
    cfg = load_config(config)
    market = load_market(data, holidays(cfg))
    bundle, _ = stage_train(market, cfg, _writable(out))
    typer.echo(f"saved bundle {bundle.version} to {out}")


@app.command()
@_guard
def value(
    config: Path = CONFIG,
    data: Path = DATA,
    model: Path = MODEL,
    as_of: str = typer.Option(..., "--as-of", help="Valuation date, YYYY-MM-DD."),
    out: Path = typer.Option(Path("out/valuations_asof.parquet"), "--out"),
) -> None:
    """Value every bond in the data on one date."""
    cfg = load_config(config)
    market = load_market(data, holidays(cfg))
    bundle = load_bundle(model, cfg_hash=cfg.hash)
    grid = pd.DataFrame({"isin": market.bonds["isin"], "as_of": pd.Timestamp(as_of)})
    res = Valuator(bundle, cfg).value(market, grid)
    _writable(out.parent)
    write_parquet(res.valuations, out, sort_by=["isin", "as_of"])
    typer.echo(f"valued {len(res.valuations)} bonds, rejected {len(res.rejections)} -> {out}")


@app.command()
@_guard
def evaluate(
    config: Path = CONFIG,
    data: Path = DATA,
    model: Path = MODEL,
    out: Path = typer.Option(Path("out"), "--out"),
) -> None:
    """Backtest a saved bundle and write metrics, plots and the report."""
    from illiquidiq.data.splits import make_splits

    cfg = load_config(config)
    market = load_market(data, holidays(cfg))
    bundle = load_bundle(model, cfg_hash=cfg.hash)
    stage_evaluate(market, bundle, make_splits(market, cfg), cfg, _writable(out), Timings())
    typer.echo(f"report written to {out / 'report.html'}")


@app.command("run-all")
@_guard
def run_all_cmd(
    config: Path = CONFIG,
    out: Path = typer.Option(Path("out"), "--out"),
    data: Path = typer.Option(None, "--data", help="Where generated data goes (default <out>/data)."),
) -> None:
    """Generate -> validate -> features -> train -> calibrate -> value -> evaluate -> report."""
    cfg = load_config(config)
    out = _writable(out)
    result = run_all(cfg, out, _writable(data or out / "data"))
    typer.echo(summary_table(result))


@app.command()
@_guard
def serve(
    config: Path = CONFIG,
    out: Path = typer.Option(Path("out"), "--out", help="Run directory (data/, models/, report.html)."),
    host: str = typer.Option("127.0.0.1", "--host"),
    port: int = typer.Option(8000, "--port"),
) -> None:
    """Valuation Studio: browser GUI for live valuation (runs the pipeline first if --out is empty)."""
    from illiquidiq.ui.launch import build_studio
    from illiquidiq.ui.server import serve as run_server

    run_server(build_studio(load_config(config), _writable(out)), host, port)


@app.command()
@_guard
def price(
    isin: str = typer.Option(..., "--isin"),
    yield_pct: float = typer.Option(..., "--yield"),
    settle: str = typer.Option(..., "--settle"),
    data: Path = DATA,
    config: Path = CONFIG,
) -> None:
    """Pricing-core demo: price one bond from the data at a given yield (%)."""
    cfg = load_config(config)
    market = load_market(data, holidays(cfg))
    if isin not in market.specs():
        typer.echo(f"unknown ISIN {isin}", err=True)
        raise typer.Exit(code=2)
    spec, cfs = market.specs()[isin], market.cashflows()[isin]
    sd, y = date.fromisoformat(settle), yield_pct / 100
    clean = clean_price_from_yield(spec, cfs, sd, y)
    acc = accrued_interest(spec, cfs, sd)
    r = risk_measures(spec, cfs, sd, y)
    sched = ", ".join(u.isoformat() for u, _ in coupon_dates(spec, market.calendar)[:4])
    typer.echo(
        f"{isin}  {spec.day_count.value}  freq={spec.coupon_freq}  coupon={spec.coupon_rate:.4%}  "
        f"maturity={spec.maturity_date}\n  schedule head: {sched} ...\n  clean={clean:.6f}  "
        f"accrued={acc:.6f}  dirty={clean + acc:.6f}\n  macaulay={r.macaulay:.6f}  "
        f"modified={r.modified:.6f}  convexity={r.convexity:.6f}  dv01={r.dv01:.6f}"
    )


def main() -> None:  # pragma: no cover
    app()


if __name__ == "__main__":  # pragma: no cover
    sys.exit(app())
