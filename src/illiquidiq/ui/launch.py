"""Start-up for ``illiquidiq serve``: reuse a trained run in ``out/`` or run the pipeline first."""

from __future__ import annotations

from pathlib import Path

import typer

from illiquidiq.config import Config
from illiquidiq.data.io import load_market
from illiquidiq.features.builder import prepare_context
from illiquidiq.models.registry import BundleMismatch, load_bundle
from illiquidiq.pipeline import holidays, run_all, summary_table
from illiquidiq.ui.service import Studio


def build_studio(cfg: Config, out: Path) -> Studio:
    data, models = out / "data", out / "models"
    have_run = (data / "bonds.parquet").exists() and (models / "manifest.json").exists()
    if have_run:
        try:
            load_bundle(models, cfg_hash=cfg.hash)
        except BundleMismatch:
            typer.echo(f"The run in {out} was made with a different config or version; re-running it.")
            have_run = False
    if not have_run:
        typer.echo(f"No usable trained run in {out}: running the full pipeline first (about a minute) ...")
        typer.echo(summary_table(run_all(cfg, out, data)))
    market = load_market(data, holidays(cfg))
    bundle = load_bundle(models, cfg_hash=cfg.hash)
    prepare_context(market, cfg)  # warm the feature context so the first click is fast
    studio = Studio(cfg, market, bundle, out)
    studio.history(str(market.bonds["isin"].iloc[0]))  # fills the lazy caches (specs, cash flows, model)
    return studio
