"""CLI (FR-22): help on every command, full run, train/value/evaluate/price, exit codes (EC-61)."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import pandas as pd
import pytest
from typer.testing import CliRunner

from illiquidiq.cli import app
from tests.conftest import TEST_CONFIG

runner = CliRunner()
COMMANDS = ["generate", "train", "value", "evaluate", "run-all", "price"]


@pytest.mark.parametrize("cmd", COMMANDS)
def test_help(cmd: str) -> None:
    res = runner.invoke(app, [cmd, "--help"])
    assert res.exit_code == 0 and "Usage" in res.output


def test_unwritable_output_exits_3(tmp_path: Path) -> None:
    """EC-61: a path that cannot be created -> clear message naming it, exit code 3."""
    blocker = tmp_path / "a_file"
    blocker.write_text("x")
    target = blocker / "sub"
    res = runner.invoke(app, ["run-all", "--config", str(TEST_CONFIG), "--out", str(target)])
    assert res.exit_code == 3
    assert "OUTPUT_NOT_WRITABLE" in res.output and str(target) in res.output


@pytest.mark.slow
def test_run_all_and_individual_commands(tmp_path: Path, market_dir: Path) -> None:
    out = tmp_path / "out"
    res = runner.invoke(app, ["run-all", "--config", str(TEST_CONFIG), "--out", str(out)])
    assert res.exit_code == 0, res.output
    assert "run summary" in res.output
    for f in (
        "valuations.parquet",
        "rejections.parquet",
        "metrics.json",
        "report.md",
        "report.html",
        "timings.json",
    ):
        assert (out / f).exists(), f
    for p in (
        "reliability",
        "coverage_by_group",
        "rolling_coverage",
        "width_vs_error",
        "mae_by_staleness",
        "example_bonds",
        "scenario_coverage",
    ):
        assert (out / "plots" / f"{p}.png").exists(), p
    html = (out / "report.html").read_text(encoding="utf-8")
    assert html.count("data:image/png;base64,") == 7
    xp = re.search(r'id="xp-data">(.*?)</script>', html, re.S)
    assert xp is not None  # offline bond explorer is embedded
    payload = json.loads(xp.group(1))
    vals = pd.read_parquet(out / "valuations.parquet")
    assert set(payload["bonds"]) == set(vals["isin"])
    assert sum(len(b["d"]) for b in payload["bonds"].values()) == len(vals)
    timings = json.loads((out / "timings.json").read_text())
    assert {"stages_s", "performance", "environment"} <= set(timings)
    data = shutil.copytree(market_dir, tmp_path / "data")
    models = tmp_path / "models"
    assert (
        runner.invoke(app, ["train", "-c", str(TEST_CONFIG), "-d", str(data), "--out", str(models)]).exit_code
        == 0
    )
    as_of = pd.read_parquet(data / "curves.parquet")["date"].max()
    vout = tmp_path / "v.parquet"
    res = runner.invoke(
        app,
        [
            "value",
            "-c",
            str(TEST_CONFIG),
            "-d",
            str(data),
            "-m",
            str(models),
            "--as-of",
            str(pd.Timestamp(as_of).date()),
            "--out",
            str(vout),
        ],
    )
    assert res.exit_code == 0, res.output
    assert len(pd.read_parquet(vout)) > 0
    res = runner.invoke(
        app,
        [
            "evaluate",
            "-c",
            str(TEST_CONFIG),
            "-d",
            str(data),
            "-m",
            str(models),
            "--out",
            str(tmp_path / "eval"),
        ],
    )
    assert res.exit_code == 0, res.output
    bonds = pd.read_parquet(data / "bonds.parquet")
    res = runner.invoke(
        app,
        [
            "price",
            "--isin",
            bonds["isin"].iloc[0],
            "--yield",
            "8.1",
            "--settle",
            str(pd.Timestamp(as_of).date()),
            "-d",
            str(data),
            "-c",
            str(TEST_CONFIG),
        ],
    )
    assert res.exit_code == 0 and "clean=" in res.output and "modified=" in res.output
    other = TEST_CONFIG.parent / "stress.yaml"
    res = runner.invoke(
        app, ["value", "-c", str(other), "-d", str(data), "-m", str(models), "--as-of", "2025-03-03"]
    )
    assert res.exit_code == 4 and "BUNDLE_MISMATCH" in res.output  # EC-56 via the CLI


def test_generate_command(tmp_path: Path) -> None:
    res = runner.invoke(app, ["generate", "--config", str(TEST_CONFIG), "--out", str(tmp_path / "g")])
    assert res.exit_code == 0 and (tmp_path / "g" / "trades.parquet").exists()
