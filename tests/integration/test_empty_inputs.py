"""EC-01: empty input -> NO_INPUT_ROWS, exit code 2, no stack trace."""

from __future__ import annotations

import shutil
from pathlib import Path

import pandas as pd
from typer.testing import CliRunner

from illiquidiq.cli import app
from tests.conftest import TEST_CONFIG


def test_empty_trades_file(tmp_path: Path, market_dir: Path) -> None:
    data = shutil.copytree(market_dir, tmp_path / "data")
    pd.read_parquet(data / "trades.parquet").head(0).to_parquet(data / "trades.parquet")
    res = CliRunner().invoke(
        app, ["train", "-c", str(TEST_CONFIG), "-d", str(data), "--out", str(tmp_path / "m")]
    )
    assert res.exit_code == 2
    assert "NO_INPUT_ROWS" in res.output and "Traceback" not in res.output


def test_missing_table(tmp_path: Path) -> None:
    res = CliRunner().invoke(
        app, ["train", "-c", str(TEST_CONFIG), "-d", str(tmp_path), "--out", str(tmp_path / "m")]
    )
    assert res.exit_code == 2 and "MISSING_INPUT" in res.output
