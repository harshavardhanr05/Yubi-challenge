"""INV-15 / EC-59: same config and seed -> byte-identical valuations.parquet and metrics.json."""

from __future__ import annotations

from pathlib import Path

import pytest

from illiquidiq.pipeline import run_all
from illiquidiq.utils.hashing import file_sha256
from tests.conftest import Pipeline


@pytest.mark.slow
def test_inv15_two_runs_identical(tmp_path: Path, tiny_pipeline: Pipeline) -> None:
    cfg = tiny_pipeline.cfg
    hashes = []
    for run in ("a", "b"):
        out = tmp_path / run
        run_all(cfg, out, out / "data")
        hashes.append(
            {
                f: file_sha256(out / f)
                for f in ("valuations.parquet", "metrics.json", "rejections.parquet", "data/trades.parquet")
            }
        )
    assert hashes[0] == hashes[1]
