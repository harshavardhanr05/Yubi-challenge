"""Utilities: budget guard (EC-60), config loading, hashing, seeding."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pytest

from illiquidiq.config import Config, deep_merge, load_config
from illiquidiq.utils.hashing import config_hash, stable_int
from illiquidiq.utils.seeding import child_rng, set_global_seed, spawn
from illiquidiq.utils.timing import Timings

ROOT = Path(__file__).resolve().parents[3]


def test_budget_warning_at_80_percent() -> None:
    """EC-60: at 80% of the budget a warning is recorded; the run is not stopped."""
    t = Timings(budget_s=0.05)
    with t.timed("stage_a"):
        time.sleep(0.06)
    assert t.warned and t.check_budget()
    d = t.as_dict()
    assert d["budget_warning"] and "stage_a" in d["stages_s"]


def test_no_warning_under_budget() -> None:
    t = Timings(budget_s=100)
    with t.timed("x"):
        pass
    assert not t.warned


def test_config_extends_and_hash() -> None:
    fast = load_config(ROOT / "configs" / "fast.yaml")
    assert fast.generator["n_issuers"] == 800 and fast.model["quantiles"][3] == 0.5
    stress = load_config(ROOT / "configs" / "stress.yaml")
    assert stress.generator["stress"]["jump_bps"] == 2 * fast.generator["stress"]["jump_bps"]
    assert fast.hash != stress.hash and len(fast.hash) == 16
    assert fast.with_overrides({"seed": 1}).seed == 1
    with pytest.raises(AttributeError):
        _ = fast.nonexistent
    with pytest.raises(ValueError, match="missing"):
        Config({"seed": 1})
    assert deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"b": 3}}) == {"a": {"b": 3, "c": 2}}
    assert config_hash({"b": 1, "a": 2}) == config_hash({"a": 2, "b": 1})


def test_seeding_is_stable() -> None:
    assert stable_int("trades") == stable_int("trades")
    assert child_rng(1, "a").random() == child_rng(1, "a").random()
    assert child_rng(1, "a").random() != child_rng(1, "b").random()
    assert set_global_seed(5).random() == set_global_seed(5).random()
    assert len(spawn(3, 4)) == 4 and isinstance(spawn(3, 1)[0], np.random.Generator)
