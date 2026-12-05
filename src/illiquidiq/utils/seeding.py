"""All randomness flows from one seed through named child generators."""

from __future__ import annotations

import random

import numpy as np

from illiquidiq.utils.hashing import stable_int


def set_global_seed(seed: int) -> np.random.Generator:
    """Seed Python's ``random`` (defensive) and return the root numpy generator."""
    random.seed(seed)
    return np.random.default_rng(np.random.SeedSequence(seed))


def spawn(seed: int, n: int) -> list[np.random.Generator]:
    return [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(n)]


def child_rng(seed: int, name: str) -> np.random.Generator:
    """Generator for a named stage; adding a new stage never shifts existing streams."""
    return np.random.default_rng(np.random.SeedSequence([seed, stable_int(name)]))
