"""INV-17 / EC-36: every output value finite; every row graded."""

from __future__ import annotations

import numpy as np

from tests.conftest import Pipeline


def test_inv17_finite_and_graded(tiny_pipeline: Pipeline) -> None:
    v = tiny_pipeline.result.valuations
    num = v.select_dtypes(include=[np.number])
    assert np.isfinite(num.to_numpy(dtype=float)).all()
    assert v["grade"].isin(["A", "B", "C", "D"]).all() and len(v) > 0
    assert v["flags"].map(lambda x: isinstance(x, list)).all()
