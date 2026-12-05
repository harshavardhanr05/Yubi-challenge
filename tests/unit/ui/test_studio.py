"""Valuation Studio (GUI back end and HTTP server): live inference, what-if, hypothetical bonds, errors."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from http.server import ThreadingHTTPServer
from typing import Any

import numpy as np
import pytest

from illiquidiq.engine.flags import FLAG_ORDER
from illiquidiq.features.common import RATING_NUM
from illiquidiq.ui.server import make_handler
from illiquidiq.ui.service import HYPO_ISIN, Studio, UserError
from tests.conftest import Pipeline


@pytest.fixture(scope="module")
def studio(tiny_pipeline: Pipeline) -> Studio:
    return Studio(tiny_pipeline.cfg, tiny_pipeline.market, tiny_pipeline.bundle)


def _bond_alive_at_end(s: Studio) -> str:
    b, last = s.market.bonds, s.market.curves["date"].max()
    return str(
        b[(b["issue_date"] < s.market.curves["date"].min()) & (b["maturity_date"] > last)]["isin"].iloc[0]
    )


def test_meta_catalogue(studio: Studio) -> None:
    m = studio.meta()
    assert len(m["bonds"]) == len(studio.market.bonds) and m["dates"] == studio.dates
    assert m["showcase"] in {b[0] for b in m["bonds"]}
    assert [f for f, _ in m["flags"]] == list(FLAG_ORDER) and set(m["grades"]) == set("ABCD")


def test_value_row_is_consistent(studio: Studio) -> None:
    r = studio.value(_bond_alive_at_end(studio), studio.dates[-1])
    assert r["grade"] in "ABCD" and r["term_sheet"]["coupon_rate"] >= 0
    for lvl in ("80", "90", "95"):  # INV-10 / INV-12 on the GUI output
        assert r[f"spread_lo_{lvl}"] <= r["spread_bps"] <= r[f"spread_hi_{lvl}"]
        assert r[f"clean_lo_{lvl}"] <= r["clean_price"] <= r[f"clean_hi_{lvl}"]
    assert r["spread_lo_95"] <= r["spread_lo_90"] <= r["spread_lo_80"]  # INV-11 nesting


def test_value_rejects_bad_requests(studio: Studio) -> None:
    isin = _bond_alive_at_end(studio)
    with pytest.raises(UserError, match="unknown|cannot be valued"):
        studio.value("INE_NOT_A_BOND", studio.dates[-1])
    with pytest.raises(UserError, match="no market data"):
        studio.value(isin, "2099-01-01")
    with pytest.raises(UserError, match="invalid date"):
        studio.value(isin, "not-a-date")


def test_history_aligned_cached_and_has_truth(studio: Studio) -> None:
    isin = _bond_alive_at_end(studio)
    h = studio.history(isin)
    n = len(h["dates"])
    assert n > 10 and studio.history(isin) is h  # cached
    for k in ("spread_bps", "clean_price", "settle_date", "grade", "flags", "mod_duration", "true_spread"):
        assert len(h[k]) == n, k
    assert any(t is not None for t in h["true_spread"])


def test_whatif_matches_valuation_and_is_monotone(studio: Studio) -> None:
    isin = _bond_alive_at_end(studio)
    h = studio.history(isin)
    i = len(h["dates"]) // 2
    args = (isin, h["dates"][i], h["spread_bps"][i])
    zero = studio.whatif(*args, 0.0, h["settle_date"][i])
    assert zero["clean_base"] == pytest.approx(h["clean_price"][i], abs=1e-4)  # pricing core == valuation
    up = studio.whatif(*args, 100.0, h["settle_date"][i])
    down = studio.whatif(*args, -100.0, h["settle_date"][i])
    assert down["clean_shocked"] > zero["clean_base"] > up["clean_shocked"]  # INV-01 through the GUI
    with pytest.raises(UserError, match="within"):
        studio.whatif(*args, 5000.0, h["settle_date"][i])


def _new(studio: Studio, issuer: str, **kw: Any) -> dict[str, Any]:
    body = dict(
        issuer_id=issuer, years=5, coupon_rate=9, coupon_freq=2, day_count="ACT365F",
        issue_size_cr=150, seniority="SENIOR_UNSECURED", as_of=studio.dates[-1],
    )  # fmt: skip
    return studio.new_bond({**body, **kw})


def test_new_bond_never_traded_and_credit_ordering(studio: Studio) -> None:
    ranked = sorted(studio.meta()["issuers"], key=lambda r: RATING_NUM[r[1]])
    best, worst = ranked[0][0], ranked[-1][0]
    before = len(studio.market.bonds)
    hi, lo = _new(studio, best), _new(studio, worst)
    assert "NO_OWN_HISTORY" in hi["flags"] and hi["isin"] == HYPO_ISIN
    assert lo["spread_bps"] > hi["spread_bps"]  # weaker credit, wider spread
    assert len(studio.market.bonds) == before and HYPO_ISIN not in set(
        studio.market.bonds["isin"]
    )  # no mutation
    assert all(p["isin"] != HYPO_ISIN for p in hi["peers"])
    longer, shorter = _new(studio, best, years=15), _new(studio, best, years=2)
    assert longer["mod_duration"] > shorter["mod_duration"]
    zero = _new(studio, best, coupon_freq=0)
    assert zero["term_sheet"]["coupon_rate"] == 0.0


@pytest.mark.parametrize(
    "bad",
    [
        {"years": 99},
        {"coupon_rate": -1},
        {"coupon_freq": 3},
        {"issuer_id": "NOPE"},
        {"day_count": "X"},
        {"years": "abc"},
    ],
)
def test_new_bond_validates_inputs(studio: Studio, bad: dict[str, Any]) -> None:
    with pytest.raises(UserError):
        _new(studio, studio.meta()["issuers"][0][0], **bad)


@pytest.fixture(scope="module")
def base_url(studio: Studio) -> Iterator[str]:
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(studio))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def _call(url: str, data: bytes | None = None) -> tuple[int, Any, str]:
    req = urllib.request.Request(url, data, {"Content-Type": "application/json"} if data is not None else {})
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, r.read(), r.headers["Content-Type"]
    except urllib.error.HTTPError as e:
        return e.code, e.read(), e.headers["Content-Type"]


def test_server_routes_and_errors(base_url: str, studio: Studio) -> None:
    code, body, ctype = _call(base_url + "/")
    assert code == 200 and "text/html" in ctype and b"Valuation Studio" in body
    for ext in (
        b"https://",
        b'src="http',
        b'href="http',
        b"@import",
        b"fetch('http",
    ):  # nothing is fetched from the internet
        assert ext not in body, ext
    isin = _bond_alive_at_end(studio)
    code, body, _ = _call(f"{base_url}/api/value?isin={isin}&as_of={studio.dates[-1]}")
    assert code == 200 and json.loads(body)["isin"] == isin
    code, body, _ = _call(f"{base_url}/api/value?isin=NOPE&as_of={studio.dates[-1]}")
    assert code == 400 and "error" in json.loads(body)
    assert _call(base_url + "/api/whatif?isin=x&as_of=2025-01-02&base=a&shock=1&settle=2025-01-03")[0] == 400
    assert _call(base_url + "/nope")[0] == 404
    assert _call(base_url + "/api/new_bond", b"{not json")[0] == 400
    assert _call(base_url + "/api/new_bond", b"x" * 70_000)[0] == 413
    issuer = studio.meta()["issuers"][0][0]
    payload = json.dumps(dict(issuer_id=issuer, years=4, coupon_rate=8, coupon_freq=1, day_count="ACT365F",
                              issue_size_cr=100, seniority="SENIOR_SECURED", as_of=studio.dates[-1])).encode()  # fmt: skip
    code, body, _ = _call(base_url + "/api/new_bond", payload)
    assert code == 200 and np.isfinite(json.loads(body)["spread_bps"])
