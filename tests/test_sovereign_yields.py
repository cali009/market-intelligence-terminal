"""
Tests: observed sovereign yields (src/data/sovereign_yields.py)

WHAT THESE GUARD
----------------
This module replaced two typed-in constants in the regime layer
(`yield_spread_10y_2y = 0.45 if country == "US" else 0.55`), so the two
properties that matter are:

  1. It never invents a rate. `latest_spread` returns None when no complete
     pair is stored, and the caller fails loudly rather than defaulting.

  2. It does not take the pipeline down with it. The first version called
     `raise_for_status()` on every year it requested, and on 2026-12-03
     Treasury.gov returned 404 for one file. The pipeline died before the
     forward-paper log was committed, so a transient vendor error cost a day
     of the only validation gate that time can fix. A failed year is now
     skipped, a failed jurisdiction falls back to what is already stored, and
     the degradation is reported instead of hidden.

No test here touches the network.
"""

import pytest

from src.data.sovereign_yields import (
    SovereignYieldEngine,
    sovereign_yield_engine,
)


def test_latest_spread_returns_none_rather_than_a_constant():
    """An unknown jurisdiction has no rate, and must not be given one."""
    assert sovereign_yield_engine.latest_spread("ZZ") is None


def test_stored_pair_uses_one_date_for_both_tenors():
    """A spread built from two tenors quoted on different days is not a spread."""
    rec = sovereign_yield_engine.latest_spread("US")
    assert rec is not None, "US 2Y/10Y pair should be stored"
    assert rec["yield_2y_pct"] is not None
    assert rec["yield_10y_pct"] is not None
    assert rec["spread_2y10y_pct"] == pytest.approx(
        rec["yield_10y_pct"] - rec["yield_2y_pct"], abs=1e-6
    )
    assert rec["source"]
    assert rec["as_of"]


def test_a_failed_year_does_not_abort_the_fetch(monkeypatch):
    """One Treasury year failing must not discard the other year's data."""
    engine = SovereignYieldEngine()
    seen = []

    feed = (
        b'<?xml version="1.0" encoding="utf-8"?>'
        b'<feed xmlns="http://www.w3.org/2005/Atom">'
        b"<entry><content><m:properties "
        b'xmlns:m="http://schemas.microsoft.com/ado/2007/08/dataservices/metadata">'
        b"<d:NEW_DATE xmlns:d=\"http://schemas.microsoft.com/ado/2007/08/dataservices\">"
        b"2026-05-04T00:00:00</d:NEW_DATE>"
        b"<d:BC_2YEAR xmlns:d=\"http://schemas.microsoft.com/ado/2007/08/dataservices\">"
        b"4.10</d:BC_2YEAR>"
        b"<d:BC_10YEAR xmlns:d=\"http://schemas.microsoft.com/ado/2007/08/dataservices\">"
        b"4.35</d:BC_10YEAR>"
        b"</m:properties></content></entry></feed>"
    )

    class FakeResponse:
        def __init__(self, ok):
            self.ok = ok
            self.content = feed

        def raise_for_status(self):
            if not self.ok:
                raise RuntimeError("404 Client Error: Not Found")

    def make_get(ok_years):
        def fake_get(url, **kwargs):
            year = kwargs.get("params", {}).get("field_tdr_date_value")
            seen.append(year)
            return FakeResponse(ok=(year in ok_years))
        return fake_get

    # The good year fails, the other succeeds: the fetch must still return rows.
    monkeypatch.setattr(
        "src.data.sovereign_yields.requests.get", make_get(ok_years={2025})
    )
    rows = engine.fetch_us(years=[2026, 2025])
    assert len(rows) == 2, "the surviving year must still be parsed"
    assert {r["tenor"] for r in rows} == {"2Y", "10Y"}
    assert seen == [2026, 2025]

    # Both years fail: the fetch must raise rather than return nothing.
    monkeypatch.setattr(
        "src.data.sovereign_yields.requests.get", make_get(ok_years=set())
    )
    with pytest.raises(RuntimeError):
        engine.fetch_us(years=[2026, 2025])


def test_a_failed_jurisdiction_falls_back_to_stored_data(monkeypatch):
    """A source that is down leaves the stored pair readable, and says so."""
    engine = SovereignYieldEngine()

    def boom():
        raise RuntimeError("network unreachable")

    monkeypatch.setattr(engine, "fetch_us", boom)

    counts = engine.sync()

    assert counts["US"] == 0, "no rows should be written for a failed source"
    assert "US" in engine.last_failures
    assert "network unreachable" in engine.last_failures["US"]

    # The previously stored pair must still be readable, with its real date.
    rec = engine.latest_spread("US")
    assert rec is not None
    assert rec["as_of"]
    assert rec["spread_2y10y_pct"] is not None


def test_sync_raises_only_when_nothing_is_stored_anywhere(monkeypatch):
    """Total failure with no stored data is fatal; partial failure is not."""
    engine = SovereignYieldEngine()

    def boom():
        raise RuntimeError("source down")

    monkeypatch.setattr(engine, "fetch_us", boom)
    monkeypatch.setattr(engine, "fetch_ca", boom)

    with pytest.raises(RuntimeError):
        engine.sync()
