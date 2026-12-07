"""
Contracts for Bank of Canada macro persistence and FX rate provenance.

WHY THIS FILE EXISTS
--------------------
The daily pipeline's Step 1 called BankOfCanadaValetAdapter.fetch_observations()
and then discarded the result. Nothing was written to macro_observation, so the
table froze on whatever a manual run had last left behind (2026-09-24 in this
repo). Every consumer of the FX rate -- the portfolio engine's CAD/USD
conversion, cross-border parity, fundamentals, the news engine, the backtester
and the macro-regime engine -- was working from a rate up to 73 days old while
the Portfolio Intelligence tab advertised "Live FX: BoC Valet Synced".

Separately, the portfolio engine returned a hard-coded 1.4136 whenever the
macro_observation table could not be read, so a database fault published an
invented exchange rate as though it had been observed. 1.4136 is also the
retired fabricated figure that tests/test_alerts.py already forbids in alert
payloads.

These tests pin the fix:
- sync() persists what it fetches, per series
- a vendor outage falls back to stored rows instead of aborting, and only a
  total failure with nothing stored is fatal
- the portfolio engine refuses to fabricate a rate and fails closed instead
- the published rate always travels with the date it was observed
"""

import json
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest

from src.data.boc_valet import BankOfCanadaValetAdapter
from src.data.db import db
from src.engine.portfolio import portfolio_engine


# ---------------------------------------------------------------------------
# Adapter persistence
# ---------------------------------------------------------------------------


class _FakeAdapter(BankOfCanadaValetAdapter):
    """Adapter whose fetch is replaced with a fixed payload or a failure."""

    def __init__(self, observations=None, raises=None):
        # Deliberately skip the parent's __init__ rate-limiter setup so the
        # tests never touch the network.
        self._observations = observations or []
        self._raises = raises
        self.calls = []

    def fetch_observations(self, series_names, recent=10, start_date=None):
        self.calls.append(list(series_names))
        if self._raises is not None:
            raise self._raises
        return list(self._observations)


def _observation(series_id, obs_date, value):
    from src.models.schemas import MacroObservation

    return MacroObservation(
        series_id=series_id,
        observation_date=obs_date,
        knowledge_at=datetime.now(timezone.utc),
        value=value,
        source="BOC_VALET",
        provenance_metadata={"url": "https://bankofcanada.ca/valet/test/json"},
    )


@pytest.fixture
def temp_db(tmp_path, monkeypatch):
    """Point the db singleton at a throwaway SQLite file."""
    db_path = tmp_path / "macro_test.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        """
        CREATE TABLE macro_observation (
            series_id TEXT NOT NULL,
            observation_date TEXT NOT NULL,
            knowledge_at TEXT NOT NULL,
            value REAL NOT NULL,
            source TEXT NOT NULL,
            provenance_metadata TEXT,
            PRIMARY KEY (series_id, observation_date)
        );
        """
    )
    conn.commit()
    conn.close()

    # The read path caches one connection per thread (see Database._read_connection).
    # Without closing it, a read issued after the path changes would still be
    # served by the connection opened against the previous file.
    db.close_read_connection()
    monkeypatch.setattr(db, "_is_sqlite", True)
    monkeypatch.setattr(db, "sqlite_path", str(db_path))
    yield db_path
    db.close_read_connection()


def test_sync_persists_fetched_observations(temp_db):
    """sync() must write what it fetches, per series, and report the counts."""
    adapter = _FakeAdapter(
        observations=[
            _observation("FXUSDCAD", date(2026, 12, 5), 1.4231),
            _observation("FXUSDCAD", date(2026, 12, 6), 1.4239),
            _observation("BD.CDN.10YR.DQ.YLD", date(2026, 12, 4), 3.84),
        ]
    )

    result = adapter.sync(recent=30)

    assert result["written"] == 3
    assert result["by_series"]["FXUSDCAD"] == 2
    assert result["by_series"]["BD.CDN.10YR.DQ.YLD"] == 1
    assert result["vendor_error"] is None

    rows = db.execute_query(
        "SELECT series_id, observation_date, value FROM macro_observation ORDER BY observation_date;"
    )
    assert len(rows) == 3
    assert rows[-1]["value"] == pytest.approx(1.4239)


def test_sync_is_idempotent_on_repeat(temp_db):
    """A second sync over the same dates updates in place rather than duplicating."""
    adapter = _FakeAdapter(
        observations=[_observation("FXUSDCAD", date(2026, 12, 6), 1.4239)]
    )
    adapter.sync(recent=30)
    adapter.sync(recent=30)

    rows = db.execute_query("SELECT COUNT(*) AS cnt FROM macro_observation;")
    assert rows[0]["cnt"] == 1


def test_sync_stores_provenance_as_valid_json(temp_db):
    """provenance_metadata must be valid JSON, not a Python repr."""
    adapter = _FakeAdapter(
        observations=[_observation("FXUSDCAD", date(2026, 12, 6), 1.4239)]
    )
    adapter.sync(recent=30)

    rows = db.execute_query(
        "SELECT provenance_metadata FROM macro_observation WHERE series_id = 'FXUSDCAD';"
    )
    parsed = json.loads(rows[0]["provenance_metadata"])
    assert parsed["url"].startswith("https://bankofcanada.ca/")


def test_vendor_outage_falls_back_to_stored_rows(temp_db):
    """
    A vendor outage must not abort the sync, and must not invent a rate.

    The stored rows remain the fallback; the sync reports zero writes and the
    vendor error so the caller can publish the age of what it is using.
    """
    _FakeAdapter(
        observations=[_observation("FXUSDCAD", date(2026, 12, 6), 1.4239)]
    ).sync(recent=30)

    failing = _FakeAdapter(raises=RuntimeError("vendor 503"))
    result = failing.sync(recent=30)

    assert result["written"] == 0
    assert result["vendor_error"] is not None
    assert "503" in result["vendor_error"]
    # The stored observation is still there and still readable.
    assert failing.latest_observation("FXUSDCAD")["value"] == pytest.approx(1.4239)
    assert result["latest_date"] == "2026-12-06"


def test_total_failure_with_nothing_stored_is_fatal(temp_db):
    """
    A vendor outage with an empty table must raise.

    There is genuinely no rate input at that point, and continuing would mean
    publishing a number that was never observed.
    """
    failing = _FakeAdapter(raises=RuntimeError("vendor 503"))
    with pytest.raises(RuntimeError, match="no FX or benchmark-yield input"):
        failing.sync(recent=30)


def test_latest_observation_returns_none_when_nothing_stored(temp_db):
    """latest_observation must return None, not a constant."""
    adapter = _FakeAdapter()
    assert adapter.latest_observation("FXUSDCAD") is None
    assert adapter.latest_observation_date("FXUSDCAD") is None
    assert adapter.observation_age_days("FXUSDCAD") is None


def test_observation_age_days_is_measured_from_the_stored_date(temp_db):
    """The age must be computed from the observation date, not assumed."""
    old = date.today() - timedelta(days=9)
    _FakeAdapter(observations=[_observation("FXUSDCAD", old, 1.40)]).sync(recent=30)
    assert BankOfCanadaValetAdapter.__new__(BankOfCanadaValetAdapter).observation_age_days(
        "FXUSDCAD"
    ) == 9


# ---------------------------------------------------------------------------
# Portfolio engine: no fabricated rate
# ---------------------------------------------------------------------------


def test_portfolio_refuses_to_fabricate_an_fx_rate(temp_db, monkeypatch):
    """
    With nothing stored, the portfolio engine must fail closed.

    It previously returned a hard-coded 1.4136, which is the retired
    fabricated figure that tests/test_alerts.py already forbids in alert
    payloads.
    """
    monkeypatch.setattr(
        portfolio_engine,
        "get_cad_usd_quote",
        lambda: (_ for _ in ()).throw(
            RuntimeError("No Bank of Canada CAD/USD observation (FXUSDCAD) is stored")
        ),
    )
    with pytest.raises(RuntimeError, match="FXUSDCAD"):
        portfolio_engine.get_default_portfolios()


def test_portfolio_fx_rate_comes_from_a_stored_observation(temp_db, monkeypatch):
    """The rate used must be the stored one, not a constant."""
    _FakeAdapter(
        observations=[_observation("FXUSDCAD", date(2026, 12, 6), 1.4239)]
    ).sync(recent=30)

    monkeypatch.setattr(portfolio_engine, "boc_adapter", _FakeAdapter())
    quote = portfolio_engine.get_cad_usd_quote()
    assert quote["rate"] == pytest.approx(1.4239)
    assert quote["observation_date"] == "2026-12-06"
    assert quote["source"] == "BOC_VALET"


# ---------------------------------------------------------------------------
# Published feed: the rate travels with its date
# ---------------------------------------------------------------------------


def test_published_portfolio_feed_carries_fx_provenance():
    """
    The published feed must state the rate's observation date and source.

    This is the contract that would have caught the original defect: the
    stale rate looked identical to a fresh one because nothing in the feed
    said how old it was.
    """
    bundle = portfolio_engine.get_default_portfolios()
    for pid, p in bundle["portfolios"].items():
        fx = p["fx_exposure"]
        assert "cad_usd_rate_observation_date" in fx, pid
        assert "cad_usd_rate_source" in fx, pid
        assert "cad_usd_rate_age_days" in fx, pid
        assert fx["cad_usd_rate_observation_date"], pid
        # The date must parse and must not be in the future.
        obs = date.fromisoformat(str(fx["cad_usd_rate_observation_date"])[:10])
        assert obs <= datetime.now(timezone.utc).date(), pid
        assert fx["cad_usd_rate"] > 0.0, pid


def test_published_fx_disclaimer_names_the_observation_date():
    """The disclaimer must state the date the rate was observed."""
    bundle = portfolio_engine.get_default_portfolios()
    for pid, p in bundle["portfolios"].items():
        fx = p["fx_exposure"]
        text = " ".join(p["disclaimers"])
        assert "Bank of Canada Valet rate" in text, pid
        assert str(fx["cad_usd_rate_observation_date"]) in text, pid
        assert f"{fx['cad_usd_rate']:.4f}" in text, pid


def test_published_fx_rate_is_the_observed_one_not_the_retired_constant():
    """The published rate must equal the newest stored observation."""
    obs = BankOfCanadaValetAdapter().latest_observation("FXUSDCAD")
    assert obs is not None, "no FX observation stored -- run the macro sync"

    bundle = portfolio_engine.get_default_portfolios()
    for pid, p in bundle["portfolios"].items():
        assert p["fx_exposure"]["cad_usd_rate"] == pytest.approx(obs["value"]), pid


# ---------------------------------------------------------------------------
# UI: no "Live FX" claim without a date
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["web/index.html", "public/index.html"])
def test_ui_does_not_claim_live_fx_without_a_date(path):
    """
    The tab must not advertise an unsourced live FX rate.

    It previously read "Live FX: BoC Valet Synced" unconditionally, while the
    rate behind it was up to 73 days old, and the badge carried a hard-coded
    1.4136.
    """
    p = Path(path)
    if not p.exists():
        pytest.skip(f"{path} not built")
    html = p.read_text(encoding="utf-8")

    assert "Live FX: BoC Valet Synced" not in html
    # The static badge must not carry a hard-coded rate.
    assert "FX: 1.4136" not in html
    # The provenance must be rendered from the feed.
    assert "portfolioFxBadge" in html
    assert "cad_usd_rate_observation_date" in html
    assert "cad_usd_rate_age_days" in html
