"""
Observed sovereign benchmark yields (2Y and 10Y) for the regime rate input.

WHY THIS MODULE EXISTS
----------------------
`src/engine/quant_intel.py` classified every regime, for every security, against

    yield_spread_10y_2y = 0.45 if country == "US" else 0.55

Two typed-in constants. They never changed, so the rate input to regime
classification was frozen at a guess for the whole life of the platform. Measured
against the observed curve on 2026-11-27 the invention was wrong in both markets
and wrong in the same direction:

    US  observed 2Y 4.69 / 10Y 4.94 -> spread +0.25   (the constant said +0.45)
    CA  observed 2Y 3.24 / 10Y 3.65 -> spread +0.41   (the constant said +0.55)

SOURCES
-------
Both are keyless, free, and cleared for this use:

  * US -- Treasury.gov daily par yield curve, OData XML feed. United States
    Government works are not subject to copyright, so there is no licensing
    question of the kind that blocks Alpaca, Cboe and FINRA elsewhere here.
  * CA -- Bank of Canada Valet JSON API, via the existing adapter in
    src/data/boc_valet.py.

NO FALLBACKS
------------
There is deliberately no default constant anywhere in this module. `latest_spread`
returns None when nothing is stored and callers must fail loudly, exactly as
`_latest_vix_level` does for the volatility input. Returning 0.45 here would
recreate the fabrication this module exists to remove.

SCOPE
-----
Only the 2Y and 10Y tenors are ingested, because that is all the regime rate
input consumes and all the Bank of Canada adapter exposes. The separate
sovereign yield curve feed (data/feeds/sovereign_yield_curve.json) spans eleven
tenors per jurisdiction plus a Nelson-Siegel fit and an ACM term-premium
decomposition; it is NOT sourced from this module and is tracked separately.
"""

from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import requests

from src.data.boc_valet import BankOfCanadaValetAdapter
from src.data.db import db

TREASURY_XML = (
    "https://home.treasury.gov/resource-center/data-chart-center/interest-rates/pages/xml"
)
REQUEST_HEADERS = {
    "User-Agent": "market-intelligence-terminal (personal, non-commercial research)",
    "Accept": "text/xml, application/xml",
}

# Treasury.gov OData field -> internal tenor key. Only the tenors the regime
# input needs are mapped; the feed carries fourteen.
US_FIELD_MAP = {
    "BC_3MONTH": "3M",
    "BC_2YEAR": "2Y",
    "BC_10YEAR": "10Y",
}

# Bank of Canada Valet series -> internal tenor key.
CA_SERIES_MAP = {
    "BD.CDN.2YR.DQ.YLD": "2Y",
    "BD.CDN.10YR.DQ.YLD": "10Y",
}

_ATOM = "{http://www.w3.org/2005/Atom}"

_CREATE_SQL = """
CREATE TABLE IF NOT EXISTS sovereign_yield_daily (
    jurisdiction TEXT NOT NULL,
    trading_date TEXT NOT NULL,
    tenor        TEXT NOT NULL,
    yield_pct    REAL NOT NULL,
    source       TEXT NOT NULL,
    knowledge_at TEXT NOT NULL,
    PRIMARY KEY (jurisdiction, trading_date, tenor)
);
"""


class SovereignYieldEngine:
    """Fetches and stores observed US and Canadian benchmark yields."""

    def __init__(self) -> None:
        self._boc = BankOfCanadaValetAdapter()
        # Populated by sync(): {jurisdiction: "why the fetch failed"}. A non-empty
        # value means that jurisdiction's curve is being carried forward from
        # what was already stored, not refreshed today.
        self.last_failures: Dict[str, str] = {}
        db.execute_write(_CREATE_SQL)

    # ------------------------------------------------------------------
    # Fetch
    # ------------------------------------------------------------------
    def fetch_us(self, years: Optional[List[int]] = None) -> List[Dict[str, Any]]:
        """
        Observed US par yields from Treasury.gov, oldest first.

        A failure on one year does not abort the fetch. The first version of
        this called `raise_for_status()` on every year and the pipeline died
        on 2026-12-03 when Treasury.gov returned 404 for one file -- which
        killed the run before the forward-paper log was committed, so a
        transient vendor error cost a day of the only gate that time can fix.
        Years are now tried newest first, a bad year is skipped, and only a
        total failure raises.
        """
        if years is None:
            this_year = datetime.now(timezone.utc).year
            years = [this_year, this_year - 1]

        out: List[Dict[str, Any]] = []
        failures: List[str] = []
        for year in years:
            try:
                resp = requests.get(
                    TREASURY_XML,
                    headers=REQUEST_HEADERS,
                    params={"data": "daily_treasury_yield_curve", "field_tdr_date_value": year},
                    timeout=30,
                )
                resp.raise_for_status()
                root = ET.fromstring(resp.content)
                entries = root.findall(f"{_ATOM}entry")
            except Exception as exc:  # network, HTTP status, or malformed XML
                failures.append(f"{year}: {type(exc).__name__} {exc}")
                continue

            for entry in entries:
                fields: Dict[str, str] = {}
                for node in entry.iter():
                    tag = node.tag.split("}")[-1]
                    if node.text and node.text.strip():
                        fields[tag] = node.text.strip()
                raw_date = fields.get("NEW_DATE")
                if not raw_date:
                    continue
                trading_date = raw_date[:10]
                for field, tenor in US_FIELD_MAP.items():
                    value = fields.get(field)
                    if value in (None, "", "N/A"):
                        continue
                    out.append(
                        {
                            "jurisdiction": "US",
                            "trading_date": trading_date,
                            "tenor": tenor,
                            "yield_pct": float(value),
                            "source": "treasury.gov",
                        }
                    )
        if not out:
            raise RuntimeError(
                "Treasury.gov returned no usable yield data for any of %s: %s"
                % (years, "; ".join(failures) or "no failures recorded")
            )
        out.sort(key=lambda r: r["trading_date"])
        return out

    def fetch_ca(self, recent: int = 90) -> List[Dict[str, Any]]:
        """Observed Government of Canada benchmark yields from BoC Valet."""
        obs = self._boc.fetch_observations(list(CA_SERIES_MAP), recent=recent)
        out: List[Dict[str, Any]] = []
        for item in obs:
            tenor = CA_SERIES_MAP.get(item.series_id)
            if not tenor or item.value is None:
                continue
            out.append(
                {
                    "jurisdiction": "CA",
                    "trading_date": str(item.observation_date),
                    "tenor": tenor,
                    "yield_pct": float(item.value),
                    "source": "bankofcanada.ca/valet",
                }
            )
        out.sort(key=lambda r: r["trading_date"])
        return out

    # ------------------------------------------------------------------
    # Persist
    # ------------------------------------------------------------------
    def sync(self) -> Dict[str, int]:
        """
        Fetch and upsert both curves. Returns rows written per jurisdiction.

        A source that fails does not abort the sync. The stored rows are the
        fallback: the rate input keeps working off the last observed pair, and
        the observation date published alongside it says how old it is. Only a
        failure that leaves nothing stored at all is fatal, because then there
        is genuinely no rate input and the regime layer must not pretend
        otherwise.
        """
        now = datetime.now(timezone.utc).isoformat()
        counts = {"US": 0, "CA": 0}
        failures: Dict[str, str] = {}
        for jurisdiction, fetcher in (("US", self.fetch_us), ("CA", self.fetch_ca)):
            try:
                rows = fetcher()
            except Exception as exc:
                failures[jurisdiction] = f"{type(exc).__name__}: {exc}"
                continue
            for r in rows:
                db.execute_write(
                    """
                    INSERT INTO sovereign_yield_daily
                        (jurisdiction, trading_date, tenor, yield_pct, source, knowledge_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    ON CONFLICT(jurisdiction, trading_date, tenor)
                    DO UPDATE SET yield_pct = excluded.yield_pct,
                                  source = excluded.source,
                                  knowledge_at = excluded.knowledge_at;
                    """,
                    (
                        r["jurisdiction"],
                        r["trading_date"],
                        r["tenor"],
                        r["yield_pct"],
                        r["source"],
                        now,
                    ),
                )
                counts[r["jurisdiction"]] += 1
        self.last_failures = failures
        if failures and not any(counts.values()):
            raise RuntimeError(
                "Every sovereign yield source failed and nothing is stored: %s"
                % "; ".join(f"{k}: {v}" for k, v in failures.items())
            )
        return counts

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------
    def latest_spread(self, jurisdiction: str) -> Optional[Dict[str, Any]]:
        """The most recent observed 2Y/10Y pair for one jurisdiction, or None.

        Returns None rather than a constant when the pair is incomplete. Both
        tenors must share the same observation date: a spread built from a 2Y
        and a 10Y quoted on different days is not the spread it claims to be.
        """
        rows = db.execute_query(
            """
            SELECT trading_date, tenor, yield_pct, source
            FROM sovereign_yield_daily
            WHERE jurisdiction = ?
              AND trading_date = (
                  SELECT MAX(trading_date) FROM sovereign_yield_daily
                  WHERE jurisdiction = ? AND tenor = '10Y'
              )
            """,
            (jurisdiction, jurisdiction),
        )
        by_tenor = {r["tenor"]: r for r in rows}
        y2, y10 = by_tenor.get("2Y"), by_tenor.get("10Y")
        if not y2 or not y10:
            return None
        if y2["trading_date"] != y10["trading_date"]:
            return None
        return {
            "jurisdiction": jurisdiction,
            "as_of": y10["trading_date"],
            "yield_2y_pct": float(y2["yield_pct"]),
            "yield_10y_pct": float(y10["yield_pct"]),
            "spread_2y10y_pct": round(float(y10["yield_pct"]) - float(y2["yield_pct"]), 4),
            "spread_2y10y_bps": round((float(y10["yield_pct"]) - float(y2["yield_pct"])) * 100.0, 1),
            "source": y10["source"],
        }


sovereign_yield_engine = SovereignYieldEngine()
