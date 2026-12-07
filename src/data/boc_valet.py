"""
Bank of Canada Valet API Adapter
Official, free, public API for Canadian Macroeconomic & Foreign Exchange Data.
"""

from datetime import date, datetime, timezone
from typing import List, Dict, Any, Optional
import json

import requests

from config.settings import settings
from src.data.db import db
from src.data.rate_limiter import registry
from src.models.schemas import MacroObservation

# The series the platform actually consumes. FXUSDCAD drives every CAD/USD
# conversion in the portfolio engine; the two GoC benchmark yields feed the
# macro-regime and cross-border layers.
DEFAULT_SERIES = ("FXUSDCAD", "BD.CDN.10YR.DQ.YLD", "BD.CDN.2YR.DQ.YLD")


class BankOfCanadaValetAdapter:
    """
    Adapter for Bank of Canada Valet API.
    Provides daily CAD/USD rates, GoC benchmark bond yields, and policy interest rates.
    """
    def __init__(self):
        self.base_url = settings.BOC_VALET_BASE_URL
        self.rate_limiter = registry.get_limiter("bankofcanada.ca", default_rate=5.0)

    def fetch_observations(
        self,
        series_names: List[str],
        recent: Optional[int] = 10,
        start_date: Optional[date] = None,
    ) -> List[MacroObservation]:
        """
        Fetch observations for one or more series.
        series_names: e.g. ['FXUSDCAD', 'V39051', 'V39055', 'STATIC_LIQUIDITY_TARGET_CAN']
        """
        self.rate_limiter.acquire(1.0)

        series_str = ",".join(series_names)
        url = f"{self.base_url}/observations/{series_str}/json"
        params = {}
        if recent:
            params["recent"] = recent
        if start_date:
            params["start_date"] = start_date.isoformat()

        response = requests.get(url, params=params, timeout=15)
        response.raise_for_status()
        data = response.json()

        observations_raw = data.get("observations", [])
        results: List[MacroObservation] = []
        knowledge_at = datetime.now(timezone.utc)

        for obs in observations_raw:
            obs_date_str = obs.get("d")
            if not obs_date_str:
                continue
            obs_date = date.fromisoformat(obs_date_str)

            for series in series_names:
                if series in obs and "v" in obs[series]:
                    val_str = obs[series]["v"]
                    try:
                        val_float = float(val_str)
                        results.append(
                            MacroObservation(
                                series_id=series,
                                observation_date=obs_date,
                                knowledge_at=knowledge_at,
                                value=val_float,
                                source="BOC_VALET",
                                provenance_metadata={
                                    "url": url,
                                    "original_raw_value": val_str,
                                },
                            )
                        )
                    except ValueError:
                        continue  # Skip unparseable or blank values (holidays)

        return results

    def get_latest_cad_usd_fx(self) -> Optional[MacroObservation]:
        """
        Convenience method to retrieve the latest daily CAD/USD FX rate.
        """
        obs = self.fetch_observations(["FXUSDCAD"], recent=1)
        return obs[-1] if obs else None

    # ------------------------------------------------------------------
    # Persist
    # ------------------------------------------------------------------
    def sync(
        self,
        series_names: Optional[List[str]] = None,
        recent: int = 30,
    ) -> Dict[str, Any]:
        """
        Fetch Bank of Canada observations and upsert them into macro_observation.

        Returns {"written": int, "by_series": {...}, "latest_date": str|None}.

        WHY THIS EXISTS: the daily pipeline's Step 1 has always called
        fetch_observations() and then thrown the result away. Nothing was ever
        written to macro_observation, so the table froze on whatever a manual
        run had last left behind (2026-09-24 for this repo). Every consumer that
        reads the FX rate from the database -- the portfolio engine's CAD/USD
        conversion, the cross-border parity engine, the fundamentals engine,
        the news engine, the backtester and the macro-regime engine -- was
        therefore working from a rate that was up to 73 days old while the
        page advertised "Live FX: BoC Valet Synced".

        A vendor outage does not abort the sync: the previously stored rows
        remain the fallback, and the observation date published alongside the
        rate says how old it is. Only a total failure that leaves nothing
        stored at all is fatal, because then there is genuinely no rate input.
        """
        if series_names is None:
            series_names = list(DEFAULT_SERIES)

        try:
            observations = self.fetch_observations(series_names, recent=recent)
        except Exception as exc:
            stored = self._stored_series_count(series_names)
            if stored == 0:
                raise RuntimeError(
                    "Bank of Canada Valet fetch failed and no macro observations are "
                    "stored, so there is no FX or benchmark-yield input: %s: %s"
                    % (type(exc).__name__, exc)
                ) from exc
            # The stored rows are the fallback. The caller publishes the
            # observation date alongside the rate, so the age is visible.
            return {
                "written": 0,
                "by_series": {s: 0 for s in series_names},
                "latest_date": self.latest_observation_date(series_names[0]),
                "vendor_error": f"{type(exc).__name__}: {exc}",
            }

        by_series: Dict[str, int] = {s: 0 for s in series_names}
        for o in observations:
            db.execute_write(
                """
                INSERT INTO macro_observation
                    (series_id, observation_date, knowledge_at, value, source, provenance_metadata)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(series_id, observation_date) DO UPDATE SET
                    value = excluded.value,
                    knowledge_at = excluded.knowledge_at,
                    source = excluded.source,
                    provenance_metadata = excluded.provenance_metadata;
                """,
                (
                    o.series_id,
                    o.observation_date.isoformat(),
                    o.knowledge_at.isoformat(),
                    o.value,
                    o.source,
                    json.dumps(o.provenance_metadata or {}),
                ),
            )
            by_series[o.series_id] = by_series.get(o.series_id, 0) + 1

        written = sum(by_series.values())
        if written == 0:
            stored = self._stored_series_count(series_names)
            if stored == 0:
                raise RuntimeError(
                    "Bank of Canada Valet returned no usable observations and none are "
                    "stored, so there is no FX or benchmark-yield input."
                )
        return {
            "written": written,
            "by_series": by_series,
            "latest_date": self.latest_observation_date(series_names[0]),
            "vendor_error": None,
        }

    def _stored_series_count(self, series_names: List[str]) -> int:
        """How many of the requested series have at least one stored row."""
        total = 0
        for s in series_names:
            rows = db.execute_query(
                "SELECT COUNT(*) AS cnt FROM macro_observation WHERE series_id = ?;",
                (s,),
            )
            total += int(rows[0]["cnt"]) if rows else 0
        return total

    def latest_observation_date(self, series_id: str) -> Optional[str]:
        """The most recent stored observation date for one series, or None."""
        rows = db.execute_query(
            """
            SELECT observation_date FROM macro_observation
            WHERE series_id = ?
            ORDER BY observation_date DESC LIMIT 1;
            """,
            (series_id,),
        )
        return str(rows[0]["observation_date"]) if rows else None

    def latest_observation(self, series_id: str) -> Optional[Dict[str, Any]]:
        """
        The most recent stored observation for one series, with its date.

        Returns None when nothing is stored. Callers must handle None: there is
        deliberately no fallback constant, because a fabricated FX rate is
        exactly the failure this table's persistence was added to fix.
        """
        rows = db.execute_query(
            """
            SELECT series_id, observation_date, value, source
            FROM macro_observation
            WHERE series_id = ?
            ORDER BY observation_date DESC LIMIT 1;
            """,
            (series_id,),
        )
        if not rows:
            return None
        r = rows[0]
        return {
            "series_id": r["series_id"],
            "observation_date": str(r["observation_date"]),
            "value": float(r["value"]),
            "source": r["source"],
        }

    def observation_age_days(self, series_id: str) -> Optional[int]:
        """
        Whole days between the newest stored observation and today.

        None when nothing is stored. A large number means the rate on screen is
        stale even though it is the best value available.
        """
        latest = self.latest_observation_date(series_id)
        if not latest:
            return None
        try:
            obs = date.fromisoformat(str(latest)[:10])
        except ValueError:
            return None
        return (datetime.now(timezone.utc).date() - obs).days

    def get_canadian_yield_curve(self) -> Dict[str, float]:
        """
        Fetch latest 2Y and 10Y Government of Canada benchmark bond yields.
        BD.CDN.2YR.DQ.YLD: 2-Year Benchmark Yield
        BD.CDN.10YR.DQ.YLD: 10-Year Benchmark Yield
        """
        obs = self.fetch_observations(["BD.CDN.2YR.DQ.YLD", "BD.CDN.10YR.DQ.YLD"], recent=2)
        curve = {}
        for item in obs:
            curve[item.series_id] = item.value
        return curve
