"""Energi Data Service client for Danish day-ahead electricity spot prices (DK1/DK2).

Uses the active `DayAheadPrices` dataset (15-minute resolution since Oct 2025)
and aggregates into clean hourly DKK/kWh averages for heat pump load shifting.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
import json
from typing import Any

from .const import ENERGIDATASERVICE_PRICES_URL, PRICE_AREA_NONE
from .models import PricePoint

JsonFetcher = Callable[[str, dict[str, str] | None], Awaitable[dict[str, Any]]]

EUR_TO_DKK_FALLBACK = 7.46


def _parse_utc_timestamp(raw: str) -> datetime:
    """Parse Energi Data Service TimeUTC string into aware UTC datetime."""
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def parse_day_ahead_prices(payload: dict[str, Any]) -> list[PricePoint]:
    """Parse `DayAheadPrices` JSON records and aggregate 15-min slots into hourly averages."""
    records = payload.get("records")
    if not isinstance(records, list) or not records:
        return []

    hourly_dkk: dict[datetime, list[float]] = defaultdict(list)
    hourly_eur: dict[datetime, list[float]] = defaultdict(list)

    for rec in records:
        if not isinstance(rec, dict):
            continue
        raw_time = rec.get("TimeUTC") or rec.get("HourUTC")
        if not isinstance(raw_time, str):
            continue
        try:
            ts = _parse_utc_timestamp(raw_time)
        except ValueError:
            continue

        hour_bucket = ts.replace(minute=0, second=0, microsecond=0)

        dkk_mwh = rec.get("DayAheadPriceDKK")
        eur_mwh = rec.get("DayAheadPriceEUR")

        if dkk_mwh is None and eur_mwh is not None:
            dkk_mwh = float(eur_mwh) * EUR_TO_DKK_FALLBACK

        if dkk_mwh is None:
            continue

        hourly_dkk[hour_bucket].append(float(dkk_mwh) / 1000.0)
        if eur_mwh is not None:
            hourly_eur[hour_bucket].append(float(eur_mwh))

    result: list[PricePoint] = []
    for hour_ts in sorted(hourly_dkk):
        dkk_vals = hourly_dkk[hour_ts]
        eur_vals = hourly_eur.get(hour_ts)
        result.append(
            PricePoint(
                timestamp=hour_ts,
                price_dkk_kwh=round(sum(dkk_vals) / len(dkk_vals), 4),
                price_eur_mwh=(
                    round(sum(eur_vals) / len(eur_vals), 2) if eur_vals else None
                ),
            )
        )

    return result


class EnergiDataServiceClient:
    """Async client for Danish DayAheadPrices (DK1 / DK2)."""

    def __init__(self, fetcher: JsonFetcher) -> None:
        self._fetcher = fetcher

    async def async_fetch_prices(
        self,
        price_area: str,
        now: datetime | None = None,
    ) -> list[PricePoint]:
        """Fetch rolling day-ahead spot prices (-6h .. +36h) for DK1 or DK2."""
        if not price_area or price_area.lower() == PRICE_AREA_NONE:
            return []

        api_area = price_area.upper()
        ref_now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        start_utc = (ref_now - timedelta(hours=6)).strftime("%Y-%m-%dT%H:00")
        end_utc = (ref_now + timedelta(hours=36)).strftime("%Y-%m-%dT%H:00")

        params = {
            "start": start_utc,
            "end": end_utc,
            "filter": json.dumps({"PriceArea": [api_area]}),
            "sort": "TimeUTC asc",
            "limit": "300",
        }

        payload = await self._fetcher(ENERGIDATASERVICE_PRICES_URL, params)
        return parse_day_ahead_prices(payload)
