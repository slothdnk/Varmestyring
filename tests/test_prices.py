"""Unit tests for the Energi Data Service DayAheadPrices client."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pytest

from custom_components.varmestyring.const import PRICE_AREA_NONE
from custom_components.varmestyring.prices import (
    EnergiDataServiceClient,
    parse_day_ahead_prices,
)


def test_parse_15min_records_aggregates_to_hourly_dkk_kwh() -> None:
    payload = {
        "records": [
            {
                "TimeUTC": "2026-12-18T16:00:00",
                "PriceArea": "DK1",
                "DayAheadPriceDKK": 1000.0,
                "DayAheadPriceEUR": 134.0,
            },
            {
                "TimeUTC": "2026-12-18T16:15:00",
                "PriceArea": "DK1",
                "DayAheadPriceDKK": 1200.0,
                "DayAheadPriceEUR": 160.8,
            },
            {
                "TimeUTC": "2026-12-18T16:30:00",
                "PriceArea": "DK1",
                "DayAheadPriceDKK": 1400.0,
                "DayAheadPriceEUR": 187.6,
            },
            {
                "TimeUTC": "2026-12-18T16:45:00",
                "PriceArea": "DK1",
                "DayAheadPriceDKK": 1200.0,
                "DayAheadPriceEUR": 160.8,
            },
            {
                "TimeUTC": "2026-12-18T17:00:00",
                "PriceArea": "DK1",
                "DayAheadPriceDKK": None,
                "DayAheadPriceEUR": 200.0,  # fallback -> 200 * 7.46 / 1000 = 1.492
            },
        ]
    }
    points = parse_day_ahead_prices(payload)
    assert len(points) == 2
    assert points[0].timestamp == datetime(2026, 12, 18, 16, 0, tzinfo=timezone.utc)
    assert points[0].price_dkk_kwh == pytest.approx(1.20, abs=0.001)
    assert points[1].timestamp == datetime(2026, 12, 18, 17, 0, tzinfo=timezone.utc)
    assert points[1].price_dkk_kwh == pytest.approx(1.492, abs=0.001)


def test_price_client_normalizes_lowercase_area() -> None:
    captured: list[dict | None] = []

    async def fake_fetcher(url: str, params: dict | None) -> dict:
        captured.append(params)
        return {"records": []}

    client = EnergiDataServiceClient(fake_fetcher)
    asyncio.run(client.async_fetch_prices("dk1"))
    assert len(captured) == 1
    assert captured[0]["filter"] == '{"PriceArea": ["DK1"]}'


def test_price_client_skips_when_disabled() -> None:
    called = False

    async def fail_fetcher(url: str, params: dict | None) -> dict:
        nonlocal called
        called = True
        return {}

    client = EnergiDataServiceClient(fail_fetcher)
    result = asyncio.run(client.async_fetch_prices(PRICE_AREA_NONE))
    assert result == []
    assert called is False
