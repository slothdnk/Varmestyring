"""Unit tests for the DMI Open Data EDR HARMONIE client."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

import pytest

from custom_components.varmestyring.dmi import (
    DmiForecastClient,
    parse_coverage_json,
    select_parameters_from_metadata,
)


def test_select_parameters_from_metadata() -> None:
    meta = {
        "parameter_names": {
            "temperature-2m": {},
            "wind-speed-10m": {},
            "wind-dir-10m": {},
            "downward-short-wave-radiation-flux-instant": {},
        }
    }
    assert select_parameters_from_metadata(meta) == (
        "temperature-2m",
        "wind-speed-10m",
        "downward-short-wave-radiation-flux-instant",
        "wind-dir-10m",
    )


def test_parse_coverage_json_kelvin_and_accumulated_radiation() -> None:
    payload = {
        "domain": {
            "axes": {
                "t": {
                    "values": [
                        "2026-12-18T11:00:00Z",
                        "2026-12-18T12:00:00Z",
                        "2026-12-18T13:00:00Z",
                    ]
                }
            }
        },
        "parameters": {
            "temperature-2m": {"unit": {"symbol": {"value": "K"}}},
            "wind-speed-10m": {"unit": {"symbol": "m/s"}},
            "global-radiation-flux": {"unit": {"symbol": "J m-2"}},
        },
        "ranges": {
            "temperature-2m": {"values": [275.15, 276.15, 274.15]},
            "wind-speed-10m": {"values": [5.2, 6.0, 7.5]},
            "wind-dir-10m": {"values": [175.0, 182.5, 210.0]},
            # Accumulated J/m²: +720,000 J/m² over 3600s = 200 W/m², then +1,440,000 = 400 W/m²
            "global-radiation-flux": {"values": [0.0, 720000.0, 2160000.0]},
        },
    }

    points = parse_coverage_json(
        payload,
        temp_param="temperature-2m",
        wind_param="wind-speed-10m",
        solar_param="global-radiation-flux",
        wind_dir_param="wind-dir-10m",
    )
    assert len(points) == 3
    assert points[0].temperature_c == pytest.approx(2.0, abs=0.01)
    assert points[1].temperature_c == pytest.approx(3.0, abs=0.01)
    assert points[2].temperature_c == pytest.approx(1.0, abs=0.01)
    assert points[1].solar_radiation_wm2 == pytest.approx(200.0, abs=0.5)
    assert points[2].solar_radiation_wm2 == pytest.approx(400.0, abs=0.5)
    assert points[2].wind_speed_ms == pytest.approx(7.5)
    assert points[0].wind_direction_deg == pytest.approx(175.0)
    assert points[2].wind_direction_deg == pytest.approx(210.0)


def test_parse_coverage_json_instantaneous_radiation() -> None:
    payload = {
        "domain": {"axes": {"t": {"values": ["2026-12-18T12:00:00Z", "2026-12-18T13:00:00Z"]}}},
        "parameters": {
            "temperature-2m": {"unit": {"symbol": "C"}},
            "downward-short-wave-radiation-flux-instant": {"unit": {"symbol": "W m-2"}},
        },
        "ranges": {
            "temperature-2m": {"values": [4.5, 5.0]},
            "downward-short-wave-radiation-flux-instant": {"values": [320.0, -2.0]},
        },
    }
    points = parse_coverage_json(
        payload,
        temp_param="temperature-2m",
        wind_param=None,
        solar_param="downward-short-wave-radiation-flux-instant",
    )
    assert points[0].solar_radiation_wm2 == pytest.approx(320.0)
    # Negative night noise clamped to 0
    assert points[1].solar_radiation_wm2 == 0.0


def test_dmi_client_uses_single_position_request_by_default() -> None:
    calls: list[tuple[str, dict | None]] = []

    async def fake_fetcher(url: str, params: dict | None) -> dict:
        calls.append((url, params))
        return {
            "domain": {"axes": {"t": {"values": ["2026-12-18T12:00:00Z"]}}},
            "parameters": {"temperature-2m": {"unit": {"symbol": "K"}}},
            "ranges": {
                "temperature-2m": {"values": [278.15]},
                "wind-speed-10m": {"values": [4.5]},
                "wind-dir-10m": {"values": [180.0]},
                "downward-short-wave-radiation-flux-instant": {"values": [150.0]},
            },
        }

    client = DmiForecastClient(fake_fetcher)
    now = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)

    pts1 = asyncio.run(client.async_fetch_forecast(55.6761, 12.5683, now=now))
    pts2 = asyncio.run(client.async_fetch_forecast(55.6761, 12.5683, now=now))

    assert len(pts1) == 1
    assert pts1[0].temperature_c == pytest.approx(5.0)
    assert pts1[0].wind_direction_deg == pytest.approx(180.0)
    assert len(pts2) == 1
    # Only 1 position call per fetch — zero redundant metadata burst calls
    assert len(calls) == 2
    assert calls[0][1]["coords"] == "POINT(12.56830 55.67610)"
    assert calls[0][1]["crs"] == "crs84"


def test_dmi_client_does_not_probe_metadata_on_429() -> None:
    calls: list[tuple[str, dict | None]] = []

    class FakeHttp429(Exception):
        status = 429

    async def rate_limited_fetcher(url: str, params: dict | None) -> dict:
        calls.append((url, params))
        raise FakeHttp429("Too Many Requests")

    client = DmiForecastClient(rate_limited_fetcher)
    with pytest.raises(FakeHttp429):
        asyncio.run(client.async_fetch_forecast(57.08178, 10.12321))
    # Must NOT fire a second metadata request after a 429
    assert len(calls) == 1
