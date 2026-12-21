"""DMI Open Data EDR client for HARMONIE DINI surface forecasts.

Keyless access to https://opendataapi.dmi.dk/v1/forecastedr/collections/harmonie_dini_sf.
Automatically inspects collection metadata to pick exact parameter names and converts
units (Kelvin -> Celsius, accumulated J/m² -> instantaneous W/m²).
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from datetime import datetime, timedelta, timezone
import logging
from typing import Any

from .const import DMI_EDR_COLLECTION_URL, DMI_EDR_POSITION_URL
from .models import WeatherPoint

_LOGGER = logging.getLogger(__name__)

# Candidate parameter names in priority order
TEMP_CANDIDATES = ("temperature-2m", "temperature-0m")
WIND_CANDIDATES = ("wind-speed-10m", "wind-speed")
WIND_DIR_CANDIDATES = ("wind-dir-10m", "wind-dir")
SOLAR_CANDIDATES = (
    "downward-short-wave-radiation-flux-instant",
    "global-radiation-flux",
    "downward-short-wave-radiation-flux",
    "downward-shortwave-radiation-flux",
    "solar-radiation-flux",
)

JsonFetcher = Callable[[str, dict[str, str] | None], Awaitable[dict[str, Any]]]


def _parse_iso_utc(raw: str) -> datetime:
    """Parse an ISO-8601 timestamp into an aware UTC datetime."""
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _extract_unit_str(param_meta: dict[str, Any] | None) -> str:
    """Extract a normalized unit string from a CoverageJSON/EDR parameter block."""
    if not isinstance(param_meta, dict):
        return ""
    unit = param_meta.get("unit")
    if isinstance(unit, str):
        return unit.lower()
    if isinstance(unit, dict):
        symbol = unit.get("symbol")
        if isinstance(symbol, str):
            return symbol.lower()
        if isinstance(symbol, dict):
            val = symbol.get("value")
            if isinstance(val, str):
                return val.lower()
        label = unit.get("label")
        if isinstance(label, dict):
            return str(next(iter(label.values()), "")).lower()
    return ""


def _convert_temperature(raw: float, unit: str) -> float:
    """Convert raw temperature to Celsius (handles both Kelvin and Celsius)."""
    if "k" in unit and "c" not in unit:
        return raw - 273.15
    # Heuristic safety net: HARMONIE temperatures in K are ~220-330, in °C are -40..50
    if raw > 150.0:
        return raw - 273.15
    return raw


def _convert_radiation_series(
    timestamps: list[datetime],
    values: list[float | None],
    unit: str,
) -> list[float | None]:
    """Convert a radiation series to instantaneous W/m².

    DMI HARMONIE radiation parameters may be instantaneous (W/m²) or accumulated
    since forecast run start (J/m² or W s m⁻²). This handles both cleanly.
    """
    non_null = [v for v in values if v is not None]
    if not non_null:
        return values

    is_accumulated = (
        "j" in unit
        or "w s" in unit
        or "ws" in unit
        or max(non_null) > 2000.0
    )

    if not is_accumulated:
        return [max(0.0, float(v)) if v is not None else None for v in values]

    # Differentiate accumulated J/m² over step duration (seconds) -> W/m²
    result: list[float | None] = [None] * len(values)
    for i in range(1, len(values)):
        cur = values[i]
        prev = values[i - 1]
        if cur is None or prev is None:
            continue
        dt_s = (timestamps[i] - timestamps[i - 1]).total_seconds()
        if dt_s <= 0:
            continue
        diff = cur - prev
        if diff < -5000.0:
            # Forecast run reset; cannot differentiate across boundary
            result[i] = None
        else:
            result[i] = max(0.0, diff / dt_s)

    # Backfill index 0 from index 1 if available so first hour isn't needlessly empty
    if result[0] is None and len(result) > 1 and result[1] is not None:
        result[0] = result[1]

    return result


def parse_coverage_json(
    payload: dict[str, Any],
    temp_param: str,
    wind_param: str | None,
    solar_param: str | None,
    wind_dir_param: str | None = None,
) -> list[WeatherPoint]:
    """Parse a DMI EDR CoverageJSON response into hourly WeatherPoint items."""
    domain = payload.get("domain", {})
    axes = domain.get("axes", {})
    t_axis = axes.get("t", {})
    raw_times = t_axis.get("values", [])
    if not raw_times:
        return []

    timestamps = [_parse_iso_utc(ts) for ts in raw_times]
    ranges = payload.get("ranges", {})
    params_meta = payload.get("parameters", {})

    temp_values = ranges.get(temp_param, {}).get("values", [])
    if not temp_values:
        return []
    temp_unit = _extract_unit_str(params_meta.get(temp_param))

    wind_values = (
        ranges.get(wind_param, {}).get("values", []) if wind_param else []
    )
    wind_dir_values = (
        ranges.get(wind_dir_param, {}).get("values", []) if wind_dir_param else []
    )
    solar_raw = (
        ranges.get(solar_param, {}).get("values", []) if solar_param else []
    )
    solar_unit = _extract_unit_str(params_meta.get(solar_param)) if solar_param else ""
    solar_values = (
        _convert_radiation_series(timestamps, solar_raw, solar_unit)
        if solar_raw and len(solar_raw) == len(timestamps)
        else []
    )

    points: list[WeatherPoint] = []
    for idx, ts in enumerate(timestamps):
        if idx >= len(temp_values) or temp_values[idx] is None:
            continue
        temp_c = _convert_temperature(float(temp_values[idx]), temp_unit)
        wind_ms = (
            max(0.0, float(wind_values[idx]))
            if idx < len(wind_values) and wind_values[idx] is not None
            else None
        )
        wind_dir = (
            float(wind_dir_values[idx]) % 360.0
            if idx < len(wind_dir_values) and wind_dir_values[idx] is not None
            else None
        )
        solar_wm2 = (
            float(solar_values[idx])
            if idx < len(solar_values) and solar_values[idx] is not None
            else None
        )
        points.append(
            WeatherPoint(
                timestamp=ts,
                temperature_c=round(temp_c, 2),
                wind_speed_ms=round(wind_ms, 2) if wind_ms is not None else None,
                wind_direction_deg=(
                    round(wind_dir, 1) if wind_dir is not None else None
                ),
                solar_radiation_wm2=round(solar_wm2, 1) if solar_wm2 is not None else None,
            )
        )

    return points


def select_parameters_from_metadata(
    metadata: dict[str, Any],
) -> tuple[str, str | None, str | None, str | None]:
    """Select the best available (temperature, wind, solar, wind_dir) parameter names."""
    available = set((metadata.get("parameter_names") or {}).keys())
    if not available:
        return (
            TEMP_CANDIDATES[0],
            WIND_CANDIDATES[0],
            SOLAR_CANDIDATES[0],
            WIND_DIR_CANDIDATES[0],
        )

    temp_param = next((p for p in TEMP_CANDIDATES if p in available), TEMP_CANDIDATES[0])
    wind_param = next((p for p in WIND_CANDIDATES if p in available), None)
    solar_param = next((p for p in SOLAR_CANDIDATES if p in available), None)
    wind_dir_param = next((p for p in WIND_DIR_CANDIDATES if p in available), None)
    return (temp_param, wind_param, solar_param, wind_dir_param)


class DmiForecastClient:
    """Async client for DMI HARMONIE DINI EDR position forecasts."""

    # Known live HARMONIE DINI parameter names (avoids extra metadata call burst -> fewer 429s)
    DEFAULT_PARAMS: tuple[str, str | None, str | None, str | None] = (
        "temperature-2m",
        "wind-speed-10m",
        "downward-short-wave-radiation-flux-instant",
        "wind-dir-10m",
    )

    def __init__(self, fetcher: JsonFetcher) -> None:
        self._fetcher = fetcher
        self._cached_params: tuple[str, str | None, str | None, str | None] = (
            self.DEFAULT_PARAMS
        )
        self._params_discovered: bool = False

    async def _discover_parameters(self) -> tuple[str, str | None, str | None, str | None]:
        """Fallback metadata discovery only if default HARMONIE parameter names fail."""
        try:
            meta = await self._fetcher(DMI_EDR_COLLECTION_URL, None)
            self._cached_params = select_parameters_from_metadata(meta)
            self._params_discovered = True
            _LOGGER.debug("Discovered DMI HARMONIE parameters: %s", self._cached_params)
            return self._cached_params
        except Exception as err:  # noqa: BLE001
            _LOGGER.warning(
                "Could not fetch DMI collection metadata (%s); keeping defaults",
                err,
            )
            return self._cached_params

    async def async_fetch_forecast(
        self,
        latitude: float,
        longitude: float,
        now: datetime | None = None,
        horizon_hours: int = 36,
    ) -> list[WeatherPoint]:
        """Fetch hourly forecast for the given WGS84 coordinates in a single request."""
        ref_now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
        temp_param, wind_param, solar_param, wind_dir_param = self._cached_params

        param_list = [
            p for p in (temp_param, wind_param, wind_dir_param, solar_param) if p
        ]
        start_iso = (ref_now - timedelta(hours=1)).strftime("%Y-%m-%dT%H:00:00Z")
        end_iso = (ref_now + timedelta(hours=horizon_hours)).strftime(
            "%Y-%m-%dT%H:00:00Z"
        )

        query = {
            "coords": f"POINT({longitude:.5f} {latitude:.5f})",
            "crs": "crs84",
            "parameter-name": ",".join(param_list),
            "datetime": f"{start_iso}/{end_iso}",
        }

        try:
            payload = await self._fetcher(DMI_EDR_POSITION_URL, query)
        except Exception as err:  # noqa: BLE001
            # Only probe collection metadata on 400/404 (parameter rename), never on 429 rate-limit!
            status = getattr(err, "status", None)
            if status in (400, 404) and not self._params_discovered:
                temp_param, wind_param, solar_param, wind_dir_param = (
                    await self._discover_parameters()
                )
                param_list = [
                    p
                    for p in (temp_param, wind_param, wind_dir_param, solar_param)
                    if p
                ]
                query["parameter-name"] = ",".join(param_list)
                payload = await self._fetcher(DMI_EDR_POSITION_URL, query)
            else:
                raise

        return parse_coverage_json(
            payload=payload,
            temp_param=temp_param,
            wind_param=wind_param,
            solar_param=solar_param,
            wind_dir_param=wind_dir_param,
        )
