"""DataUpdateCoordinator for Varmestyring."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import logging
from typing import Any

import aiohttp

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import STATE_OFF, STATE_ON, STATE_UNAVAILABLE, STATE_UNKNOWN
from homeassistant.core import HomeAssistant
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.device_registry import DeviceInfo
from homeassistant.helpers.storage import Store
from homeassistant.helpers.update_coordinator import DataUpdateCoordinator
from homeassistant.util import dt as dt_util

from .const import (
    CONF_BASE_HEATING_CURVE,
    CONF_COMFORT_BAND,
    CONF_CONTROL_MODE,
    CONF_CURVE_PER_DEGREE,
    CONF_DAY_TARGET_TEMP,
    CONF_DEADBAND,
    CONF_DRY_RUN,
    CONF_EMITTER_PROFILE,
    CONF_ENABLE_ADAPTIVE_LEARNING,
    CONF_ENABLE_ML_MPC,
    CONF_ENABLE_PRICE_OPT,
    CONF_EXPOSED_WIND_DIR,
    CONF_EXPOSED_WIND_HALF_WIDTH,
    CONF_EXPOSED_WIND_MULTIPLIER,
    CONF_FORECAST_GAIN,
    CONF_INDOOR_SENSORS,
    CONF_KI,
    CONF_KP,
    CONF_LATITUDE,
    CONF_LONGITUDE,
    CONF_LOOKAHEAD_HOURS,
    CONF_MAX_OFFSET,
    CONF_MAX_SETPOINT,
    CONF_MIN_SETPOINT,
    CONF_MIN_WRITE_INTERVAL,
    CONF_NAME,
    CONF_OUTDOOR_SENSOR,
    CONF_PREHEAT_MAX_HOURS,
    CONF_PRICE_AREA,
    CONF_PRICE_BOOST_MAX,
    CONF_PRICE_CUT_MAX,
    CONF_SCHEDULE_CALENDAR,
    CONF_SETPOINT_STEP,
    CONF_SOLAR_GAIN,
    CONF_TARGET_ENTITY,
    CONF_TARGET_TEMP,
    CONF_WIND_GAIN,
    CONTROL_MODE_CLIMATE,
    CONTROL_MODE_HEATING_CURVE,
    CONTROL_UPDATE_INTERVAL_MINUTES,
    DEFAULT_BASE_HEATING_CURVE,
    DEFAULT_CLIMATE_STEP,
    DEFAULT_COMFORT_BAND,
    DEFAULT_CONTROL_MODE,
    DEFAULT_CURVE_PER_DEGREE,
    DEFAULT_CURVE_STEP,
    DEFAULT_DAY_TARGET_TEMP,
    DEFAULT_DEADBAND,
    DEFAULT_EMITTER_PROFILE,
    DEFAULT_EXPOSED_WIND_DIR,
    DEFAULT_EXPOSED_WIND_HALF_WIDTH,
    DEFAULT_EXPOSED_WIND_MULTIPLIER,
    DEFAULT_MAX_CLIMATE_SETPOINT,
    DEFAULT_MAX_CURVE,
    DEFAULT_MIN_CLIMATE_SETPOINT,
    DEFAULT_MIN_CURVE,
    DEFAULT_MIN_WRITE_INTERVAL,
    DEFAULT_NAME,
    DEFAULT_PREHEAT_MAX_HOURS,
    DEFAULT_PRICE_AREA,
    DEFAULT_TARGET_TEMP,
    DMI_CACHE_MINUTES,
    DOMAIN,
    EMITTER_PRESETS,
    MAX_SENSOR_ESTIMATION_HOURS,
    PRICE_AREA_NONE,
    PRICES_CACHE_MINUTES,
)
from .controller import (
    aggregate_indoor_temperatures,
    estimate_indoor_during_outage,
    evaluate_control,
)
from .dmi import DmiForecastClient
from .ml_mpc import ThermalModelRLS
from .models import (
    ControlDecision,
    ControllerConfig,
    ControllerState,
    PricePoint,
    WeatherPoint,
)
from .prices import EnergiDataServiceClient

_LOGGER = logging.getLogger(__name__)


class VarmestyringCoordinator(DataUpdateCoordinator[ControlDecision | None]):
    """Coordinates DMI weather, Energi Data Service prices, HA sensors, and Vaillant writes."""

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry) -> None:
        self.entry = entry
        self.name_label: str = entry.data.get(CONF_NAME, DEFAULT_NAME)

        super().__init__(
            hass,
            _LOGGER,
            name=f"{DOMAIN}_{self.name_label}",
            update_interval=timedelta(minutes=CONTROL_UPDATE_INTERVAL_MINUTES),
        )

        self._session = async_get_clientsession(hass)
        self._dmi_client = DmiForecastClient(self._async_get_json)
        self._price_client = EnergiDataServiceClient(self._async_get_json)

        self.controller_state = ControllerState()
        self._store: Store[dict[str, Any]] = Store(
            hass, 1, f"{DOMAIN}.{entry.entry_id}"
        )
        self._state_loaded: bool = False
        self._last_saved_learning_sig: tuple[Any, ...] | None = None
        self._cached_forecast: list[WeatherPoint] = []
        self._forecast_updated_at: datetime | None = None
        self._dmi_backoff_until: datetime | None = None
        self._dmi_429_streak: int = 0
        self._cached_prices: list[PricePoint] = []
        self._prices_updated_at: datetime | None = None
        self._prices_backoff_until: datetime | None = None
        self._prices_429_streak: int = 0

        # Last valid indoor sensor state for graceful ML-estimated bridging during BLE/Zigbee dropouts
        self._last_valid_indoor_temp: float | None = None
        self._last_valid_indoor_time: datetime | None = None
        self._estimated_indoor_temp: float | None = None
        self._last_estimate_time: datetime | None = None

        # Runtime mutable controls (restored by number/switch entities on startup)
        self.enabled: bool = True
        self.dry_run: bool = bool(self._get_opt(CONF_DRY_RUN, True))
        self.price_optimization: bool = bool(
            self._get_opt(CONF_ENABLE_PRICE_OPT, self.price_area != PRICE_AREA_NONE)
        )
        self.adaptive_learning: bool = bool(
            self._get_opt(CONF_ENABLE_ADAPTIVE_LEARNING, True)
        )
        self.ml_mpc_enabled: bool = bool(
            self._get_opt(CONF_ENABLE_ML_MPC, True)
        )
        self.target_temperature: float = float(
            self._get_opt(CONF_TARGET_TEMP, DEFAULT_TARGET_TEMP)
        )

    @property
    def device_info(self) -> DeviceInfo:
        """Return DeviceInfo grouping all entities for this Varmestyring instance."""
        return DeviceInfo(
            identifiers={(DOMAIN, self.entry.entry_id)},
            name=self.name_label,
            manufacturer="Varmestyring",
            model=f"Vaillant VR 921 ({self.emitter_profile})",
        )

    @property
    def control_mode(self) -> str:
        return str(self.entry.data.get(CONF_CONTROL_MODE, DEFAULT_CONTROL_MODE))

    @property
    def target_entity_id(self) -> str:
        return str(self.entry.data[CONF_TARGET_ENTITY])

    @property
    def emitter_profile(self) -> str:
        return str(self._get_opt(CONF_EMITTER_PROFILE, DEFAULT_EMITTER_PROFILE))

    @property
    def price_area(self) -> str:
        return str(self._get_opt(CONF_PRICE_AREA, DEFAULT_PRICE_AREA)).lower()

    def _get_opt(self, key: str, default: Any) -> Any:
        """Read from entry.options first, falling back to entry.data, then default."""
        if key in self.entry.options:
            return self.entry.options[key]
        if key in self.entry.data:
            return self.entry.data[key]
        return default

    def build_controller_config(self) -> ControllerConfig:
        """Construct the active ControllerConfig from entry options + emitter preset."""
        preset = EMITTER_PRESETS.get(
            self.emitter_profile, EMITTER_PRESETS[DEFAULT_EMITTER_PROFILE]
        )
        is_curve = self.control_mode == CONTROL_MODE_HEATING_CURVE

        return ControllerConfig(
            control_mode=self.control_mode,
            target_temperature=self.target_temperature,
            base_heating_curve=float(
                self._get_opt(CONF_BASE_HEATING_CURVE, DEFAULT_BASE_HEATING_CURVE)
            ),
            min_setpoint=float(
                self._get_opt(
                    CONF_MIN_SETPOINT,
                    DEFAULT_MIN_CURVE if is_curve else DEFAULT_MIN_CLIMATE_SETPOINT,
                )
            ),
            max_setpoint=float(
                self._get_opt(
                    CONF_MAX_SETPOINT,
                    DEFAULT_MAX_CURVE if is_curve else DEFAULT_MAX_CLIMATE_SETPOINT,
                )
            ),
            setpoint_step=float(
                self._get_opt(
                    CONF_SETPOINT_STEP,
                    DEFAULT_CURVE_STEP if is_curve else DEFAULT_CLIMATE_STEP,
                )
            ),
            max_offset=float(
                self._get_opt(CONF_MAX_OFFSET, preset[CONF_MAX_OFFSET])
            ),
            lookahead_hours=float(
                self._get_opt(CONF_LOOKAHEAD_HOURS, preset[CONF_LOOKAHEAD_HOURS])
            ),
            kp=float(self._get_opt(CONF_KP, preset[CONF_KP])),
            ki=float(self._get_opt(CONF_KI, preset[CONF_KI])),
            deadband=float(self._get_opt(CONF_DEADBAND, DEFAULT_DEADBAND)),
            forecast_gain=float(
                self._get_opt(CONF_FORECAST_GAIN, preset[CONF_FORECAST_GAIN])
            ),
            solar_gain=float(
                self._get_opt(CONF_SOLAR_GAIN, preset[CONF_SOLAR_GAIN])
            ),
            wind_gain=float(self._get_opt(CONF_WIND_GAIN, preset[CONF_WIND_GAIN])),
            exposed_wind_direction_deg=float(
                self._get_opt(CONF_EXPOSED_WIND_DIR, DEFAULT_EXPOSED_WIND_DIR)
            ),
            exposed_wind_half_width_deg=float(
                self._get_opt(
                    CONF_EXPOSED_WIND_HALF_WIDTH, DEFAULT_EXPOSED_WIND_HALF_WIDTH
                )
            ),
            exposed_wind_multiplier=float(
                self._get_opt(
                    CONF_EXPOSED_WIND_MULTIPLIER, DEFAULT_EXPOSED_WIND_MULTIPLIER
                )
            ),
            enable_adaptive_learning=self.adaptive_learning,
            enable_ml_mpc=self.ml_mpc_enabled,
            price_boost_max=float(
                self._get_opt(CONF_PRICE_BOOST_MAX, preset[CONF_PRICE_BOOST_MAX])
            ),
            price_cut_max=float(
                self._get_opt(CONF_PRICE_CUT_MAX, preset[CONF_PRICE_CUT_MAX])
            ),
            comfort_band=float(
                self._get_opt(CONF_COMFORT_BAND, DEFAULT_COMFORT_BAND)
            ),
            curve_per_degree=float(
                self._get_opt(CONF_CURVE_PER_DEGREE, DEFAULT_CURVE_PER_DEGREE)
            ),
            min_write_interval_minutes=int(
                self._get_opt(CONF_MIN_WRITE_INTERVAL, DEFAULT_MIN_WRITE_INTERVAL)
            ),
            enable_price_optimization=(
                self.price_optimization and self.price_area != PRICE_AREA_NONE
            ),
            day_target_temperature=float(
                self._get_opt(CONF_DAY_TARGET_TEMP, DEFAULT_DAY_TARGET_TEMP)
            ),
            preheat_max_hours=float(
                self._get_opt(
                    CONF_PREHEAT_MAX_HOURS,
                    preset.get(CONF_PREHEAT_MAX_HOURS, DEFAULT_PREHEAT_MAX_HOURS),
                )
            ),
        )

    async def _async_get_json(
        self, url: str, params: dict[str, str] | None = None
    ) -> dict[str, Any]:
        """Perform an HTTP GET returning JSON using HA's shared aiohttp session."""
        timeout = aiohttp.ClientTimeout(total=20)
        headers = {"User-Agent": "Varmestyring-HA/2.0.3"}
        async with self._session.get(
            url, params=params, headers=headers, timeout=timeout
        ) as resp:
            resp.raise_for_status()
            return await resp.json(content_type=None)

    async def _async_refresh_dmi(self, now: datetime) -> list[WeatherPoint]:
        """Refresh DMI HARMONIE forecast with 2h cache and 429 exponential backoff."""
        if (
            self._forecast_updated_at is not None
            and (now - self._forecast_updated_at) < timedelta(minutes=DMI_CACHE_MINUTES)
            and self._cached_forecast
        ):
            return self._cached_forecast

        if self._dmi_backoff_until is not None and now < self._dmi_backoff_until:
            return self._cached_forecast

        lat = float(self.entry.data.get(CONF_LATITUDE, self.hass.config.latitude))
        lon = float(self.entry.data.get(CONF_LONGITUDE, self.hass.config.longitude))
        try:
            points = await self._dmi_client.async_fetch_forecast(lat, lon, now=now)
            if points:
                self._cached_forecast = points
                self._forecast_updated_at = now
                self._dmi_429_streak = 0
                self._dmi_backoff_until = None
                _LOGGER.debug(
                    "Fetched %d DMI HARMONIE hourly forecast points", len(points)
                )
        except Exception as err:  # noqa: BLE001
            status = getattr(err, "status", None)
            if status == 429:
                self._dmi_429_streak = min(self._dmi_429_streak + 1, 3)
                backoff_min = 30 * (2 ** (self._dmi_429_streak - 1))  # 30, 60, 120 min
                self._dmi_backoff_until = now + timedelta(minutes=backoff_min)
                _LOGGER.warning(
                    "DMI rate-limited (HTTP 429); backing off %d min and using %d cached points",
                    backoff_min,
                    len(self._cached_forecast),
                )
            else:
                self._dmi_backoff_until = now + timedelta(minutes=15)
                _LOGGER.warning(
                    "Failed to fetch DMI forecast (using %d cached points): %s",
                    len(self._cached_forecast),
                    err or repr(err),
                )
        return self._cached_forecast

    async def _async_refresh_prices(self, now: datetime) -> list[PricePoint]:
        """Refresh Energi Data Service DayAheadPrices with 1h cache and 429 backoff."""
        if self.price_area == PRICE_AREA_NONE:
            return []

        if (
            self._prices_updated_at is not None
            and (now - self._prices_updated_at) < timedelta(minutes=PRICES_CACHE_MINUTES)
            and self._cached_prices
        ):
            return self._cached_prices

        if self._prices_backoff_until is not None and now < self._prices_backoff_until:
            return self._cached_prices

        try:
            points = await self._price_client.async_fetch_prices(
                self.price_area, now=now
            )
            if points:
                self._cached_prices = points
                self._prices_updated_at = now
                self._prices_429_streak = 0
                self._prices_backoff_until = None
                _LOGGER.debug(
                    "Fetched %d hourly %s spot prices", len(points), self.price_area
                )
        except Exception as err:  # noqa: BLE001
            status = getattr(err, "status", None)
            if status == 429:
                self._prices_429_streak = min(self._prices_429_streak + 1, 3)
                backoff_min = 30 * (2 ** (self._prices_429_streak - 1))
                self._prices_backoff_until = now + timedelta(minutes=backoff_min)
                _LOGGER.warning(
                    "Energi Data Service rate-limited (HTTP 429); backing off %d min (using %d cached points)",
                    backoff_min,
                    len(self._cached_prices),
                )
            else:
                self._prices_backoff_until = now + timedelta(minutes=15)
                _LOGGER.warning(
                    "Failed to fetch %s spot prices (using %d cached points): %s",
                    self.price_area,
                    len(self._cached_prices),
                    err,
                )
        return self._cached_prices

    def _read_float_sensor(self, entity_id: str) -> float | None:
        """Read a numeric state from Home Assistant safely."""
        state = self.hass.states.get(entity_id)
        if state is None or state.state in (STATE_UNAVAILABLE, STATE_UNKNOWN, ""):
            return None
        try:
            return float(state.state)
        except (ValueError, TypeError):
            return None

    def _read_indoor_temperature(self) -> float | None:
        """Aggregate all configured HA indoor temperature sensors."""
        sensor_ids: list[str] = list(self.entry.data.get(CONF_INDOOR_SENSORS, []))
        readings: list[float] = []
        for entity_id in sensor_ids:
            val = self._read_float_sensor(entity_id)
            if val is not None:
                readings.append(val)
        return aggregate_indoor_temperatures(readings)

    def _read_outdoor_temperature(self) -> float | None:
        """Read optional measured outdoor temperature sensor (e.g. from Vaillant)."""
        entity_id = self.entry.data.get(CONF_OUTDOOR_SENSOR)
        if not entity_id:
            return None
        return self._read_float_sensor(entity_id)

    def _read_schedule_window(self) -> tuple[datetime | None, datetime | None]:
        """Read (next_heating_start, current_heating_end) from the configured calendar.

        - When calendar is `off` (in setback): returns (start_time_utc, None)
        - When calendar is `on` (active heating): returns (None, end_time_utc)
        """
        entity_id = self._get_opt(CONF_SCHEDULE_CALENDAR, None)
        if not entity_id:
            return (None, None)
        cal_state = self.hass.states.get(str(entity_id))
        if cal_state is None:
            return (None, None)

        def _parse_local(raw: Any) -> datetime | None:
            if not raw:
                return None
            parsed = dt_util.parse_datetime(str(raw))
            if parsed is None:
                return None
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=dt_util.get_default_time_zone())
            return parsed.astimezone(timezone.utc)

        if cal_state.state == STATE_OFF:
            return (_parse_local(cal_state.attributes.get("start_time")), None)
        if cal_state.state == STATE_ON:
            return (None, _parse_local(cal_state.attributes.get("end_time")))
        return (None, None)

    async def _async_apply_to_vaillant(
        self, decision: ControlDecision, now: datetime
    ) -> bool:
        """Send the calculated setpoint to the configured myVAILLANT entity."""
        target_state = self.hass.states.get(self.target_entity_id)
        if target_state is None or target_state.state in (
            STATE_UNAVAILABLE,
            STATE_UNKNOWN,
        ):
            _LOGGER.warning(
                "Target Vaillant entity %s is unavailable; skipping write",
                self.target_entity_id,
            )
            return False

        if self.control_mode == CONTROL_MODE_CLIMATE and target_state.state == STATE_OFF:
            _LOGGER.info(
                "Vaillant climate entity %s is off; skipping setpoint write",
                self.target_entity_id,
            )
            return False

        try:
            if self.control_mode == CONTROL_MODE_HEATING_CURVE:
                await self.hass.services.async_call(
                    "number",
                    "set_value",
                    {
                        "entity_id": self.target_entity_id,
                        "value": decision.recommended_setpoint,
                    },
                    blocking=True,
                )
            else:
                await self.hass.services.async_call(
                    "climate",
                    "set_temperature",
                    {
                        "entity_id": self.target_entity_id,
                        "temperature": decision.recommended_setpoint,
                    },
                    blocking=True,
                )
        except Exception as err:  # noqa: BLE001
            _LOGGER.error(
                "Failed writing %.2f to Vaillant entity %s: %s",
                decision.recommended_setpoint,
                self.target_entity_id,
                err,
            )
            return False

        self.controller_state.last_written_setpoint = decision.recommended_setpoint
        self.controller_state.last_write_time = now
        _LOGGER.info(
            "Updated %s to %.2f (%s | indoor=%.2f, target=%.2f, offset=%+.2f)",
            self.target_entity_id,
            decision.recommended_setpoint,
            decision.write_reason,
            decision.indoor_temperature,
            decision.target_temperature,
            decision.total_offset,
        )
        return True

    async def _async_load_learned_state(self) -> None:
        """Load persisted adaptive weather gains from HA storage once on startup."""
        if self._state_loaded:
            return
        self._state_loaded = True
        try:
            saved = await self._store.async_load()
        except Exception as err:  # noqa: BLE001
            _LOGGER.warning("Could not load Varmestyring learned state: %s", err)
            return
        if not isinstance(saved, dict):
            return
        st = self.controller_state
        if saved.get("learned_wind_gain") is not None:
            st.learned_wind_gain = float(saved["learned_wind_gain"])
        if saved.get("learned_exposed_wind_multiplier") is not None:
            st.learned_exposed_wind_multiplier = float(
                saved["learned_exposed_wind_multiplier"]
            )
        if saved.get("learned_solar_gain") is not None:
            st.learned_solar_gain = float(saved["learned_solar_gain"])
        st.exposed_wind_samples = int(saved.get("exposed_wind_samples", 0))
        st.baseline_wind_samples = int(saved.get("baseline_wind_samples", 0))
        st.solar_samples = int(saved.get("solar_samples", 0))
        if isinstance(saved.get("thermal_model"), dict):
            st.thermal_model = ThermalModelRLS.from_dict(saved["thermal_model"])
        if saved.get("last_valid_indoor_temp") is not None and saved.get(
            "last_valid_indoor_time"
        ):
            try:
                parsed_t = dt_util.parse_datetime(str(saved["last_valid_indoor_time"]))
                if parsed_t is not None:
                    if parsed_t.tzinfo is None:
                        parsed_t = parsed_t.replace(tzinfo=timezone.utc)
                    self._last_valid_indoor_temp = float(saved["last_valid_indoor_temp"])
                    self._last_valid_indoor_time = parsed_t.astimezone(timezone.utc)
            except (ValueError, TypeError):
                pass
        self._last_saved_learning_sig = self._learning_signature()
        _LOGGER.debug("Loaded persisted Varmestyring learned state")

    def _learning_signature(self) -> tuple[Any, ...]:
        st = self.controller_state
        tm_samples = st.thermal_model.samples if isinstance(st.thermal_model, ThermalModelRLS) else 0
        return (
            st.learned_wind_gain,
            st.learned_exposed_wind_multiplier,
            st.learned_solar_gain,
            st.exposed_wind_samples,
            st.baseline_wind_samples,
            st.solar_samples,
            tm_samples,
            round(self._last_valid_indoor_temp, 2)
            if self._last_valid_indoor_temp is not None
            else None,
            self._last_valid_indoor_time.strftime("%Y-%m-%dT%H:%M")
            if self._last_valid_indoor_time is not None
            else None,
        )

    async def _async_save_learned_state(self) -> None:
        """Persist adaptive weather gains and ML thermal model when updated."""
        sig = self._learning_signature()
        if sig == self._last_saved_learning_sig:
            return
        st = self.controller_state
        payload: dict[str, Any] = {
            "learned_wind_gain": st.learned_wind_gain,
            "learned_exposed_wind_multiplier": st.learned_exposed_wind_multiplier,
            "learned_solar_gain": st.learned_solar_gain,
            "exposed_wind_samples": st.exposed_wind_samples,
            "baseline_wind_samples": st.baseline_wind_samples,
            "solar_samples": st.solar_samples,
            "last_valid_indoor_temp": self._last_valid_indoor_temp,
            "last_valid_indoor_time": (
                self._last_valid_indoor_time.isoformat()
                if self._last_valid_indoor_time is not None
                else None
            ),
        }
        if isinstance(st.thermal_model, ThermalModelRLS):
            payload["thermal_model"] = st.thermal_model.to_dict()
        try:
            await self._store.async_save(payload)
            self._last_saved_learning_sig = sig
        except Exception as err:  # noqa: BLE001
            _LOGGER.warning("Could not save Varmestyring learned state: %s", err)

    async def async_reset_learned_weather(self) -> None:
        """Reset all adaptively learned weather gains and ML thermal model."""
        st = self.controller_state
        st.learned_wind_gain = None
        st.learned_exposed_wind_multiplier = None
        st.learned_solar_gain = None
        st.exposed_wind_samples = 0
        st.baseline_wind_samples = 0
        st.solar_samples = 0
        st.thermal_model = None
        st.prev_indoor_temp = None
        st.prev_features = None
        await self._async_save_learned_state()
        await self.async_request_refresh()

    async def async_force_recalculate(self) -> None:
        """Immediately refresh weather/prices and run a control evaluation."""
        self._forecast_updated_at = None
        self._dmi_backoff_until = None
        self._prices_updated_at = None
        self._prices_backoff_until = None
        await self.async_request_refresh()

    async def _async_update_data(self) -> ControlDecision | None:
        """Fetch latest data, evaluate control law, and optionally apply to Vaillant."""
        await self._async_load_learned_state()
        now = datetime.now(timezone.utc)
        forecast = await self._async_refresh_dmi(now)
        prices = await self._async_refresh_prices(now)

        outdoor_temp = self._read_outdoor_temperature()
        next_heating_start, current_heating_end = self._read_schedule_window()
        config = self.build_controller_config()

        indoor_temp = self._read_indoor_temperature()
        indoor_estimated = False
        offline_minutes = 0

        if indoor_temp is not None:
            self._last_valid_indoor_temp = indoor_temp
            self._last_valid_indoor_time = now
            self._estimated_indoor_temp = None
            self._last_estimate_time = None
        else:
            # Bridge wireless indoor sensor dropouts with our learned ML thermal model
            if (
                self._last_valid_indoor_temp is not None
                and self._last_valid_indoor_time is not None
            ):
                offline_hours = (now - self._last_valid_indoor_time).total_seconds() / 3600.0
                if offline_hours <= MAX_SENSOR_ESTIMATION_HOURS:
                    prev_est = (
                        self._estimated_indoor_temp
                        if self._estimated_indoor_temp is not None
                        else self._last_valid_indoor_temp
                    )
                    ref_t = self._last_estimate_time or self._last_valid_indoor_time
                    dt_est_h = max(0.0, (now - ref_t).total_seconds() / 3600.0)
                    indoor_temp = estimate_indoor_during_outage(
                        last_indoor_temp=prev_est,
                        dt_hours=dt_est_h,
                        config=config,
                        state=self.controller_state,
                        forecast=forecast,
                        now=now,
                        measured_outdoor_temp=outdoor_temp,
                    )
                    self._estimated_indoor_temp = indoor_temp
                    self._last_estimate_time = now
                    indoor_estimated = True
                    offline_minutes = int(round(offline_hours * 60.0))
                    _LOGGER.warning(
                        "Indoor sensor offline for %d min for %s; using ML-estimated %.2f °C",
                        offline_minutes,
                        self.name_label,
                        indoor_temp,
                    )

            if indoor_temp is None:
                _LOGGER.warning(
                    "No valid indoor temperature readings available for %s",
                    self.name_label,
                )
                return self.data

        decision = evaluate_control(
            now=now,
            indoor_temperature=indoor_temp,
            config=config,
            state=self.controller_state,
            forecast=forecast,
            prices=prices,
            measured_outdoor_temp=outdoor_temp,
            next_heating_start=next_heating_start,
            current_heating_end=current_heating_end,
            allow_learning=(self.enabled and not self.dry_run),
            indoor_sensor_estimated=indoor_estimated,
            indoor_sensor_offline_minutes=offline_minutes,
        )
        await self._async_save_learned_state()

        if self.enabled and not self.dry_run and decision.should_write:
            await self._async_apply_to_vaillant(decision, now)
        elif decision.should_write and self.dry_run:
            _LOGGER.debug(
                "[DRY RUN] Would set %s to %.2f (%s)",
                self.target_entity_id,
                decision.recommended_setpoint,
                decision.write_reason,
            )

        return decision
