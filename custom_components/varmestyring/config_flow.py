"""Config flow and Options flow for Varmestyring."""

from __future__ import annotations

import logging
from typing import Any

import voluptuous as vol

from homeassistant.config_entries import (
    ConfigEntry,
    ConfigFlow,
    ConfigFlowResult,
    OptionsFlow,
)
from homeassistant.core import callback
from homeassistant.helpers import selector

from .const import (
    CONF_BASE_HEATING_CURVE,
    CONF_COMFORT_BAND,
    CONF_CONTROL_MODE,
    CONF_CURVE_PER_DEGREE,
    CONF_DAY_TARGET_TEMP,
    CONF_DEADBAND,
    CONF_DRY_RUN,
    CONF_EMITTER_PROFILE,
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
    CONTROL_MODES,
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
    DOMAIN,
    EMITTER_PRESETS,
    EMITTER_PROFILES,
    PRICE_AREA_NONE,
    PRICE_AREAS,
)


_LOGGER = logging.getLogger(__name__)


class VarmestyringConfigFlow(ConfigFlow, domain=DOMAIN):
    """Handle a config flow for Varmestyring."""

    VERSION = 1

    def __init__(self) -> None:
        super().__init__()
        self._user_input: dict[str, Any] = {}

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Step 1: Basic setup — name, control mode, emitter profile, location & price area."""
        try:
            if user_input is not None:
                self._user_input.update(user_input)
                return await self.async_step_entities()

            default_lat = round(float(self.hass.config.latitude or 55.6761), 5)
            default_lon = round(float(self.hass.config.longitude or 12.5683), 5)

            schema = vol.Schema(
                {
                    vol.Required(CONF_NAME, default=DEFAULT_NAME): selector.TextSelector(),
                    vol.Required(
                        CONF_CONTROL_MODE, default=DEFAULT_CONTROL_MODE
                    ): selector.SelectSelector(
                        selector.SelectSelectorConfig(
                            options=CONTROL_MODES,
                            translation_key="control_mode",
                            mode=selector.SelectSelectorMode.DROPDOWN,
                        )
                    ),
                    vol.Required(
                        CONF_EMITTER_PROFILE, default=DEFAULT_EMITTER_PROFILE
                    ): selector.SelectSelector(
                        selector.SelectSelectorConfig(
                            options=EMITTER_PROFILES,
                            translation_key="emitter_profile",
                            mode=selector.SelectSelectorMode.DROPDOWN,
                        )
                    ),
                    vol.Required(
                        CONF_PRICE_AREA, default=DEFAULT_PRICE_AREA
                    ): selector.SelectSelector(
                        selector.SelectSelectorConfig(
                            options=PRICE_AREAS,
                            translation_key="price_area",
                            mode=selector.SelectSelectorMode.DROPDOWN,
                        )
                    ),
                    vol.Required(
                        CONF_LATITUDE, default=default_lat
                    ): selector.NumberSelector(
                        selector.NumberSelectorConfig(
                            min=-90.0,
                            max=90.0,
                            step="any",
                            mode=selector.NumberSelectorMode.BOX,
                        )
                    ),
                    vol.Required(
                        CONF_LONGITUDE, default=default_lon
                    ): selector.NumberSelector(
                        selector.NumberSelectorConfig(
                            min=-180.0,
                            max=180.0,
                            step="any",
                            mode=selector.NumberSelectorMode.BOX,
                        )
                    ),
                }
            )

            return self.async_show_form(step_id="user", data_schema=schema)
        except Exception:
            _LOGGER.exception("Error in Varmestyring async_step_user")
            raise

    async def async_step_entities(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Step 2: Select Vaillant target entity and Home Assistant temperature sensors."""
        errors: dict[str, str] = {}
        control_mode = self._user_input.get(CONF_CONTROL_MODE, DEFAULT_CONTROL_MODE)

        if user_input is not None:
            indoor = user_input.get(CONF_INDOOR_SENSORS) or []
            if not indoor:
                errors[CONF_INDOOR_SENSORS] = "no_indoor_sensors"
            else:
                data = {**self._user_input, **user_input}
                # Start in dry-run mode by default so users can verify before commanding VR 921
                options = {
                    CONF_DRY_RUN: True,
                    CONF_ENABLE_PRICE_OPT: data.get(CONF_PRICE_AREA) != PRICE_AREA_NONE,
                }
                return self.async_create_entry(
                    title=data[CONF_NAME],
                    data=data,
                    options=options,
                )

        target_domain = (
            "number" if control_mode == CONTROL_MODE_HEATING_CURVE else "climate"
        )

        schema_dict: dict[Any, Any] = {
            vol.Required(CONF_TARGET_ENTITY): selector.EntitySelector(
                selector.EntitySelectorConfig(domain=target_domain)
            ),
            vol.Required(CONF_INDOOR_SENSORS): selector.EntitySelector(
                selector.EntitySelectorConfig(
                    domain="sensor",
                    device_class="temperature",
                    multiple=True,
                )
            ),
            vol.Optional(CONF_OUTDOOR_SENSOR): selector.EntitySelector(
                selector.EntitySelectorConfig(
                    domain="sensor",
                    device_class="temperature",
                )
            ),
            vol.Optional(CONF_SCHEDULE_CALENDAR): selector.EntitySelector(
                selector.EntitySelectorConfig(domain="calendar")
            ),
            vol.Required(
                CONF_TARGET_TEMP, default=DEFAULT_TARGET_TEMP
            ): selector.NumberSelector(
                selector.NumberSelectorConfig(
                    min=16.0,
                    max=26.0,
                    step=0.5,
                    unit_of_measurement="°C",
                    mode=selector.NumberSelectorMode.SLIDER,
                )
            ),
        }

        if control_mode == CONTROL_MODE_HEATING_CURVE:
            schema_dict[
                vol.Required(
                    CONF_BASE_HEATING_CURVE, default=DEFAULT_BASE_HEATING_CURVE
                )
            ] = selector.NumberSelector(
                selector.NumberSelectorConfig(
                    min=0.1,
                    max=1.5,
                    step=0.05,
                    mode=selector.NumberSelectorMode.BOX,
                )
            )

        return self.async_show_form(
            step_id="entities",
            data_schema=vol.Schema(schema_dict),
            errors=errors,
        )

    @staticmethod
    @callback
    def async_get_options_flow(config_entry: ConfigEntry) -> OptionsFlow:
        """Return the options flow handler."""
        return VarmestyringOptionsFlow()


class VarmestyringOptionsFlow(OptionsFlow):
    """Handle tuning options for Varmestyring."""

    def _cur(self, key: str, default: Any) -> Any:
        if key in self.config_entry.options:
            return self.config_entry.options[key]
        if key in self.config_entry.data:
            return self.config_entry.data[key]
        return default

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Manage tuning parameters."""
        if user_input is not None:
            return self.async_create_entry(title="", data=user_input)

        profile = self._cur(CONF_EMITTER_PROFILE, DEFAULT_EMITTER_PROFILE)
        preset = EMITTER_PRESETS.get(profile, EMITTER_PRESETS[DEFAULT_EMITTER_PROFILE])
        is_curve = (
            self.config_entry.data.get(CONF_CONTROL_MODE, CONTROL_MODE_CLIMATE)
            == CONTROL_MODE_HEATING_CURVE
        )
        cur_calendar = self._cur(CONF_SCHEDULE_CALENDAR, None)
        calendar_key = (
            vol.Optional(
                CONF_SCHEDULE_CALENDAR, description={"suggested_value": cur_calendar}
            )
            if cur_calendar
            else vol.Optional(CONF_SCHEDULE_CALENDAR)
        )

        schema = vol.Schema(
            {
                vol.Required(
                    CONF_EMITTER_PROFILE, default=profile
                ): selector.SelectSelector(
                    selector.SelectSelectorConfig(
                        options=EMITTER_PROFILES,
                        translation_key="emitter_profile",
                        mode=selector.SelectSelectorMode.DROPDOWN,
                    )
                ),
                vol.Required(
                    CONF_PRICE_AREA,
                    default=self._cur(CONF_PRICE_AREA, DEFAULT_PRICE_AREA),
                ): selector.SelectSelector(
                    selector.SelectSelectorConfig(
                        options=PRICE_AREAS,
                        translation_key="price_area",
                        mode=selector.SelectSelectorMode.DROPDOWN,
                    )
                ),
                calendar_key: selector.EntitySelector(
                    selector.EntitySelectorConfig(domain="calendar")
                ),
                vol.Required(
                    CONF_DAY_TARGET_TEMP,
                    default=self._cur(CONF_DAY_TARGET_TEMP, DEFAULT_DAY_TARGET_TEMP),
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=16.0,
                        max=26.0,
                        step=0.5,
                        unit_of_measurement="°C",
                        mode=selector.NumberSelectorMode.BOX,
                    )
                ),
                vol.Required(
                    CONF_PREHEAT_MAX_HOURS,
                    default=self._cur(
                        CONF_PREHEAT_MAX_HOURS,
                        preset.get(CONF_PREHEAT_MAX_HOURS, DEFAULT_PREHEAT_MAX_HOURS),
                    ),
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=0.0,
                        max=8.0,
                        step=0.5,
                        unit_of_measurement="h",
                        mode=selector.NumberSelectorMode.BOX,
                    )
                ),
                vol.Required(
                    CONF_MIN_SETPOINT,
                    default=self._cur(
                        CONF_MIN_SETPOINT,
                        DEFAULT_MIN_CURVE if is_curve else DEFAULT_MIN_CLIMATE_SETPOINT,
                    ),
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=0.05 if is_curve else 14.0,
                        max=2.0 if is_curve else 25.0,
                        step=0.05 if is_curve else 0.5,
                        mode=selector.NumberSelectorMode.BOX,
                    )
                ),
                vol.Required(
                    CONF_MAX_SETPOINT,
                    default=self._cur(
                        CONF_MAX_SETPOINT,
                        DEFAULT_MAX_CURVE if is_curve else DEFAULT_MAX_CLIMATE_SETPOINT,
                    ),
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=0.2 if is_curve else 18.0,
                        max=3.0 if is_curve else 28.0,
                        step=0.05 if is_curve else 0.5,
                        mode=selector.NumberSelectorMode.BOX,
                    )
                ),
                vol.Required(
                    CONF_SETPOINT_STEP,
                    default=self._cur(
                        CONF_SETPOINT_STEP,
                        DEFAULT_CURVE_STEP if is_curve else DEFAULT_CLIMATE_STEP,
                    ),
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=0.05, max=1.0, step=0.05, mode=selector.NumberSelectorMode.BOX
                    )
                ),
                vol.Required(
                    CONF_MAX_OFFSET,
                    default=self._cur(CONF_MAX_OFFSET, preset[CONF_MAX_OFFSET]),
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=0.5, max=4.0, step=0.1, mode=selector.NumberSelectorMode.BOX
                    )
                ),
                vol.Required(
                    CONF_MIN_WRITE_INTERVAL,
                    default=self._cur(
                        CONF_MIN_WRITE_INTERVAL, DEFAULT_MIN_WRITE_INTERVAL
                    ),
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=15,
                        max=120,
                        step=5,
                        unit_of_measurement="min",
                        mode=selector.NumberSelectorMode.BOX,
                    )
                ),
                vol.Required(
                    CONF_LOOKAHEAD_HOURS,
                    default=self._cur(
                        CONF_LOOKAHEAD_HOURS, preset[CONF_LOOKAHEAD_HOURS]
                    ),
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=1.0,
                        max=12.0,
                        step=0.5,
                        unit_of_measurement="h",
                        mode=selector.NumberSelectorMode.BOX,
                    )
                ),
                vol.Required(
                    CONF_KP, default=self._cur(CONF_KP, preset[CONF_KP])
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=0.0, max=4.0, step=0.1, mode=selector.NumberSelectorMode.BOX
                    )
                ),
                vol.Required(
                    CONF_KI, default=self._cur(CONF_KI, preset[CONF_KI])
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=0.0, max=1.0, step=0.02, mode=selector.NumberSelectorMode.BOX
                    )
                ),
                vol.Required(
                    CONF_DEADBAND, default=self._cur(CONF_DEADBAND, DEFAULT_DEADBAND)
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=0.0, max=0.5, step=0.05, mode=selector.NumberSelectorMode.BOX
                    )
                ),
                vol.Required(
                    CONF_FORECAST_GAIN,
                    default=self._cur(CONF_FORECAST_GAIN, preset[CONF_FORECAST_GAIN]),
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=0.0, max=1.0, step=0.02, mode=selector.NumberSelectorMode.BOX
                    )
                ),
                vol.Required(
                    CONF_SOLAR_GAIN,
                    default=self._cur(CONF_SOLAR_GAIN, preset[CONF_SOLAR_GAIN]),
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=0.0, max=2.5, step=0.05, mode=selector.NumberSelectorMode.BOX
                    )
                ),
                vol.Required(
                    CONF_WIND_GAIN,
                    default=self._cur(CONF_WIND_GAIN, preset[CONF_WIND_GAIN]),
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=0.0, max=0.5, step=0.02, mode=selector.NumberSelectorMode.BOX
                    )
                ),
                vol.Required(
                    CONF_EXPOSED_WIND_DIR,
                    default=self._cur(CONF_EXPOSED_WIND_DIR, DEFAULT_EXPOSED_WIND_DIR),
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=0,
                        max=360,
                        step=5,
                        unit_of_measurement="°",
                        mode=selector.NumberSelectorMode.BOX,
                    )
                ),
                vol.Required(
                    CONF_EXPOSED_WIND_HALF_WIDTH,
                    default=self._cur(
                        CONF_EXPOSED_WIND_HALF_WIDTH, DEFAULT_EXPOSED_WIND_HALF_WIDTH
                    ),
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=10,
                        max=90,
                        step=5,
                        unit_of_measurement="°",
                        mode=selector.NumberSelectorMode.BOX,
                    )
                ),
                vol.Required(
                    CONF_EXPOSED_WIND_MULTIPLIER,
                    default=self._cur(
                        CONF_EXPOSED_WIND_MULTIPLIER, DEFAULT_EXPOSED_WIND_MULTIPLIER
                    ),
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=1.0,
                        max=3.0,
                        step=0.1,
                        unit_of_measurement="x",
                        mode=selector.NumberSelectorMode.BOX,
                    )
                ),
                vol.Required(
                    CONF_PRICE_BOOST_MAX,
                    default=self._cur(
                        CONF_PRICE_BOOST_MAX, preset[CONF_PRICE_BOOST_MAX]
                    ),
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=0.0, max=2.5, step=0.1, mode=selector.NumberSelectorMode.BOX
                    )
                ),
                vol.Required(
                    CONF_PRICE_CUT_MAX,
                    default=self._cur(CONF_PRICE_CUT_MAX, preset[CONF_PRICE_CUT_MAX]),
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=0.0, max=2.5, step=0.1, mode=selector.NumberSelectorMode.BOX
                    )
                ),
                vol.Required(
                    CONF_COMFORT_BAND,
                    default=self._cur(CONF_COMFORT_BAND, DEFAULT_COMFORT_BAND),
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=0.3,
                        max=2.0,
                        step=0.1,
                        unit_of_measurement="°C",
                        mode=selector.NumberSelectorMode.BOX,
                    )
                ),
                vol.Required(
                    CONF_CURVE_PER_DEGREE,
                    default=self._cur(CONF_CURVE_PER_DEGREE, DEFAULT_CURVE_PER_DEGREE),
                ): selector.NumberSelector(
                    selector.NumberSelectorConfig(
                        min=0.02, max=0.30, step=0.01, mode=selector.NumberSelectorMode.BOX
                    )
                ),
            }
        )

        return self.async_show_form(step_id="init", data_schema=schema)
