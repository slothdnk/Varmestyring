"""Sensor platform for Varmestyring."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from homeassistant.components.sensor import (
    SensorDeviceClass,
    SensorEntity,
    SensorEntityDescription,
    SensorStateClass,
)
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import UnitOfTemperature
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.update_coordinator import CoordinatorEntity

from .const import CONTROL_MODE_HEATING_CURVE, DOMAIN
from .coordinator import VarmestyringCoordinator
from .models import ControlDecision


@dataclass(frozen=True, kw_only=True)
class VarmestyringSensorDescription(SensorEntityDescription):
    """Describes a Varmestyring sensor."""

    value_fn: Callable[[VarmestyringCoordinator, ControlDecision], Any]
    attrs_fn: Callable[[VarmestyringCoordinator, ControlDecision], dict[str, Any]] | None = None


SENSORS: tuple[VarmestyringSensorDescription, ...] = (
    VarmestyringSensorDescription(
        key="indoor_temperature",
        translation_key="indoor_temperature",
        name="Indoor temperature",
        device_class=SensorDeviceClass.TEMPERATURE,
        state_class=SensorStateClass.MEASUREMENT,
        native_unit_of_measurement=UnitOfTemperature.CELSIUS,
        value_fn=lambda _c, d: d.indoor_temperature,
        attrs_fn=lambda _c, d: {
            "sensor_status": (
                "estimated_sensor_offline" if d.indoor_sensor_estimated else "ok"
            ),
            "estimated": d.indoor_sensor_estimated,
            "offline_minutes": d.indoor_sensor_offline_minutes,
        },
    ),
    VarmestyringSensorDescription(
        key="recommended_setpoint",
        translation_key="recommended_setpoint",
        name="Recommended setpoint",
        state_class=SensorStateClass.MEASUREMENT,
        icon="mdi:thermostat-auto",
        value_fn=lambda _c, d: d.recommended_setpoint,
        attrs_fn=lambda c, d: {
            "control_mode": c.control_mode,
            "target_entity": c.target_entity_id,
            "should_write": d.should_write,
            "write_reason": d.write_reason,
            "dry_run": c.dry_run,
            "enabled": c.enabled,
            "effective_target_temperature": d.target_temperature,
            "base_target_temperature": d.base_target_temperature,
            "preheat_active": d.price.preheat_active,
            "preheat_reason": d.price.preheat_reason,
            "next_heating_start": (
                d.price.next_heating_start.isoformat()
                if d.price.next_heating_start
                else None
            ),
        },
    ),
    VarmestyringSensorDescription(
        key="applied_setpoint",
        translation_key="applied_setpoint",
        name="Applied Vaillant setpoint",
        state_class=SensorStateClass.MEASUREMENT,
        icon="mdi:heat-pump",
        value_fn=lambda c, _d: c.controller_state.last_written_setpoint,
        attrs_fn=lambda c, _d: {
            "last_write_time": (
                c.controller_state.last_write_time.isoformat()
                if c.controller_state.last_write_time
                else None
            ),
            "target_entity": c.target_entity_id,
        },
    ),
    VarmestyringSensorDescription(
        key="total_offset",
        translation_key="total_offset",
        name="Total offset",
        state_class=SensorStateClass.MEASUREMENT,
        native_unit_of_measurement=UnitOfTemperature.CELSIUS,
        icon="mdi:delta",
        value_fn=lambda _c, d: d.total_offset,
        attrs_fn=lambda _c, d: {
            "raw_offset": d.raw_offset,
            "pi_offset": d.pi_offset,
            "weather_offset": d.weather_offset,
            "price_offset": d.price_offset,
        },
    ),
    VarmestyringSensorDescription(
        key="pi_offset",
        translation_key="pi_offset",
        name="PI feedback offset",
        state_class=SensorStateClass.MEASUREMENT,
        native_unit_of_measurement=UnitOfTemperature.CELSIUS,
        icon="mdi:sine-wave",
        value_fn=lambda _c, d: d.pi_offset,
        attrs_fn=lambda _c, d: {
            "p_term": d.p_term,
            "i_term": d.i_term,
            "error": round(d.target_temperature - d.indoor_temperature, 3),
        },
    ),
    VarmestyringSensorDescription(
        key="weather_offset",
        translation_key="weather_offset",
        name="DMI weather offset",
        state_class=SensorStateClass.MEASUREMENT,
        native_unit_of_measurement=UnitOfTemperature.CELSIUS,
        icon="mdi:weather-partly-cloudy",
        value_fn=lambda _c, d: d.weather_offset,
        attrs_fn=lambda c, d: {
            "forecast_offset": d.forecast_offset,
            "solar_offset": d.solar_offset,
            "wind_offset": d.wind_offset,
            "outdoor_temp_now": d.weather.outdoor_temp_now,
            "outdoor_temp_future": d.weather.outdoor_temp_future,
            "outdoor_temp_delta": d.weather.outdoor_temp_delta,
            "solar_wm2_avg": d.weather.solar_wm2_avg,
            "wind_ms_avg": d.weather.wind_ms_avg,
            "wind_dir_deg_avg": d.weather.wind_dir_deg_avg,
            "wind_dir_cardinal": d.weather.wind_dir_cardinal,
            "exposed_wind_factor": d.weather.exposed_wind_factor,
            "effective_wind_gain": d.weather.effective_wind_gain,
            "effective_exposed_wind_multiplier": d.weather.effective_exposed_wind_multiplier,
            "effective_solar_gain": d.weather.effective_solar_gain,
            "exposed_wind_samples": d.weather.exposed_wind_samples,
            "baseline_wind_samples": d.weather.baseline_wind_samples,
            "solar_samples": d.weather.solar_samples,
            "adaptive_learning_enabled": c.adaptive_learning,
            "forecast_hours_available": d.weather.forecast_hours_available,
        },
    ),
    VarmestyringSensorDescription(
        key="price_offset",
        translation_key="price_offset",
        name="Spot price offset",
        state_class=SensorStateClass.MEASUREMENT,
        native_unit_of_measurement=UnitOfTemperature.CELSIUS,
        icon="mdi:flash-outline",
        value_fn=lambda _c, d: d.price_offset,
        attrs_fn=lambda c, d: {
            "price_area": c.price_area,
            "regime": d.price.regime,
            "percentile_rank": d.price.percentile_rank,
            "current_price_dkk_kwh": d.price.current_price_dkk_kwh,
            "average_price_dkk_kwh": d.price.average_price_dkk_kwh,
            "min_price_dkk_kwh": d.price.min_price_dkk_kwh,
            "max_price_dkk_kwh": d.price.max_price_dkk_kwh,
            "morning_avg_price_dkk_kwh": d.price.morning_avg_price_dkk_kwh,
            "preheat_active": d.price.preheat_active,
            "preheat_reason": d.price.preheat_reason,
            "next_heating_start": (
                d.price.next_heating_start.isoformat()
                if d.price.next_heating_start
                else None
            ),
        },
    ),
    VarmestyringSensorDescription(
        key="spot_price",
        translation_key="spot_price",
        name="Electricity spot price",
        state_class=SensorStateClass.MEASUREMENT,
        native_unit_of_measurement="DKK/kWh",
        icon="mdi:currency-krone",
        value_fn=lambda _c, d: d.price.current_price_dkk_kwh,
        attrs_fn=lambda c, d: {
            "price_area": c.price_area,
            "regime": d.price.regime,
            "average_price_dkk_kwh": d.price.average_price_dkk_kwh,
        },
    ),
    VarmestyringSensorDescription(
        key="ml_mpc_offset",
        translation_key="ml_mpc_offset",
        name="AI / MPC optimal offset",
        state_class=SensorStateClass.MEASUREMENT,
        native_unit_of_measurement=UnitOfTemperature.CELSIUS,
        icon="mdi:robot-outline",
        value_fn=lambda _c, d: d.mpc.optimal_offset,
        attrs_fn=lambda _c, d: {
            "enabled": d.mpc.enabled,
            "model_confidence_pct": round(d.mpc.model_confidence * 100.0, 1),
            "mpc_blend_weight_pct": round(d.mpc.blend_weight * 100.0, 1),
            "samples": d.mpc.samples,
            "prediction_rmse_c": d.mpc.prediction_rmse_c,
            "predicted_indoor_1h": d.mpc.predicted_indoor_1h,
            "predicted_indoor_6h": d.mpc.predicted_indoor_6h,
            "planned_offsets_6h": d.mpc.planned_offsets_6h,
            "estimated_24h_cost_savings_pct": d.mpc.estimated_cost_savings_pct,
            "learned_bias": d.mpc.learned_bias,
            "learned_heat_gain": d.mpc.learned_heat_gain,
            "learned_envelope_loss": d.mpc.learned_envelope_loss,
            "learned_solar_gain": d.mpc.learned_solar_gain,
            "wind_chill_map": d.mpc.wind_chill_map,
            "wind_dir_samples": d.mpc.wind_dir_samples,
        },
    ),
)


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up Varmestyring sensor entities."""
    coordinator: VarmestyringCoordinator = hass.data[DOMAIN][entry.entry_id]
    async_add_entities(
        VarmestyringSensor(coordinator, entry, desc) for desc in SENSORS
    )


class VarmestyringSensor(CoordinatorEntity[VarmestyringCoordinator], SensorEntity):
    """Representation of a Varmestyring diagnostic/telemetry sensor."""

    entity_description: VarmestyringSensorDescription
    _attr_has_entity_name = True

    def __init__(
        self,
        coordinator: VarmestyringCoordinator,
        entry: ConfigEntry,
        description: VarmestyringSensorDescription,
    ) -> None:
        super().__init__(coordinator)
        self.entity_description = description
        self._attr_unique_id = f"{entry.entry_id}_{description.key}"
        self._attr_device_info = coordinator.device_info

        # Set unit dynamically for setpoint sensors depending on control mode
        if description.key in ("recommended_setpoint", "applied_setpoint"):
            if coordinator.control_mode != CONTROL_MODE_HEATING_CURVE:
                self._attr_native_unit_of_measurement = UnitOfTemperature.CELSIUS

    @property
    def native_value(self) -> Any:
        if self.coordinator.data is None:
            return None
        return self.entity_description.value_fn(self.coordinator, self.coordinator.data)

    @property
    def extra_state_attributes(self) -> dict[str, Any] | None:
        if self.coordinator.data is None or self.entity_description.attrs_fn is None:
            return None
        return self.entity_description.attrs_fn(self.coordinator, self.coordinator.data)
