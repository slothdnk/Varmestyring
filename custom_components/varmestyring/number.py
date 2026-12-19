"""Number platform for Varmestyring (desired indoor target temperature)."""

from __future__ import annotations

from homeassistant.components.number import NumberDeviceClass, NumberEntity, NumberMode
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import UnitOfTemperature
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddEntitiesCallback
from homeassistant.helpers.restore_state import RestoreEntity

from .const import DOMAIN
from .coordinator import VarmestyringCoordinator


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up Varmestyring number entities."""
    coordinator: VarmestyringCoordinator = hass.data[DOMAIN][entry.entry_id]
    async_add_entities([VarmestyringTargetTempNumber(coordinator, entry)])


class VarmestyringTargetTempNumber(RestoreEntity, NumberEntity):
    """User-adjustable target indoor temperature for Varmestyring."""

    _attr_has_entity_name = True
    _attr_name = "Target indoor temperature"
    _attr_translation_key = "target_temperature"
    _attr_device_class = NumberDeviceClass.TEMPERATURE
    _attr_native_unit_of_measurement = UnitOfTemperature.CELSIUS
    _attr_native_min_value = 16.0
    _attr_native_max_value = 26.0
    _attr_native_step = 0.5
    _attr_mode = NumberMode.BOX
    _attr_icon = "mdi:home-thermometer"

    def __init__(
        self, coordinator: VarmestyringCoordinator, entry: ConfigEntry
    ) -> None:
        self._coordinator = coordinator
        self._attr_unique_id = f"{entry.entry_id}_target_temperature"
        self._attr_device_info = coordinator.device_info

    async def async_added_to_hass(self) -> None:
        """Restore last target temperature across Home Assistant restarts."""
        await super().async_added_to_hass()
        last_state = await self.async_get_last_state()
        if last_state is not None:
            try:
                val = float(last_state.state)
                if self._attr_native_min_value <= val <= self._attr_native_max_value:
                    self._coordinator.target_temperature = val
            except (ValueError, TypeError):
                pass

    @property
    def native_value(self) -> float:
        return self._coordinator.target_temperature

    async def async_set_native_value(self, value: float) -> None:
        self._coordinator.target_temperature = round(float(value), 2)
        self.async_write_ha_state()
        await self._coordinator.async_request_refresh()
