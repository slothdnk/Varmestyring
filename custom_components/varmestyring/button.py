"""Button platform for Varmestyring."""

from __future__ import annotations

from homeassistant.components.button import ButtonEntity
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers.entity_platform import AddEntitiesCallback

from .const import DOMAIN
from .coordinator import VarmestyringCoordinator


async def async_setup_entry(
    hass: HomeAssistant,
    entry: ConfigEntry,
    async_add_entities: AddEntitiesCallback,
) -> None:
    """Set up Varmestyring button entities."""
    coordinator: VarmestyringCoordinator = hass.data[DOMAIN][entry.entry_id]
    async_add_entities(
        [
            VarmestyringRecalculateButton(coordinator, entry),
            VarmestyringResetLearnedButton(coordinator, entry),
        ]
    )


class VarmestyringRecalculateButton(ButtonEntity):
    """Button to force an immediate DMI/price refresh and control recalculation."""

    _attr_has_entity_name = True
    _attr_name = "Recalculate now"
    _attr_translation_key = "force_recalculate"
    _attr_icon = "mdi:refresh"

    def __init__(
        self, coordinator: VarmestyringCoordinator, entry: ConfigEntry
    ) -> None:
        self._coordinator = coordinator
        self._attr_unique_id = f"{entry.entry_id}_force_recalculate"
        self._attr_device_info = coordinator.device_info

    async def async_press(self) -> None:
        """Handle button press."""
        await self._coordinator.async_force_recalculate()


class VarmestyringResetLearnedButton(ButtonEntity):
    """Button to reset adaptively learned wind/solar weather gains."""

    _attr_has_entity_name = True
    _attr_name = "Reset learned weather gains"
    _attr_translation_key = "reset_learned_weather"
    _attr_icon = "mdi:restore"

    def __init__(
        self, coordinator: VarmestyringCoordinator, entry: ConfigEntry
    ) -> None:
        self._coordinator = coordinator
        self._attr_unique_id = f"{entry.entry_id}_reset_learned_weather"
        self._attr_device_info = coordinator.device_info

    async def async_press(self) -> None:
        """Handle button press."""
        await self._coordinator.async_reset_learned_weather()
