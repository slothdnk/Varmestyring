"""Switch platform for Varmestyring runtime toggles."""

from __future__ import annotations

from homeassistant.components.switch import SwitchEntity
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import STATE_OFF, STATE_ON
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
    """Set up Varmestyring switch entities."""
    coordinator: VarmestyringCoordinator = hass.data[DOMAIN][entry.entry_id]
    async_add_entities(
        [
            VarmestyringToggleSwitch(
                coordinator=coordinator,
                entry=entry,
                key="enabled",
                name="Active control",
                icon="mdi:power",
                attr_name="enabled",
            ),
            VarmestyringToggleSwitch(
                coordinator=coordinator,
                entry=entry,
                key="dry_run",
                name="Dry run (shadow mode)",
                icon="mdi:eye-outline",
                attr_name="dry_run",
            ),
            VarmestyringToggleSwitch(
                coordinator=coordinator,
                entry=entry,
                key="price_optimization",
                name="Spot price optimization",
                icon="mdi:cash-clock",
                attr_name="price_optimization",
            ),
            VarmestyringToggleSwitch(
                coordinator=coordinator,
                entry=entry,
                key="adaptive_learning",
                name="Adaptive weather learning",
                icon="mdi:brain",
                attr_name="adaptive_learning",
            ),
            VarmestyringToggleSwitch(
                coordinator=coordinator,
                entry=entry,
                key="ml_mpc_optimizer",
                name="AI / MPC 24h optimizer",
                icon="mdi:robot-outline",
                attr_name="ml_mpc_enabled",
            ),
        ]
    )


class VarmestyringToggleSwitch(RestoreEntity, SwitchEntity):
    """Restorable boolean switch backed by a coordinator attribute."""

    _attr_has_entity_name = True

    def __init__(
        self,
        coordinator: VarmestyringCoordinator,
        entry: ConfigEntry,
        key: str,
        name: str,
        icon: str,
        attr_name: str,
    ) -> None:
        self._coordinator = coordinator
        self._attr_name_on_coord = attr_name
        self._attr_unique_id = f"{entry.entry_id}_{key}"
        self._attr_translation_key = key
        self._attr_name = name
        self._attr_icon = icon
        self._attr_device_info = coordinator.device_info

    async def async_added_to_hass(self) -> None:
        """Restore switch state across restarts."""
        await super().async_added_to_hass()
        last_state = await self.async_get_last_state()
        if last_state is not None and last_state.state in (STATE_ON, STATE_OFF):
            setattr(
                self._coordinator,
                self._attr_name_on_coord,
                last_state.state == STATE_ON,
            )

    @property
    def is_on(self) -> bool:
        return bool(getattr(self._coordinator, self._attr_name_on_coord))

    async def async_turn_on(self, **kwargs) -> None:
        setattr(self._coordinator, self._attr_name_on_coord, True)
        self.async_write_ha_state()
        await self._coordinator.async_request_refresh()

    async def async_turn_off(self, **kwargs) -> None:
        setattr(self._coordinator, self._attr_name_on_coord, False)
        self.async_write_ha_state()
        await self._coordinator.async_request_refresh()
