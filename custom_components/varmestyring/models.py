"""Data models for Varmestyring."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any


@dataclass(frozen=True)
class WeatherPoint:
    """Single hourly weather forecast sample from DMI HARMONIE."""

    timestamp: datetime
    temperature_c: float
    wind_speed_ms: float | None = None
    wind_direction_deg: float | None = None
    solar_radiation_wm2: float | None = None


@dataclass(frozen=True)
class PricePoint:
    """Hourly aggregated electricity spot price from Energi Data Service."""

    timestamp: datetime
    price_dkk_kwh: float
    price_eur_mwh: float | None = None


@dataclass(frozen=True)
class ControllerConfig:
    """Configuration parameters for the thermal heating controller."""

    control_mode: str = "climate_setpoint"
    target_temperature: float = 21.0
    base_heating_curve: float = 0.50
    min_setpoint: float = 18.0
    max_setpoint: float = 24.0
    setpoint_step: float = 0.5
    max_offset: float = 2.0
    lookahead_hours: float = 5.0
    kp: float = 1.1
    ki: float = 0.18
    deadband: float = 0.15
    forecast_gain: float = 0.20
    solar_gain: float = 0.75
    wind_gain: float = 0.10
    exposed_wind_direction_deg: float = 180.0
    exposed_wind_half_width_deg: float = 45.0
    exposed_wind_multiplier: float = 1.6
    enable_adaptive_learning: bool = True
    enable_ml_mpc: bool = True
    price_boost_max: float = 0.9
    price_cut_max: float = 1.2
    comfort_band: float = 0.8
    curve_per_degree: float = 0.08
    min_write_interval_minutes: int = 30
    enable_price_optimization: bool = True
    day_target_temperature: float | None = None
    preheat_max_hours: float = 4.0
    solar_threshold_wm2: float = 120.0
    wind_threshold_ms: float = 4.0
    integral_limit: float = 1.5


@dataclass
class ControllerState:
    """Mutable internal controller state carried between control ticks."""

    integral: float = 0.0
    last_eval_time: datetime | None = None
    last_write_time: datetime | None = None
    last_written_setpoint: float | None = None
    last_effective_target: float | None = None
    last_target_change_time: datetime | None = None
    # Online adaptively learned weather parameters (persisted across HA restarts)
    learned_wind_gain: float | None = None
    learned_exposed_wind_multiplier: float | None = None
    learned_solar_gain: float | None = None
    exposed_wind_samples: int = 0
    baseline_wind_samples: int = 0
    solar_samples: int = 0
    # Local ML thermal model (ThermalModelRLS) & previous step observation for RLS update
    thermal_model: Any = None
    prev_indoor_temp: float | None = None
    prev_features: list[float] | None = None
    prev_wind_ms: float = 0.0
    prev_wind_dir_deg: float | None = None


@dataclass(frozen=True)
class PriceContext:
    """Summary of current spot price relative to the rolling window."""

    current_price_dkk_kwh: float | None = None
    average_price_dkk_kwh: float | None = None
    min_price_dkk_kwh: float | None = None
    max_price_dkk_kwh: float | None = None
    percentile_rank: float | None = None  # 0.0 (cheapest) .. 1.0 (most expensive)
    regime: str = "unavailable"  # cheap | normal | expensive | unavailable
    morning_avg_price_dkk_kwh: float | None = None
    preheat_active: bool = False
    preheat_reason: str = "inactive"
    next_heating_start: datetime | None = None


@dataclass(frozen=True)
class WeatherContext:
    """Summary of current and upcoming DMI weather metrics."""

    outdoor_temp_now: float | None = None
    outdoor_temp_future: float | None = None
    outdoor_temp_delta: float | None = None
    solar_wm2_avg: float | None = None
    wind_ms_avg: float | None = None
    wind_dir_deg_avg: float | None = None
    wind_dir_cardinal: str | None = None
    exposed_wind_factor: float = 0.0  # 0.0 (sheltered) .. 1.0 (direct exposed facade)
    effective_wind_gain: float | None = None
    effective_exposed_wind_multiplier: float | None = None
    effective_solar_gain: float | None = None
    exposed_wind_samples: int = 0
    baseline_wind_samples: int = 0
    solar_samples: int = 0
    # Local ML thermal model (ThermalModelRLS) & previous step observation for RLS update
    thermal_model: Any = None
    prev_indoor_temp: float | None = None
    prev_features: list[float] | None = None
    prev_wind_ms: float = 0.0
    prev_wind_dir_deg: float | None = None
    forecast_hours_available: int = 0


@dataclass(frozen=True)
class MpcContext:
    """Summary of the local ML thermal model and 24-hour MPC plan."""

    enabled: bool = False
    optimal_offset: float | None = None
    blend_weight: float = 0.0
    model_confidence: float = 0.0
    samples: int = 0
    prediction_rmse_c: float | None = None
    predicted_indoor_1h: float | None = None
    predicted_indoor_6h: float | None = None
    planned_offsets_6h: list[float] = field(default_factory=list)
    estimated_cost_savings_pct: float = 0.0
    learned_bias: float | None = None
    learned_heat_gain: float | None = None
    learned_envelope_loss: float | None = None
    learned_solar_gain: float | None = None
    wind_chill_map: dict[str, float] = field(default_factory=dict)
    wind_dir_samples: dict[str, int] = field(default_factory=dict)


@dataclass(frozen=True)
class ControlDecision:
    """Full result of a single control cycle evaluation."""

    timestamp: datetime
    indoor_temperature: float
    target_temperature: float
    base_target_temperature: float
    raw_offset: float
    total_offset: float
    pi_offset: float
    p_term: float
    i_term: float
    forecast_offset: float
    solar_offset: float
    wind_offset: float
    weather_offset: float
    price_offset: float
    recommended_setpoint: float
    should_write: bool
    write_reason: str
    weather: WeatherContext = field(default_factory=WeatherContext)
    price: PriceContext = field(default_factory=PriceContext)
    mpc: MpcContext = field(default_factory=MpcContext)
    indoor_sensor_estimated: bool = False
    indoor_sensor_offline_minutes: int = 0
