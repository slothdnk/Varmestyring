"""Core predictive + PI heating controller for Vaillant heat pumps.

Combines:
1. PI feedback from Home Assistant indoor temperature sensors (with deadband & anti-windup).
2. Weather feedforward from DMI HARMONIE forecasts:
   - Outdoor temperature trend (pre-heating before cold fronts / backing off before warmups).
   - Solar irradiance gain reduction (preventing sunny-day overheating).
   - Wind chill / infiltration boost (scaled by indoor-outdoor temperature delta).
3. Danish electricity spot price shifting (DK1/DK2 from Energi Data Service)
   with strict indoor comfort guardrails.
4. Vaillant VR 921 cloud-friendly rate limiting & quantization.
"""

from __future__ import annotations

from datetime import datetime, timedelta
import math
from statistics import median

from .const import CONTROL_MODE_HEATING_CURVE
from .ml_mpc import (
    ThermalModelRLS,
    build_feature_vector,
    default_prior_theta,
    solve_mpc_24h,
)
from .models import (
    ControlDecision,
    ControllerConfig,
    ControllerState,
    MpcContext,
    PriceContext,
    PricePoint,
    WeatherContext,
    WeatherPoint,
)


def clamp(value: float, low: float, high: float) -> float:
    """Clamp value to [low, high]."""
    return max(low, min(high, value))


def quantize(value: float, step: float) -> float:
    """Round value to the nearest discrete step."""
    if step <= 0:
        return value
    return round(round(value / step) * step, 4)


def aggregate_indoor_temperatures(readings: list[float]) -> float | None:
    """Aggregate one or more indoor temperature sensor values robustly.

    Uses a trimmed mean when 3+ sensors are provided (resistant to a single
    sensor near a fireplace or open window) and simple mean for 1-2 sensors.
    """
    valid = [v for v in readings if v is not None and math.isfinite(v) and -20.0 <= v <= 60.0]
    if not valid:
        return None
    if len(valid) <= 2:
        return sum(valid) / len(valid)
    med = median(valid)
    # Reject obvious single-sensor outliers (> 4°C from median) while keeping genuine room differences
    filtered = [v for v in valid if abs(v - med) <= 4.0]
    if not filtered:
        return med
    return sum(filtered) / len(filtered)


CARDINALS = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")


def angular_distance_deg(a_deg: float, b_deg: float) -> float:
    """Shortest angular difference between two compass bearings in [0, 180] degrees."""
    return abs(((a_deg - b_deg + 180.0) % 360.0) - 180.0)


def cardinal_direction(deg: float | None) -> str | None:
    """Convert compass bearing (0-360°, meteorological 'from') to 8-point cardinal."""
    if deg is None or not math.isfinite(deg):
        return None
    idx = int(((deg % 360.0) + 22.5) // 45.0) % 8
    return CARDINALS[idx]


def wind_exposure_factor(
    wind_dir_deg: float | None,
    exposed_dir_deg: float = 180.0,
    half_width_deg: float = 45.0,
) -> float:
    """Compute directional wind exposure in [0.0, 1.0] for an exposed facade sector.

    For South (180°) ± 45°:
      - Full 1.0 inside the inner core (±75% of half_width, e.g. 146°..214°)
      - Smooth raised-cosine taper across the sector edge (±half_width+15° -> 0.0)
      - 0.0 outside the sector
    """
    if wind_dir_deg is None or half_width_deg <= 0:
        return 0.0
    delta = angular_distance_deg(wind_dir_deg, exposed_dir_deg)
    inner = half_width_deg * 0.75
    outer = half_width_deg + 15.0
    if delta <= inner:
        return 1.0
    if delta >= outer:
        return 0.0
    t = (delta - inner) / max(1e-6, outer - inner)
    return 0.5 * (1.0 + math.cos(math.pi * t))


def summarize_weather(
    forecast: list[WeatherPoint],
    now: datetime,
    lookahead_hours: float,
    measured_outdoor_temp: float | None = None,
    exposed_wind_direction_deg: float = 180.0,
    exposed_wind_half_width_deg: float = 45.0,
) -> WeatherContext:
    """Compute weighted upcoming weather metrics over the thermal lookahead window."""
    if not forecast:
        return WeatherContext(outdoor_temp_now=measured_outdoor_temp)

    sorted_points = sorted(forecast, key=lambda p: p.timestamp)

    # Find current (nearest to now, within ±90 minutes)
    nearest_now = min(
        sorted_points,
        key=lambda p: abs((p.timestamp - now).total_seconds()),
    )
    forecast_now_temp = (
        nearest_now.temperature_c
        if abs((nearest_now.timestamp - now).total_seconds()) <= 5400
        else sorted_points[0].temperature_c
    )
    outdoor_now = (
        measured_outdoor_temp
        if measured_outdoor_temp is not None and math.isfinite(measured_outdoor_temp)
        else forecast_now_temp
    )

    # Future window: from +1h up to max(lookahead_hours * 1.5, lookahead_hours + 2)
    horizon_end = now + timedelta(hours=max(lookahead_hours * 1.5, lookahead_hours + 2.0))
    future_points = [
        p for p in sorted_points if now < p.timestamp <= horizon_end
    ]

    if not future_points:
        wd = nearest_now.wind_direction_deg
        exp = wind_exposure_factor(wd, exposed_wind_direction_deg, exposed_wind_half_width_deg)
        return WeatherContext(
            outdoor_temp_now=outdoor_now,
            outdoor_temp_future=outdoor_now,
            outdoor_temp_delta=0.0,
            solar_wm2_avg=nearest_now.solar_radiation_wm2,
            wind_ms_avg=nearest_now.wind_speed_ms,
            wind_dir_deg_avg=round(wd, 1) if wd is not None else None,
            wind_dir_cardinal=cardinal_direction(wd),
            exposed_wind_factor=round(exp, 3),
            forecast_hours_available=len(sorted_points),
        )

    # Triangular weighting peaked at lookahead_hours to match building thermal lag
    temp_num = 0.0
    temp_den = 0.0
    for p in future_points:
        dt_h = (p.timestamp - now).total_seconds() / 3600.0
        # Weight peaks near lookahead_hours and tapers gently on both sides
        sigma = max(1.5, lookahead_hours * 0.6)
        weight = math.exp(-0.5 * ((dt_h - lookahead_hours) / sigma) ** 2)
        temp_num += p.temperature_c * weight
        temp_den += weight

    outdoor_future = temp_num / temp_den if temp_den > 0 else outdoor_now
    # Delta uses forecast_now_temp as baseline so systematic bias between an outdoor
    # wall sensor and DMI model grid doesn't create a permanent false trend.
    outdoor_delta = outdoor_future - forecast_now_temp

    # Solar & wind lookahead: near-term window (0..min(4, lookahead*0.7) hours)
    # Use excess-aware averaging so dark post-sunset hours don't erase midday sunshine.
    near_end = now + timedelta(hours=clamp(lookahead_hours * 0.7, 2.0, 4.0))
    near_points = [
        p for p in sorted_points if (now - timedelta(minutes=30)) <= p.timestamp <= near_end
    ] or future_points

    solar_vals = [p.solar_radiation_wm2 for p in near_points if p.solar_radiation_wm2 is not None]
    wind_vals = [p.wind_speed_ms for p in near_points if p.wind_speed_ms is not None]

    # Circular speed-weighted average wind direction
    sin_sum = 0.0
    cos_sum = 0.0
    dir_count = 0
    for p in near_points:
        if p.wind_direction_deg is not None:
            w = max(0.5, p.wind_speed_ms if p.wind_speed_ms is not None else 1.0)
            rad = math.radians(p.wind_direction_deg)
            sin_sum += w * math.sin(rad)
            cos_sum += w * math.cos(rad)
            dir_count += 1

    wind_dir_avg: float | None = None
    if dir_count > 0 and (abs(sin_sum) > 1e-6 or abs(cos_sum) > 1e-6):
        wind_dir_avg = math.degrees(math.atan2(sin_sum, cos_sum)) % 360.0

    exposure = wind_exposure_factor(
        wind_dir_avg,
        exposed_wind_direction_deg,
        exposed_wind_half_width_deg,
    )

    # Blend peak and average solar so short intense winter sun windows still trigger backoff
    solar_avg = (
        0.5 * (sum(solar_vals) / len(solar_vals)) + 0.5 * max(solar_vals)
        if solar_vals
        else None
    )
    wind_avg = sum(wind_vals) / len(wind_vals) if wind_vals else None

    return WeatherContext(
        outdoor_temp_now=round(outdoor_now, 2),
        outdoor_temp_future=round(outdoor_future, 2),
        outdoor_temp_delta=round(outdoor_delta, 2),
        solar_wm2_avg=round(solar_avg, 1) if solar_avg is not None else None,
        wind_ms_avg=round(wind_avg, 2) if wind_avg is not None else None,
        wind_dir_deg_avg=round(wind_dir_avg, 1) if wind_dir_avg is not None else None,
        wind_dir_cardinal=cardinal_direction(wind_dir_avg),
        exposed_wind_factor=round(exposure, 3),
        forecast_hours_available=len(sorted_points),
    )


def summarize_prices(prices: list[PricePoint], now: datetime) -> PriceContext:
    """Evaluate current electricity price against the rolling 24h window."""
    if not prices:
        return PriceContext()

    sorted_prices = sorted(prices, key=lambda p: p.timestamp)

    # Current hour slot: latest price with timestamp <= now (within 90 min)
    past_or_now = [p for p in sorted_prices if p.timestamp <= now]
    current_point = past_or_now[-1] if past_or_now else sorted_prices[0]
    if abs((now - current_point.timestamp).total_seconds()) > 5400:
        return PriceContext()

    # Rolling window: from -6h to +18h (or all available up to 24h ahead)
    window_start = now - timedelta(hours=6)
    window_end = now + timedelta(hours=18)
    window = [p for p in sorted_prices if window_start <= p.timestamp <= window_end]
    if len(window) < 4:
        window = sorted_prices[:24]

    values = [p.price_dkk_kwh for p in window]
    avg_price = sum(values) / len(values)
    min_price = min(values)
    max_price = max(values)
    curr = current_point.price_dkk_kwh

    if len(values) <= 1 or math.isclose(max_price, min_price, abs_tol=1e-4):
        rank = 0.5
    else:
        below = sum(1 for v in values if v < curr)
        equal = sum(1 for v in values if math.isclose(v, curr, abs_tol=1e-4))
        rank = (below + 0.5 * max(0, equal - 1)) / max(1, len(values) - 1)
        rank = clamp(rank, 0.0, 1.0)

    if rank <= 0.30 and curr < avg_price * 0.90:
        regime = "cheap"
    elif rank >= 0.70 and curr > avg_price * 1.10:
        regime = "expensive"
    else:
        regime = "normal"

    return PriceContext(
        current_price_dkk_kwh=round(curr, 4),
        average_price_dkk_kwh=round(avg_price, 4),
        min_price_dkk_kwh=round(min_price, 4),
        max_price_dkk_kwh=round(max_price, 4),
        percentile_rank=round(rank, 3),
        regime=regime,
    )


def _compute_price_offset(
    price_ctx: PriceContext,
    indoor_error: float,
    config: ControllerConfig,
) -> float:
    """Compute price-shifting offset with strict indoor comfort guardrails.

    indoor_error = target_temperature - indoor_temperature
      > 0 means house is colder than target
      < 0 means house is warmer than target
    """
    if not config.enable_price_optimization:
        return 0.0
    if (
        price_ctx.current_price_dkk_kwh is None
        or price_ctx.average_price_dkk_kwh is None
        or price_ctx.percentile_rank is None
    ):
        return 0.0

    # Relative spread check: if prices are nearly flat (< 0.10 DKK/kWh spread), don't shift
    if (
        price_ctx.max_price_dkk_kwh is not None
        and price_ctx.min_price_dkk_kwh is not None
        and (price_ctx.max_price_dkk_kwh - price_ctx.min_price_dkk_kwh) < 0.10
    ):
        return 0.0

    rank = price_ctx.percentile_rank
    curr = price_ctx.current_price_dkk_kwh
    avg = price_ctx.average_price_dkk_kwh

    raw_shift = 0.0
    if rank < 0.35 and curr < avg:
        # Cheap electricity -> gently store heat in floor/building thermal mass
        strength = (0.35 - rank) / 0.35  # 0..1
        # Scale by relative discount, capped at 1.0
        rel_discount = clamp((avg - curr) / max(0.30, abs(avg)), 0.0, 1.0)
        raw_shift = config.price_boost_max * strength * (0.5 + 0.5 * rel_discount)
    elif rank > 0.65 and curr > avg:
        # Expensive electricity -> gently coast using stored heat
        strength = (rank - 0.65) / 0.35  # 0..1
        rel_premium = clamp((curr - avg) / max(0.30, abs(avg)), 0.0, 1.0)
        raw_shift = -config.price_cut_max * strength * (0.5 + 0.5 * rel_premium)

    if raw_shift == 0.0:
        return 0.0

    # Comfort guardrails: taper shifting smoothly to 0 as indoor temp hits comfort band
    band = max(0.2, config.comfort_band)
    if raw_shift > 0:
        # House already warmer than target? Taper down boost.
        overheat = -indoor_error  # > 0 when indoor > target
        if overheat >= band:
            return 0.0
        if overheat > 0:
            raw_shift *= 1.0 - (overheat / band)
    else:
        # House already colder than target? Taper down cut.
        underheat = indoor_error  # > 0 when indoor < target
        if underheat >= band:
            return 0.0
        if underheat > 0:
            raw_shift *= 1.0 - (underheat / band)

    return raw_shift


def _evaluate_morning_preheat(
    *,
    now: datetime,
    indoor_temperature: float,
    config: ControllerConfig,
    prices: list[PricePoint],
    price_ctx: PriceContext,
    next_heating_start: datetime | None,
) -> tuple[float, float, float | None, bool, str]:
    """Compute schedule-aware smart morning pre-heat ahead of setback end.

    When the house is in night setback (e.g. target=19°C) and a scheduled
    heating window is approaching (e.g. 06:00 or 08:00 with day_target=22°C),
    compares current pre-dawn electricity prices against the upcoming morning
    warm-up window (next_heating_start .. +3h):
      - If pre-dawn power is meaningfully cheaper, shifts warm-up earlier into
        the cheap hours and allows thermal storage boost up to price_boost_max.
      - Otherwise, only starts a gentle thermal ramp right before wake-up.

    Returns (effective_target, preheat_price_boost, morning_avg_price, active, reason).
    """
    base_target = config.target_temperature
    day_target = config.day_target_temperature

    if (
        next_heating_start is None
        or day_target is None
        or day_target <= base_target
        or config.preheat_max_hours <= 0
    ):
        return (base_target, 0.0, None, False, "inactive")

    hours_until = (next_heating_start - now).total_seconds() / 3600.0
    if hours_until <= 0:
        return (base_target, 0.0, None, False, "inactive")

    # Compute average spot price during the upcoming morning heating peak (start .. start + 3h)
    morning_end = next_heating_start + timedelta(hours=3)
    morning_prices = [
        p.price_dkk_kwh
        for p in prices
        if next_heating_start <= p.timestamp < morning_end
    ]
    morning_avg = (
        round(sum(morning_prices) / len(morning_prices), 4)
        if morning_prices
        else None
    )

    if hours_until > config.preheat_max_hours:
        return (base_target, 0.0, morning_avg, False, "outside_window")

    curr_price = price_ctx.current_price_dkk_kwh

    # 1. Price-driven early pre-heat: current hour is cheaper than upcoming morning peak
    if (
        config.enable_price_optimization
        and curr_price is not None
        and morning_avg is not None
        and curr_price < morning_avg * 0.92
        and (morning_avg - curr_price) >= 0.08
    ):
        savings_ratio = clamp(
            (morning_avg - curr_price) / max(0.25, abs(morning_avg)),
            0.0,
            1.0,
        )
        # Ramp effective target up to day_target (full day_target once savings >= 15%)
        ramp = clamp(savings_ratio / 0.15, 0.35, 1.0)
        effective_target = base_target + (day_target - base_target) * ramp

        # Extra thermal-mass pre-charge boost scaled by savings & pre-dawn rank
        pre_window = [
            p.price_dkk_kwh
            for p in prices
            if (now - timedelta(minutes=30)) <= p.timestamp < next_heating_start
        ]
        if len(pre_window) >= 2 and max(pre_window) - min(pre_window) >= 0.05:
            cheaper_share = 1.0 - clamp(
                (curr_price - min(pre_window)) / (max(pre_window) - min(pre_window)),
                0.0,
                1.0,
            )
            window_factor = 0.5 + 0.5 * cheaper_share
        else:
            window_factor = 1.0

        raw_boost = config.price_boost_max * savings_ratio * window_factor

        # Respect comfort guardrail relative to effective_target (day target, NOT 19°C setback!)
        band = max(0.2, config.comfort_band)
        overheat = indoor_temperature - effective_target
        if overheat >= band:
            preheat_boost = 0.0
        elif overheat > 0:
            preheat_boost = raw_boost * (1.0 - overheat / band)
        else:
            preheat_boost = raw_boost

        return (effective_target, preheat_boost, morning_avg, True, "cheap_preheat")

    # 2. Gentle thermal lead-in ramp right before wake-up (avoid when power is much pricier now)
    not_much_pricier = (
        curr_price is None
        or morning_avg is None
        or curr_price <= morning_avg * 1.15
    )
    temp_deficit = max(0.0, day_target - indoor_temperature)
    needed_hours = clamp(temp_deficit / 1.0, 0.0, min(1.5, config.preheat_max_hours))
    if not_much_pricier and needed_hours > 0.1 and hours_until <= needed_hours:
        progress = clamp(1.0 - (hours_until / needed_hours) * 0.5, 0.5, 1.0)
        effective_target = base_target + (day_target - base_target) * progress
        return (effective_target, 0.0, morning_avg, True, "thermal_ramp")

    return (base_target, 0.0, morning_avg, False, "waiting")


def _update_adaptive_weather_gains(
    *,
    now: datetime,
    dt_hours: float,
    effective_target: float,
    effective_error: float,
    excess_wind: float,
    cold_factor: float,
    exposed_factor: float,
    excess_solar: float,
    wind_offset: float,
    solar_offset: float,
    price_offset: float,
    config: ControllerConfig,
    state: ControllerState,
    allow_learning: bool,
) -> None:
    """Online normalized-LMS adaptation of directional wind & solar compensation gains.

    Learns strictly during steady-target periods (skipping 1.5h after any setback or
    pre-heat target change) and only when a clear weather signal is present without
    confounding spot-price shifting.
    """
    # Track target stability so setback transitions never corrupt weather gains
    if (
        state.last_effective_target is None
        or abs(effective_target - state.last_effective_target) > 0.1
    ):
        state.last_effective_target = effective_target
        state.last_target_change_time = now
        return

    if not allow_learning or not config.enable_adaptive_learning:
        return
    if dt_hours <= 0.0 or dt_hours > 1.0 or effective_error == 0.0:
        return

    if (
        state.last_target_change_time is not None
        and (now - state.last_target_change_time).total_seconds() < 5400.0
    ):
        # Wait 1.5h after any target change before adapting weather gains
        return

    if abs(price_offset) >= 0.35:
        # Don't mistake active electricity price shifting for weather miscalibration
        return

    clamped_err = clamp(effective_error, -1.5, 1.5)

    # 1. Wind adaptation (cold & genuinely windy, without strong solar confounding)
    if excess_wind >= 1.5 and cold_factor >= 0.3 and solar_offset > -0.20:
        wind_norm = clamp(excess_wind / 5.0, 0.3, 2.0)
        if exposed_factor >= 0.5:
            # Wind from exposed sector (e.g. South ± 45°): adapt directional multiplier
            cur_mult = (
                state.learned_exposed_wind_multiplier
                if state.learned_exposed_wind_multiplier is not None
                else config.exposed_wind_multiplier
            )
            delta_m = 0.06 * dt_hours * clamped_err * exposed_factor * wind_norm * cold_factor
            state.learned_exposed_wind_multiplier = round(
                clamp(cur_mult + delta_m, 1.0, 3.0), 4
            )
            state.exposed_wind_samples += 1
        elif exposed_factor <= 0.15:
            # Sheltered / non-exposed direction: adapt baseline wind gain
            cur_gain = (
                state.learned_wind_gain
                if state.learned_wind_gain is not None
                else config.wind_gain
            )
            delta_g = 0.012 * dt_hours * clamped_err * wind_norm * cold_factor
            state.learned_wind_gain = round(clamp(cur_gain + delta_g, 0.02, 0.35), 4)
            state.baseline_wind_samples += 1

    # 2. Solar gain adaptation (bright sun without strong wind confounding)
    if excess_solar >= 150.0 and wind_offset < 0.25:
        solar_norm = clamp(excess_solar / 400.0, 0.3, 2.0)
        cur_solar = (
            state.learned_solar_gain
            if state.learned_solar_gain is not None
            else config.solar_gain
        )
        # Overheating on sunny day (effective_error < 0) -> increase solar backoff gain
        delta_s = 0.05 * dt_hours * (-clamped_err) * solar_norm
        state.learned_solar_gain = round(clamp(cur_solar + delta_s, 0.15, 2.0), 4)
        state.solar_samples += 1


def estimate_indoor_during_outage(
    *,
    last_indoor_temp: float,
    dt_hours: float,
    config: ControllerConfig,
    state: ControllerState,
    forecast: list[WeatherPoint],
    now: datetime,
    measured_outdoor_temp: float | None = None,
) -> float:
    """Propagate indoor temperature using the learned ML model during sensor dropouts.

    Keeps setback, morning pre-heat, DMI feedforward, and spot-price shifting
    running smoothly even if a wireless BLE/Zigbee room sensor drops offline.
    """
    dt = clamp(dt_hours, 0.0, 1.5)
    if dt <= 0.0:
        return last_indoor_temp

    if not isinstance(state.thermal_model, ThermalModelRLS):
        prior = default_prior_theta(
            exposed_dir_deg=config.exposed_wind_direction_deg,
            exposed_half_width_deg=config.exposed_wind_half_width_deg,
            exposed_multiplier=config.exposed_wind_multiplier,
        )
        state.thermal_model = ThermalModelRLS(theta=list(prior), prior=list(prior))

    weather_ctx = summarize_weather(
        forecast=forecast,
        now=now,
        lookahead_hours=config.lookahead_hours,
        measured_outdoor_temp=measured_outdoor_temp,
        exposed_wind_direction_deg=config.exposed_wind_direction_deg,
        exposed_wind_half_width_deg=config.exposed_wind_half_width_deg,
    )
    outdoor_now = (
        weather_ctx.outdoor_temp_now
        if weather_ctx.outdoor_temp_now is not None
        else 5.0
    )
    wind_ms = weather_ctx.wind_ms_avg if weather_ctx.wind_ms_avg is not None else 3.0
    solar_wm2 = weather_ctx.solar_wm2_avg if weather_ctx.solar_wm2_avg is not None else 0.0

    if state.last_written_setpoint is not None:
        if config.control_mode == CONTROL_MODE_HEATING_CURVE:
            u_applied = (
                state.last_written_setpoint - config.base_heating_curve
            ) / max(0.01, config.curve_per_degree)
        else:
            u_applied = state.last_written_setpoint - config.target_temperature
    else:
        u_applied = 0.0

    predicted = state.thermal_model.predict_next_temp(
        indoor_temp=last_indoor_temp,
        control_u=clamp(u_applied, -config.max_offset, config.max_offset),
        outdoor_temp=outdoor_now,
        solar_wm2=solar_wm2,
        wind_ms=wind_ms,
        wind_dir_deg=weather_ctx.wind_dir_deg_avg,
        dt_hours=dt,
    )
    return round(clamp(predicted, 15.0, 26.0), 2)


def evaluate_control(
    *,
    now: datetime,
    indoor_temperature: float,
    config: ControllerConfig,
    state: ControllerState,
    forecast: list[WeatherPoint],
    prices: list[PricePoint],
    measured_outdoor_temp: float | None = None,
    next_heating_start: datetime | None = None,
    current_heating_end: datetime | None = None,
    allow_learning: bool = True,
    indoor_sensor_estimated: bool = False,
    indoor_sensor_offline_minutes: int = 0,
    force_write: bool = False,
) -> ControlDecision:
    """Run one complete control step and update `state` in place."""
    # 1. Elapsed time since last tick (clamped to [0, 2h] to avoid huge integral jumps after downtime)
    if state.last_eval_time is None:
        dt_hours = 0.0
    else:
        dt_hours = clamp((now - state.last_eval_time).total_seconds() / 3600.0, 0.0, 2.0)
    state.last_eval_time = now

    # 2. Electricity spot price summary + schedule-aware smart morning pre-heat
    base_price_ctx = summarize_prices(prices=prices, now=now)
    (
        effective_target,
        preheat_boost,
        morning_avg_price,
        preheat_active,
        preheat_reason,
    ) = _evaluate_morning_preheat(
        now=now,
        indoor_temperature=indoor_temperature,
        config=config,
        prices=prices,
        price_ctx=base_price_ctx,
        next_heating_start=next_heating_start,
    )
    price_ctx = PriceContext(
        current_price_dkk_kwh=base_price_ctx.current_price_dkk_kwh,
        average_price_dkk_kwh=base_price_ctx.average_price_dkk_kwh,
        min_price_dkk_kwh=base_price_ctx.min_price_dkk_kwh,
        max_price_dkk_kwh=base_price_ctx.max_price_dkk_kwh,
        percentile_rank=base_price_ctx.percentile_rank,
        regime=base_price_ctx.regime,
        morning_avg_price_dkk_kwh=morning_avg_price,
        preheat_active=preheat_active,
        preheat_reason=preheat_reason,
        next_heating_start=next_heating_start,
    )

    # 3. Indoor error & deadband (measured against effective_target)
    error = effective_target - indoor_temperature
    effective_error = 0.0 if abs(error) <= config.deadband else (
        error - math.copysign(config.deadband, error)
    )

    p_term = config.kp * effective_error

    # 4. Weather feedforward from DMI (including directional wind exposure)
    raw_weather_ctx = summarize_weather(
        forecast=forecast,
        now=now,
        lookahead_hours=config.lookahead_hours,
        measured_outdoor_temp=measured_outdoor_temp,
        exposed_wind_direction_deg=config.exposed_wind_direction_deg,
        exposed_wind_half_width_deg=config.exposed_wind_half_width_deg,
    )

    # Select active gains (learned if adaptive learning is enabled and populated)
    eff_wind_gain = (
        state.learned_wind_gain
        if config.enable_adaptive_learning and state.learned_wind_gain is not None
        else config.wind_gain
    )
    eff_exposed_mult = (
        state.learned_exposed_wind_multiplier
        if config.enable_adaptive_learning
        and state.learned_exposed_wind_multiplier is not None
        else config.exposed_wind_multiplier
    )
    eff_solar_gain = (
        state.learned_solar_gain
        if config.enable_adaptive_learning and state.learned_solar_gain is not None
        else config.solar_gain
    )

    # 4a. Outdoor temperature trend feedforward
    # Cold front incoming (delta < 0) -> positive preheat; warming (delta > 0) -> negative backoff
    forecast_offset = 0.0
    if raw_weather_ctx.outdoor_temp_delta is not None:
        forecast_offset = clamp(
            -config.forecast_gain * raw_weather_ctx.outdoor_temp_delta,
            -1.5,
            1.5,
        )

    # 4b. Solar gain reduction (only reduces heat when solar radiation exceeds threshold)
    excess_solar = 0.0
    solar_offset = 0.0
    if raw_weather_ctx.solar_wm2_avg is not None:
        excess_solar = max(0.0, raw_weather_ctx.solar_wm2_avg - config.solar_threshold_wm2)
        solar_offset = -clamp(eff_solar_gain * (excess_solar / 500.0), 0.0, 1.5)

    # 4c. Directional wind chill / infiltration boost (scaled by indoor-outdoor temp delta)
    excess_wind = 0.0
    cold_factor = 0.0
    wind_offset = 0.0
    if raw_weather_ctx.wind_ms_avg is not None:
        excess_wind = max(0.0, raw_weather_ctx.wind_ms_avg - config.wind_threshold_ms)
        outdoor_ref = (
            raw_weather_ctx.outdoor_temp_now
            if raw_weather_ctx.outdoor_temp_now is not None
            else 5.0
        )
        cold_factor = clamp((effective_target - outdoor_ref) / 20.0, 0.0, 1.5)
        dir_multiplier = 1.0 + raw_weather_ctx.exposed_wind_factor * max(
            0.0, eff_exposed_mult - 1.0
        )
        wind_offset = clamp(
            eff_wind_gain * dir_multiplier * excess_wind * cold_factor, 0.0, 1.8
        )

    weather_offset = forecast_offset + solar_offset + wind_offset

    # 5. Electricity spot price shifting (DK1/DK2)
    regular_price_offset = _compute_price_offset(
        price_ctx=price_ctx,
        indoor_error=error,
        config=config,
    )
    if preheat_active and preheat_reason == "cheap_preheat":
        price_offset = clamp(
            max(regular_price_offset, preheat_boost),
            -config.price_cut_max,
            config.price_boost_max,
        )
    else:
        price_offset = regular_price_offset

    # Never adapt ML/weather gains or wind up PI integral on synthetic/estimated readings
    effective_allow_learning = allow_learning and not indoor_sensor_estimated

    # 5b. Online adaptive learning from actual house thermal response
    _update_adaptive_weather_gains(
        now=now,
        dt_hours=dt_hours,
        effective_target=effective_target,
        effective_error=effective_error,
        excess_wind=excess_wind,
        cold_factor=cold_factor,
        exposed_factor=raw_weather_ctx.exposed_wind_factor,
        excess_solar=excess_solar,
        wind_offset=wind_offset,
        solar_offset=solar_offset,
        price_offset=price_offset,
        config=config,
        state=state,
        allow_learning=effective_allow_learning,
    )

    # Re-read updated effective gains for transparent telemetry
    final_wind_gain = (
        state.learned_wind_gain
        if config.enable_adaptive_learning and state.learned_wind_gain is not None
        else config.wind_gain
    )
    final_exposed_mult = (
        state.learned_exposed_wind_multiplier
        if config.enable_adaptive_learning
        and state.learned_exposed_wind_multiplier is not None
        else config.exposed_wind_multiplier
    )
    final_solar_gain = (
        state.learned_solar_gain
        if config.enable_adaptive_learning and state.learned_solar_gain is not None
        else config.solar_gain
    )
    weather_ctx = WeatherContext(
        outdoor_temp_now=raw_weather_ctx.outdoor_temp_now,
        outdoor_temp_future=raw_weather_ctx.outdoor_temp_future,
        outdoor_temp_delta=raw_weather_ctx.outdoor_temp_delta,
        solar_wm2_avg=raw_weather_ctx.solar_wm2_avg,
        wind_ms_avg=raw_weather_ctx.wind_ms_avg,
        wind_dir_deg_avg=raw_weather_ctx.wind_dir_deg_avg,
        wind_dir_cardinal=raw_weather_ctx.wind_dir_cardinal,
        exposed_wind_factor=raw_weather_ctx.exposed_wind_factor,
        effective_wind_gain=round(final_wind_gain, 4),
        effective_exposed_wind_multiplier=round(final_exposed_mult, 3),
        effective_solar_gain=round(final_solar_gain, 3),
        exposed_wind_samples=state.exposed_wind_samples,
        baseline_wind_samples=state.baseline_wind_samples,
        solar_samples=state.solar_samples,
        forecast_hours_available=raw_weather_ctx.forecast_hours_available,
    )

    # 6. Integral update with conditional anti-windup and faster opposing-sign unwind
    # Unwind 2x faster when error opposes stored integral to prevent post-storm/solar overshoot
    unwind_multiplier = 2.0 if (state.integral * effective_error) < 0 else 1.0
    tentative_i = clamp(
        state.integral + config.ki * unwind_multiplier * effective_error * dt_hours,
        -config.integral_limit,
        config.integral_limit,
    )
    tentative_total = p_term + tentative_i + weather_offset + price_offset
    saturated_high = tentative_total > config.max_offset and effective_error > 0
    saturated_low = tentative_total < -config.max_offset and effective_error < 0
    price_opposing = (price_offset < -0.2 and effective_error > 0) or (
        price_offset > 0.2 and effective_error < 0
    )

    if (
        not indoor_sensor_estimated
        and not saturated_high
        and not saturated_low
        and not price_opposing
    ):
        state.integral = tentative_i

    i_term = state.integral
    pi_offset = p_term + i_term

    # 7. Combine classical offset with local ML (RLS) + 24h Bellman MPC optimizer
    classical_offset = pi_offset + weather_offset + price_offset

    # Ensure ThermalModelRLS is initialized with this house's directional wind prior
    if not isinstance(state.thermal_model, ThermalModelRLS):
        prior = default_prior_theta(
            exposed_dir_deg=config.exposed_wind_direction_deg,
            exposed_half_width_deg=config.exposed_wind_half_width_deg,
            exposed_multiplier=config.exposed_wind_multiplier,
        )
        state.thermal_model = ThermalModelRLS(theta=list(prior), prior=list(prior))

    model: ThermalModelRLS = state.thermal_model

    # 7a. Online RLS training step using previous tick's (state, action, weather) -> observed dT/dt
    if (
        effective_allow_learning
        and config.enable_adaptive_learning
        and state.prev_indoor_temp is not None
        and state.prev_features is not None
        and dt_hours >= 0.15
    ):
        observed_rate = (indoor_temperature - state.prev_indoor_temp) / dt_hours
        model.update(
            features=state.prev_features,
            observed_rate_c_per_h=observed_rate,
            dt_hours=dt_hours,
            wind_ms=state.prev_wind_ms,
            wind_dir_deg=state.prev_wind_dir_deg,
        )

    # Compute last applied control shift u for MPC smoothness & next RLS update
    if state.last_written_setpoint is not None:
        if config.control_mode == CONTROL_MODE_HEATING_CURVE:
            last_u = (
                state.last_written_setpoint - config.base_heating_curve
            ) / max(0.01, config.curve_per_degree)
        else:
            last_u = state.last_written_setpoint - effective_target
    else:
        last_u = clamp(classical_offset, -config.max_offset, config.max_offset)

    # 7b. Run 24-hour Bellman DP MPC optimizer
    mpc_plan = solve_mpc_24h(
        now=now,
        indoor_temperature=indoor_temperature,
        model=model,
        forecast=forecast,
        prices=prices,
        current_target=config.target_temperature,
        day_target=config.day_target_temperature,
        max_offset=config.max_offset,
        price_boost_max=config.price_boost_max,
        comfort_band=config.comfort_band,
        enable_price_optimization=config.enable_price_optimization,
        next_heating_start=next_heating_start,
        current_heating_end=current_heating_end,
        last_u=clamp(last_u, -config.max_offset, config.max_offset),
        horizon=24,
    )

    # Smooth confidence-weighted blending (max 80% MPC + 20% PI safety trim)
    mpc_weight = (
        round(0.80 * mpc_plan.model_confidence, 3) if config.enable_ml_mpc else 0.0
    )
    raw_offset = (1.0 - mpc_weight) * classical_offset + mpc_weight * mpc_plan.optimal_offset
    total_offset = clamp(raw_offset, -config.max_offset, config.max_offset)

    mpc_ctx = MpcContext(
        enabled=config.enable_ml_mpc,
        optimal_offset=mpc_plan.optimal_offset,
        blend_weight=mpc_weight,
        model_confidence=mpc_plan.model_confidence,
        samples=mpc_plan.samples,
        prediction_rmse_c=mpc_plan.prediction_rmse_c,
        predicted_indoor_1h=mpc_plan.predicted_indoor_1h,
        predicted_indoor_6h=mpc_plan.predicted_indoor_6h,
        planned_offsets_6h=mpc_plan.planned_offsets_6h,
        estimated_cost_savings_pct=mpc_plan.estimated_cost_savings_pct,
        learned_bias=round(model.theta[0], 4),
        learned_heat_gain=round(model.theta[1], 4),
        learned_envelope_loss=round(model.theta[2], 4),
        learned_solar_gain=round(model.theta[3], 4),
        wind_chill_map=mpc_plan.wind_chill_map,
        wind_dir_samples=mpc_plan.wind_dir_samples,
    )

    # 8. Map offset to Vaillant target entity value
    if config.control_mode == CONTROL_MODE_HEATING_CURVE:
        raw_setpoint = config.base_heating_curve + total_offset * config.curve_per_degree
    else:
        raw_setpoint = effective_target + total_offset

    clamped_setpoint = clamp(raw_setpoint, config.min_setpoint, config.max_setpoint)
    recommended_setpoint = quantize(clamped_setpoint, config.setpoint_step)

    # 9. Decide whether to write to Vaillant (cloud quota & anti-short-cycling protection)
    should_write = False
    write_reason = "unchanged"

    if state.last_written_setpoint is None:
        should_write = True
        write_reason = "initial_sync"
    elif force_write:
        should_write = True
        write_reason = "forced"
    else:
        diff = abs(recommended_setpoint - state.last_written_setpoint)
        step_threshold = max(config.setpoint_step * 0.9, 1e-4)
        elapsed_since_write = (
            (now - state.last_write_time).total_seconds() / 60.0
            if state.last_write_time is not None
            else float("inf")
        )
        # Allow emergency comfort override if indoor temp is far outside comfort band
        comfort_breach = abs(error) >= max(config.comfort_band * 1.5, 1.2)

        if diff < step_threshold:
            should_write = False
            write_reason = "unchanged"
        elif elapsed_since_write >= config.min_write_interval_minutes:
            should_write = True
            write_reason = "setpoint_changed"
        elif comfort_breach and elapsed_since_write >= 10.0:
            should_write = True
            write_reason = "comfort_override"
        else:
            should_write = False
            write_reason = "rate_limited"

    # Snapshot current features for the next tick's RLS thermal model update
    # (clear snapshot when indoor reading is estimated so RLS never trains on synthetic transitions)
    if indoor_sensor_estimated:
        state.prev_indoor_temp = None
        state.prev_features = None
    else:
        active_setpoint = (
            recommended_setpoint
            if (should_write and allow_learning) or state.last_written_setpoint is None
            else state.last_written_setpoint
        )
        if config.control_mode == CONTROL_MODE_HEATING_CURVE:
            u_for_next = (active_setpoint - config.base_heating_curve) / max(
                0.01, config.curve_per_degree
            )
        else:
            u_for_next = active_setpoint - effective_target

        cur_outdoor = (
            weather_ctx.outdoor_temp_now
            if weather_ctx.outdoor_temp_now is not None
            else 5.0
        )
        cur_wind = weather_ctx.wind_ms_avg if weather_ctx.wind_ms_avg is not None else 0.0
        cur_solar = weather_ctx.solar_wm2_avg if weather_ctx.solar_wm2_avg is not None else 0.0
        state.prev_indoor_temp = indoor_temperature
        state.prev_wind_ms = cur_wind
        state.prev_wind_dir_deg = weather_ctx.wind_dir_deg_avg
        state.prev_features = build_feature_vector(
            control_u=u_for_next,
            indoor_temp=indoor_temperature,
            outdoor_temp=cur_outdoor,
            solar_wm2=cur_solar,
            wind_ms=cur_wind,
            wind_dir_deg=weather_ctx.wind_dir_deg_avg,
        )

    return ControlDecision(
        timestamp=now,
        indoor_temperature=round(indoor_temperature, 2),
        target_temperature=round(effective_target, 2),
        base_target_temperature=round(config.target_temperature, 2),
        raw_offset=round(raw_offset, 3),
        total_offset=round(total_offset, 3),
        pi_offset=round(pi_offset, 3),
        p_term=round(p_term, 3),
        i_term=round(i_term, 3),
        forecast_offset=round(forecast_offset, 3),
        solar_offset=round(solar_offset, 3),
        wind_offset=round(wind_offset, 3),
        weather_offset=round(weather_offset, 3),
        price_offset=round(price_offset, 3),
        recommended_setpoint=recommended_setpoint,
        should_write=should_write,
        write_reason=write_reason,
        weather=weather_ctx,
        price=price_ctx,
        mpc=mpc_ctx,
        indoor_sensor_estimated=indoor_sensor_estimated,
        indoor_sensor_offline_minutes=indoor_sensor_offline_minutes,
    )
