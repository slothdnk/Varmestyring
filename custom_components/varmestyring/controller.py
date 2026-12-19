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
from .models import (
    ControlDecision,
    ControllerConfig,
    ControllerState,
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


def summarize_weather(
    forecast: list[WeatherPoint],
    now: datetime,
    lookahead_hours: float,
    measured_outdoor_temp: float | None = None,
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
        return WeatherContext(
            outdoor_temp_now=outdoor_now,
            outdoor_temp_future=outdoor_now,
            outdoor_temp_delta=0.0,
            solar_wm2_avg=nearest_now.solar_radiation_wm2,
            wind_ms_avg=nearest_now.wind_speed_ms,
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

    # 4. Weather feedforward from DMI
    weather_ctx = summarize_weather(
        forecast=forecast,
        now=now,
        lookahead_hours=config.lookahead_hours,
        measured_outdoor_temp=measured_outdoor_temp,
    )

    # 4a. Outdoor temperature trend feedforward
    # Cold front incoming (delta < 0) -> positive preheat; warming (delta > 0) -> negative backoff
    forecast_offset = 0.0
    if weather_ctx.outdoor_temp_delta is not None:
        forecast_offset = clamp(
            -config.forecast_gain * weather_ctx.outdoor_temp_delta,
            -1.5,
            1.5,
        )

    # 4b. Solar gain reduction (only reduces heat when solar radiation exceeds threshold)
    solar_offset = 0.0
    if weather_ctx.solar_wm2_avg is not None:
        excess_solar = max(0.0, weather_ctx.solar_wm2_avg - config.solar_threshold_wm2)
        solar_offset = -clamp(config.solar_gain * (excess_solar / 500.0), 0.0, 1.5)

    # 4c. Wind chill / infiltration boost (scaled by indoor-outdoor temp delta)
    wind_offset = 0.0
    if weather_ctx.wind_ms_avg is not None:
        excess_wind = max(0.0, weather_ctx.wind_ms_avg - config.wind_threshold_ms)
        outdoor_ref = (
            weather_ctx.outdoor_temp_now
            if weather_ctx.outdoor_temp_now is not None
            else 5.0
        )
        cold_factor = clamp((effective_target - outdoor_ref) / 20.0, 0.0, 1.5)
        wind_offset = clamp(config.wind_gain * excess_wind * cold_factor, 0.0, 1.2)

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

    if not saturated_high and not saturated_low and not price_opposing:
        state.integral = tentative_i

    i_term = state.integral
    pi_offset = p_term + i_term

    # 7. Combine and clamp total offset
    raw_offset = pi_offset + weather_offset + price_offset
    total_offset = clamp(raw_offset, -config.max_offset, config.max_offset)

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
    )
