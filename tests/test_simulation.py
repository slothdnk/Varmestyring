"""48-hour closed-loop thermal simulation of a Danish mixed-emitter house.

Models a 2-node thermal system (air + underfloor slab) heated by a weather-compensated
Vaillant heat pump during:
- A sharp cold front (+6°C -> -6°C)
- Strong coastal wind (up to 13 m/s)
- A bright winter afternoon (450 W/m² solar gain)
- Realistic DK1 electricity spot price spikes (17:00-20:00 peak)

Verifies that Varmestyring keeps indoor temperature tighter around 21.0°C than a fixed
Vaillant setpoint while keeping cloud API writes well within quota.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math

from custom_components.varmestyring.controller import evaluate_control
from custom_components.varmestyring.models import (
    ControllerConfig,
    ControllerState,
    PricePoint,
    WeatherPoint,
)


def _generate_48h_scenario(start: datetime) -> tuple[list[WeatherPoint], list[PricePoint]]:
    weather: list[WeatherPoint] = []
    prices: list[PricePoint] = []
    for h in range(60):
        ts = start + timedelta(hours=h)
        hour_of_day = ts.hour
        # Sharp cold front drops temp from +6°C to -6°C between hour 10 and hour 24
        if h < 10:
            t_out = 6.0
        elif h < 24:
            t_out = 6.0 - (h - 10) * (12.0 / 14.0)
        else:
            t_out = -6.0 + 2.0 * math.sin((h - 24) * math.pi / 12.0)

        # Coastal wind picks up with the cold front
        wind = 12.5 if 12 <= h <= 30 else 3.0

        # Sunny winter day around midday on day 2
        solar = 0.0
        if 24 <= h <= 48 and 10 <= hour_of_day <= 14:
            solar = 450.0 * math.sin((hour_of_day - 9) * math.pi / 6.0)

        weather.append(
            WeatherPoint(
                timestamp=ts,
                temperature_c=round(t_out, 2),
                wind_speed_ms=wind,
                solar_radiation_wm2=round(solar, 1),
            )
        )

        # DK1-like price pattern: cheap 01-05, expensive 17-20
        if 1 <= hour_of_day <= 5:
            dkk = 0.35
        elif 17 <= hour_of_day <= 20:
            dkk = 2.80
        else:
            dkk = 1.10
        prices.append(PricePoint(timestamp=ts, price_dkk_kwh=dkk))

    return weather, prices


def _simulate_house(use_varmestyring: bool) -> tuple[list[float], int]:
    start = datetime(2026, 12, 18, 0, 0, tzinfo=timezone.utc)
    weather, prices = _generate_48h_scenario(start)
    weather_by_hour = {w.timestamp: w for w in weather}

    cfg = ControllerConfig(
        target_temperature=21.0,
        lookahead_hours=5.0,
        min_write_interval_minutes=30,
        enable_price_optimization=True,
    )
    state = ControllerState()

    # 2-node thermal state starting near steady-state equilibrium (slab warmer than air)
    t_air = 21.0
    t_slab = 25.0
    vaillant_setpoint = 21.0
    writes = 0
    air_history: list[float] = []

    dt_h = 0.25  # 15-minute simulation steps over 48 hours (192 steps)
    for step in range(48 * 4):
        now = start + timedelta(minutes=step * 15)
        w = weather_by_hour[now.replace(minute=0)]

        if use_varmestyring:
            dec = evaluate_control(
                now=now,
                indoor_temperature=t_air,
                config=cfg,
                state=state,
                forecast=weather,
                prices=prices,
                measured_outdoor_temp=w.temperature_c,
            )
            if dec.should_write:
                vaillant_setpoint = dec.recommended_setpoint
                state.last_written_setpoint = vaillant_setpoint
                state.last_write_time = now
                writes += 1

        # Heat pump with weather compensation delivers base heat proportional to (setpoint - t_out)
        # plus slight steady-state curve mismatch (base curve slightly under-delivers in wind/cold)
        hp_output = max(0.0, 0.145 * (vaillant_setpoint - w.temperature_c) + 0.45 * (vaillant_setpoint - 21.0))

        # Split heat between underfloor slab (65%, slow) and radiators/air (35%, fast)
        q_slab = 0.65 * hp_output
        q_rad = 0.35 * hp_output

        # Building heat loss increases with outdoor cold and wind infiltration
        wind_factor = 1.0 + 0.025 * max(0.0, (w.wind_speed_ms or 0.0) - 3.0)
        q_loss = 0.145 * (t_air - w.temperature_c) * wind_factor

        # Solar gain through windows heats indoor air
        q_solar = 0.0022 * (w.solar_radiation_wm2 or 0.0)

        # Thermal exchange between slab and air
        q_slab_to_air = 0.35 * (t_slab - t_air)

        # Update thermal nodes (slab has ~5x larger thermal capacity than air/radiators)
        t_slab += dt_h * (q_slab - q_slab_to_air) / 1.8
        t_air += dt_h * (q_rad + q_slab_to_air + q_solar - q_loss) / 0.45

        air_history.append(t_air)

    return air_history, writes


def test_varmestyring_stabilizes_temperature_in_48h_simulation() -> None:
    baseline_temps, _ = _simulate_house(use_varmestyring=False)
    controlled_temps, writes = _simulate_house(use_varmestyring=True)

    baseline_mae = sum(abs(t - 21.0) for t in baseline_temps) / len(baseline_temps)
    controlled_mae = sum(abs(t - 21.0) for t in controlled_temps) / len(controlled_temps)

    baseline_max_dev = max(abs(t - 21.0) for t in baseline_temps)
    controlled_max_dev = max(abs(t - 21.0) for t in controlled_temps)

    # Varmestyring must substantially reduce temperature drift compared to fixed setpoint
    assert controlled_mae < baseline_mae * 0.5
    assert controlled_mae < 0.6
    assert controlled_max_dev < baseline_max_dev * 0.5
    assert min(controlled_temps) > 20.0

    # Cloud quota safety: well below 2 writes/hour across 48 hours
    assert 1 <= writes <= 48
