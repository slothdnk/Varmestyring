"""Unit tests for the Varmestyring predictive + PI heating controller."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from custom_components.varmestyring.const import CONTROL_MODE_HEATING_CURVE
from custom_components.varmestyring.controller import (
    aggregate_indoor_temperatures,
    evaluate_control,
    quantize,
)
from custom_components.varmestyring.models import (
    ControllerConfig,
    ControllerState,
    PricePoint,
    WeatherPoint,
)

BASE_TIME = datetime(2026, 12, 18, 12, 0, tzinfo=timezone.utc)


def _make_flat_forecast(
    start: datetime,
    hours: int = 12,
    temp_c: float = 2.0,
    wind_ms: float = 2.0,
    solar_wm2: float = 0.0,
) -> list[WeatherPoint]:
    return [
        WeatherPoint(
            timestamp=start + timedelta(hours=h),
            temperature_c=temp_c,
            wind_speed_ms=wind_ms,
            solar_radiation_wm2=solar_wm2,
        )
        for h in range(hours)
    ]


def _make_price_curve(start: datetime, current_dkk: float, other_dkk: float) -> list[PricePoint]:
    points = []
    for h in range(-6, 18):
        price = current_dkk if h == 0 else other_dkk + (h % 3) * 0.05
        points.append(PricePoint(timestamp=start + timedelta(hours=h), price_dkk_kwh=price))
    return points


def test_indoor_temperature_aggregation_rejects_outlier() -> None:
    # 3 sensors where one is near an open window (12°C)
    agg = aggregate_indoor_temperatures([21.1, 20.9, 12.0])
    assert agg == pytest.approx(21.0, abs=0.05)

    # 2 sensors averaged directly
    assert aggregate_indoor_temperatures([20.6, 21.4]) == pytest.approx(21.0)
    assert aggregate_indoor_temperatures([]) is None


def test_deadband_suppresses_small_noise() -> None:
    cfg = ControllerConfig(target_temperature=21.0, deadband=0.15, enable_price_optimization=False)
    state = ControllerState()
    decision = evaluate_control(
        now=BASE_TIME,
        indoor_temperature=20.9,  # error = +0.10 <= 0.15 deadband
        config=cfg,
        state=state,
        forecast=_make_flat_forecast(BASE_TIME),
        prices=[],
    )
    assert decision.pi_offset == 0.0
    assert decision.recommended_setpoint == 21.0


def test_cold_front_triggers_proactive_preheat() -> None:
    cfg = ControllerConfig(target_temperature=21.0, lookahead_hours=5.0, enable_price_optimization=False)
    state = ControllerState()

    # Temperature drops from +4°C now down to -4°C over next 8 hours
    forecast = [
        WeatherPoint(
            timestamp=BASE_TIME + timedelta(hours=h),
            temperature_c=4.0 - h * 1.0,
            wind_speed_ms=2.0,
            solar_radiation_wm2=0.0,
        )
        for h in range(12)
    ]

    decision = evaluate_control(
        now=BASE_TIME,
        indoor_temperature=21.0,
        config=cfg,
        state=state,
        forecast=forecast,
        prices=[],
    )
    assert decision.weather.outdoor_temp_delta < -4.0
    assert decision.forecast_offset > 0.8
    assert decision.recommended_setpoint >= 22.0


def test_sunny_forecast_reduces_heating() -> None:
    cfg = ControllerConfig(target_temperature=21.0, enable_price_optimization=False)
    state = ControllerState()

    forecast = _make_flat_forecast(BASE_TIME, temp_c=5.0, wind_ms=2.0, solar_wm2=550.0)
    decision = evaluate_control(
        now=BASE_TIME,
        indoor_temperature=21.0,
        config=cfg,
        state=state,
        forecast=forecast,
        prices=[],
    )
    assert decision.solar_offset < -0.5
    assert decision.recommended_setpoint <= 20.5


def test_strong_cold_wind_boosts_heating() -> None:
    cfg = ControllerConfig(target_temperature=21.0, enable_price_optimization=False)
    state = ControllerState()

    forecast = _make_flat_forecast(BASE_TIME, temp_c=-2.0, wind_ms=14.0, solar_wm2=0.0)
    decision = evaluate_control(
        now=BASE_TIME,
        indoor_temperature=21.0,
        config=cfg,
        state=state,
        forecast=forecast,
        prices=[],
    )
    assert decision.wind_offset > 0.8
    assert decision.recommended_setpoint >= 22.0


def test_spot_price_shifting_and_comfort_guardrails() -> None:
    cfg = ControllerConfig(
        target_temperature=21.0,
        comfort_band=0.8,
        enable_price_optimization=True,
    )

    # 1. Expensive hour while house is comfortably at target -> coasts down
    expensive_prices = _make_price_curve(BASE_TIME, current_dkk=3.20, other_dkk=0.80)
    dec_exp = evaluate_control(
        now=BASE_TIME,
        indoor_temperature=21.0,
        config=cfg,
        state=ControllerState(),
        forecast=_make_flat_forecast(BASE_TIME),
        prices=expensive_prices,
    )
    assert dec_exp.price.regime == "expensive"
    assert dec_exp.price_offset < -0.5

    # 2. Expensive hour while house is already cold (below comfort band) -> price cut disabled!
    dec_cold = evaluate_control(
        now=BASE_TIME,
        indoor_temperature=20.0,  # 1.0°C below target > 0.8°C comfort band
        config=cfg,
        state=ControllerState(),
        forecast=_make_flat_forecast(BASE_TIME),
        prices=expensive_prices,
    )
    assert dec_cold.price_offset == 0.0
    assert dec_cold.recommended_setpoint > 21.0

    # 3. Cheap hour while house is at target -> preheats gently
    cheap_prices = _make_price_curve(BASE_TIME, current_dkk=0.15, other_dkk=1.50)
    dec_cheap = evaluate_control(
        now=BASE_TIME,
        indoor_temperature=21.0,
        config=cfg,
        state=ControllerState(),
        forecast=_make_flat_forecast(BASE_TIME),
        prices=cheap_prices,
    )
    assert dec_cheap.price.regime == "cheap"
    assert dec_cheap.price_offset > 0.4


def test_rate_limiting_protects_vaillant_cloud_quota() -> None:
    cfg = ControllerConfig(
        target_temperature=21.0,
        min_write_interval_minutes=30,
        enable_price_optimization=False,
    )
    state = ControllerState()
    forecast = _make_flat_forecast(BASE_TIME)

    # Initial tick -> writes
    d1 = evaluate_control(
        now=BASE_TIME,
        indoor_temperature=21.0,
        config=cfg,
        state=state,
        forecast=forecast,
        prices=[],
    )
    assert d1.should_write is True
    assert d1.write_reason == "initial_sync"
    state.last_written_setpoint = d1.recommended_setpoint
    state.last_write_time = BASE_TIME

    # 15 minutes later with moderate drop -> rate limited
    d2 = evaluate_control(
        now=BASE_TIME + timedelta(minutes=15),
        indoor_temperature=20.3,
        config=cfg,
        state=state,
        forecast=forecast,
        prices=[],
    )
    assert d2.recommended_setpoint > d1.recommended_setpoint
    assert d2.should_write is False
    assert d2.write_reason == "rate_limited"

    # 30 minutes later -> allowed to write
    d3 = evaluate_control(
        now=BASE_TIME + timedelta(minutes=30),
        indoor_temperature=20.3,
        config=cfg,
        state=state,
        forecast=forecast,
        prices=[],
    )
    assert d3.should_write is True
    assert d3.write_reason == "setpoint_changed"


def test_heating_curve_control_mode() -> None:
    cfg = ControllerConfig(
        control_mode=CONTROL_MODE_HEATING_CURVE,
        target_temperature=21.0,
        base_heating_curve=0.50,
        min_setpoint=0.15,
        max_setpoint=1.20,
        setpoint_step=0.05,
        curve_per_degree=0.10,
        enable_price_optimization=False,
    )
    state = ControllerState()
    decision = evaluate_control(
        now=BASE_TIME,
        indoor_temperature=19.5,  # 1.5°C cold -> positive offset
        config=cfg,
        state=state,
        forecast=_make_flat_forecast(BASE_TIME),
        prices=[],
    )
    assert decision.recommended_setpoint > 0.50
    assert quantize(decision.recommended_setpoint, 0.05) == decision.recommended_setpoint


def _make_morning_spike_prices(wake_time: datetime, predawn_dkk: float, morning_dkk: float) -> list[PricePoint]:
    points: list[PricePoint] = []
    for h in range(-10, 14):
        ts = wake_time + timedelta(hours=h)
        if -4 <= h < 0:
            price = predawn_dkk + (0.05 if h == -4 else 0.0)
        elif 0 <= h < 3:
            price = morning_dkk
        else:
            price = 1.00
        points.append(PricePoint(timestamp=ts, price_dkk_kwh=price))
    return points


def test_smart_morning_preheat_triggers_during_cheap_predawn_hours() -> None:
    wake_time = datetime(2026, 12, 20, 7, 0, tzinfo=timezone.utc)
    now = wake_time - timedelta(hours=3)  # 04:00 (3h before wake-up)

    cfg = ControllerConfig(
        control_mode=CONTROL_MODE_HEATING_CURVE,
        target_temperature=19.0,  # night setback active!
        day_target_temperature=22.0,
        preheat_max_hours=4.0,
        base_heating_curve=1.1,
        min_setpoint=0.7,
        max_setpoint=1.5,
        setpoint_step=0.05,
        price_boost_max=1.5,
        enable_price_optimization=True,
    )
    prices = _make_morning_spike_prices(wake_time, predawn_dkk=0.35, morning_dkk=2.40)

    decision = evaluate_control(
        now=now,
        indoor_temperature=20.4,  # above 19°C setback, below 22°C day target
        config=cfg,
        state=ControllerState(),
        forecast=_make_flat_forecast(now),
        prices=prices,
        next_heating_start=wake_time,
    )

    assert decision.price.preheat_active is True
    assert decision.price.preheat_reason == "cheap_preheat"
    assert decision.base_target_temperature == 19.0
    assert decision.target_temperature == 22.0
    assert decision.price.morning_avg_price_dkk_kwh == pytest.approx(2.40, abs=0.01)
    assert decision.price_offset > 1.0
    assert decision.recommended_setpoint > 1.1


def test_smart_morning_preheat_waits_outside_lead_window() -> None:
    wake_time = datetime(2026, 12, 20, 7, 0, tzinfo=timezone.utc)
    now = wake_time - timedelta(hours=6)  # 01:00 (outside 4h preheat window)

    cfg = ControllerConfig(
        target_temperature=19.0,
        day_target_temperature=22.0,
        preheat_max_hours=4.0,
        price_boost_max=1.5,
        enable_price_optimization=True,
    )
    prices = _make_morning_spike_prices(wake_time, predawn_dkk=0.35, morning_dkk=2.40)

    decision = evaluate_control(
        now=now,
        indoor_temperature=20.5,
        config=cfg,
        state=ControllerState(),
        forecast=_make_flat_forecast(now),
        prices=prices,
        next_heating_start=wake_time,
    )

    assert decision.price.preheat_active is False
    assert decision.price.preheat_reason == "outside_window"
    assert decision.target_temperature == 19.0


def test_smart_morning_preheat_skips_when_predawn_is_more_expensive() -> None:
    wake_time = datetime(2026, 12, 20, 7, 0, tzinfo=timezone.utc)
    now = wake_time - timedelta(hours=2)  # 05:00

    cfg = ControllerConfig(
        target_temperature=19.0,
        day_target_temperature=22.0,
        preheat_max_hours=4.0,
        price_boost_max=1.5,
        enable_price_optimization=True,
    )
    # Pre-dawn is EXPENSIVE (2.00) and morning is CHEAP (0.40) -> do NOT pre-heat early!
    prices = _make_morning_spike_prices(wake_time, predawn_dkk=2.00, morning_dkk=0.40)

    decision = evaluate_control(
        now=now,
        indoor_temperature=20.2,
        config=cfg,
        state=ControllerState(),
        forecast=_make_flat_forecast(now),
        prices=prices,
        next_heating_start=wake_time,
    )

    assert decision.price.preheat_active is False
    assert decision.target_temperature == 19.0


def test_smart_morning_preheat_thermal_ramp_on_flat_prices() -> None:
    wake_time = datetime(2026, 12, 20, 7, 0, tzinfo=timezone.utc)
    now = wake_time - timedelta(hours=1)  # 06:00 (1h before wake-up)

    cfg = ControllerConfig(
        target_temperature=19.0,
        day_target_temperature=22.0,
        preheat_max_hours=4.0,
        enable_price_optimization=True,
    )
    prices = _make_morning_spike_prices(wake_time, predawn_dkk=1.00, morning_dkk=1.00)

    decision = evaluate_control(
        now=now,
        indoor_temperature=19.8,  # 2.2°C below 22°C day target -> needs warm-up
        config=cfg,
        state=ControllerState(),
        forecast=_make_flat_forecast(now),
        prices=prices,
        next_heating_start=wake_time,
    )

    assert decision.price.preheat_active is True
    assert decision.price.preheat_reason == "thermal_ramp"
    assert decision.target_temperature > 20.5


def test_smart_morning_preheat_respects_day_comfort_guardrail() -> None:
    wake_time = datetime(2026, 12, 20, 7, 0, tzinfo=timezone.utc)
    now = wake_time - timedelta(hours=2)

    cfg = ControllerConfig(
        target_temperature=19.0,
        day_target_temperature=22.0,
        preheat_max_hours=4.0,
        comfort_band=0.8,
        price_boost_max=1.5,
        enable_price_optimization=True,
    )
    prices = _make_morning_spike_prices(wake_time, predawn_dkk=0.30, morning_dkk=2.50)

    decision = evaluate_control(
        now=now,
        indoor_temperature=22.9,  # already > 22.0 + 0.8 comfort band!
        config=cfg,
        state=ControllerState(),
        forecast=_make_flat_forecast(now),
        prices=prices,
        next_heating_start=wake_time,
    )

    assert decision.price.preheat_active is True
    assert decision.price_offset == 0.0


def _make_directional_wind_forecast(
    start: datetime,
    *,
    temp_c: float,
    wind_ms: float,
    wind_dir_deg: float,
    hours: int = 12,
) -> list[WeatherPoint]:
    return [
        WeatherPoint(
            timestamp=start + timedelta(hours=h),
            temperature_c=temp_c,
            wind_speed_ms=wind_ms,
            wind_direction_deg=wind_dir_deg,
            solar_radiation_wm2=0.0,
        )
        for h in range(hours)
    ]


def test_south_wind_exposure_amplifies_wind_compensation() -> None:
    cfg = ControllerConfig(
        target_temperature=22.0,
        wind_gain=0.10,
        exposed_wind_direction_deg=180.0,
        exposed_wind_half_width_deg=45.0,
        exposed_wind_multiplier=1.6,
        enable_price_optimization=False,
    )

    south_dec = evaluate_control(
        now=BASE_TIME,
        indoor_temperature=22.0,
        config=cfg,
        state=ControllerState(),
        forecast=_make_directional_wind_forecast(
            BASE_TIME, temp_c=2.0, wind_ms=10.0, wind_dir_deg=180.0
        ),
        prices=[],
    )
    north_dec = evaluate_control(
        now=BASE_TIME,
        indoor_temperature=22.0,
        config=cfg,
        state=ControllerState(),
        forecast=_make_directional_wind_forecast(
            BASE_TIME, temp_c=2.0, wind_ms=10.0, wind_dir_deg=0.0
        ),
        prices=[],
    )
    se_dec = evaluate_control(
        now=BASE_TIME,
        indoor_temperature=22.0,
        config=cfg,
        state=ControllerState(),
        forecast=_make_directional_wind_forecast(
            BASE_TIME, temp_c=2.0, wind_ms=10.0, wind_dir_deg=135.0
        ),
        prices=[],
    )

    assert south_dec.weather.wind_dir_cardinal == "S"
    assert south_dec.weather.exposed_wind_factor == pytest.approx(1.0)
    assert north_dec.weather.wind_dir_cardinal == "N"
    assert north_dec.weather.exposed_wind_factor == pytest.approx(0.0)
    assert south_dec.wind_offset == pytest.approx(north_dec.wind_offset * 1.6, abs=0.02)
    assert se_dec.weather.exposed_wind_factor > 0.6
    assert se_dec.wind_offset > north_dec.wind_offset


def test_adaptive_learner_tunes_south_wind_multiplier_from_actual_data() -> None:
    cfg = ControllerConfig(
        target_temperature=22.0,
        wind_gain=0.10,
        exposed_wind_direction_deg=180.0,
        exposed_wind_half_width_deg=45.0,
        exposed_wind_multiplier=1.6,
        enable_adaptive_learning=True,
        enable_price_optimization=False,
    )
    state = ControllerState()
    forecast = _make_directional_wind_forecast(
        BASE_TIME, temp_c=2.0, wind_ms=11.0, wind_dir_deg=185.0, hours=24
    )

    # First 1.5 hours (6 ticks of 15 min) wait for steady-target settling
    for step in range(6):
        now = BASE_TIME + timedelta(minutes=step * 15)
        evaluate_control(
            now=now,
            indoor_temperature=21.2,  # house still cooling under southerly gale
            config=cfg,
            state=state,
            forecast=forecast,
            prices=[],
            allow_learning=True,
        )
    assert state.exposed_wind_samples == 0

    # Next 4 hours (16 ticks) of steady target under southerly gale -> multiplier adapts upward
    last_dec = None
    for step in range(6, 22):
        now = BASE_TIME + timedelta(minutes=step * 15)
        last_dec = evaluate_control(
            now=now,
            indoor_temperature=21.2,
            config=cfg,
            state=state,
            forecast=forecast,
            prices=[],
            allow_learning=True,
        )

    assert state.exposed_wind_samples == 16
    assert state.learned_exposed_wind_multiplier is not None
    assert state.learned_exposed_wind_multiplier > 1.75
    assert last_dec is not None
    assert last_dec.weather.effective_exposed_wind_multiplier > 1.75

    # Now if the house runs too warm under southerly wind, multiplier dials back down
    peak_mult = state.learned_exposed_wind_multiplier
    for step in range(22, 34):
        now = BASE_TIME + timedelta(minutes=step * 15)
        evaluate_control(
            now=now,
            indoor_temperature=22.8,  # overheating -> overcompensating!
            config=cfg,
            state=state,
            forecast=forecast,
            prices=[],
            allow_learning=True,
        )
    assert state.learned_exposed_wind_multiplier < peak_mult


def test_adaptive_learner_skips_when_dry_run_or_after_setback_change() -> None:
    cfg = ControllerConfig(
        target_temperature=22.0,
        enable_adaptive_learning=True,
        enable_price_optimization=False,
    )
    state = ControllerState()
    forecast = _make_directional_wind_forecast(
        BASE_TIME, temp_c=1.0, wind_ms=11.0, wind_dir_deg=180.0, hours=24
    )

    for step in range(16):
        now = BASE_TIME + timedelta(minutes=step * 15)
        evaluate_control(
            now=now,
            indoor_temperature=21.0,
            config=cfg,
            state=state,
            forecast=forecast,
            prices=[],
            allow_learning=False,  # dry run -> must not mutate learned parameters
        )
    assert state.exposed_wind_samples == 0
    assert state.learned_exposed_wind_multiplier is None
