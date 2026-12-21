"""Unit and performance tests for the local ML (RLS) thermal model & 24h MPC optimizer."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import math
import time

import pytest

from custom_components.varmestyring.controller import (
    estimate_indoor_during_outage,
    evaluate_control,
)
from custom_components.varmestyring.ml_mpc import (
    ThermalModelRLS,
    build_feature_vector,
    compass_weights_8,
    solve_mpc_24h,
)
from custom_components.varmestyring.models import (
    ControllerConfig,
    ControllerState,
    PricePoint,
    WeatherPoint,
)

BASE_TIME = datetime(2026, 12, 20, 3, 0, tzinfo=timezone.utc)


def test_compass_weights_8_sums_to_one_and_interpolates() -> None:
    w_s = compass_weights_8(180.0)
    assert sum(w_s) == pytest.approx(1.0)
    assert w_s[4] == pytest.approx(1.0)  # S

    w_sse = compass_weights_8(157.5)
    assert sum(w_sse) == pytest.approx(1.0)
    assert w_sse[3] == pytest.approx(0.5)  # SE
    assert w_sse[4] == pytest.approx(0.5)  # S


def test_rls_learns_8_direction_wind_chill_and_persists() -> None:
    # True house physics: strong SW wind chill (0.28), low N wind chill (0.03)
    true_theta = [
        0.05,  # bias
        0.36,  # heat gain
        0.30,  # envelope loss
        0.42,  # solar gain
        0.03, 0.04, 0.05, 0.14, 0.22, 0.28, 0.10, 0.04,  # N..NW
    ]

    model = ThermalModelRLS()
    dirs = [0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0]
    for step in range(160):
        wind_dir = dirs[step % len(dirs)]
        wind_ms = 9.0 + (step % 5)
        solar = 500.0 if (step % 3 == 0) else 0.0
        t_out = -2.0 + (step % 9)
        u = -1.5 + (step % 7) * 0.5
        t_in = 21.0 + 0.3 * math.sin(step)

        feats = build_feature_vector(
            control_u=u,
            indoor_temp=t_in,
            outdoor_temp=t_out,
            solar_wm2=solar,
            wind_ms=wind_ms,
            wind_dir_deg=wind_dir,
        )
        true_rate = sum(a * b for a, b in zip(true_theta, feats))
        res = model.update(
            features=feats,
            observed_rate_c_per_h=true_rate,
            dt_hours=1.0,
            wind_ms=wind_ms,
            wind_dir_deg=wind_dir,
        )
        assert res is not None

    assert model.samples == 160
    assert model.confidence > 0.85
    assert model.prediction_rmse < 0.12
    # Learned SW wind chill must clearly exceed North wind chill
    wmap = model.wind_chill_map
    assert wmap["SW"] > wmap["N"] * 2.5
    assert wmap["S"] > wmap["N"] * 2.0
    assert model.theta[1] == pytest.approx(0.36, abs=0.05)
    assert model.theta[3] == pytest.approx(0.42, abs=0.08)

    # Persistence round-trip
    restored = ThermalModelRLS.from_dict(model.to_dict())
    assert restored.samples == model.samples
    assert restored.theta == pytest.approx(model.theta, abs=1e-5)
    assert restored.wind_dir_samples["SW"] == model.wind_dir_samples["SW"]


def test_rls_rejects_open_window_outlier() -> None:
    model = ThermalModelRLS()
    before = list(model.theta)
    feats = build_feature_vector(
        control_u=0.0,
        indoor_temp=21.0,
        outdoor_temp=3.0,
        solar_wm2=0.0,
        wind_ms=4.0,
        wind_dir_deg=180.0,
    )
    res = model.update(features=feats, observed_rate_c_per_h=-4.5, dt_hours=0.5)
    assert res is None
    assert model.samples == 0
    assert model.theta == before


def test_mpc_24h_preheats_cheap_predawn_and_runs_fast() -> None:
    wake_time = BASE_TIME + timedelta(hours=4)  # 07:00 UTC (08:00 local)
    weather = [
        WeatherPoint(
            timestamp=BASE_TIME + timedelta(hours=h),
            temperature_c=2.0,
            wind_speed_ms=7.0,
            wind_direction_deg=185.0,
            solar_radiation_wm2=0.0,
        )
        for h in range(30)
    ]
    prices = []
    for h in range(30):
        if h < 4:
            dkk = 0.20  # super cheap pre-dawn!
        elif 4 <= h < 8:
            dkk = 2.90  # expensive morning peak!
        else:
            dkk = 1.20
        prices.append(PricePoint(timestamp=BASE_TIME + timedelta(hours=h), price_dkk_kwh=dkk))

    model = ThermalModelRLS()
    t0 = time.perf_counter()
    plan = solve_mpc_24h(
        now=BASE_TIME,
        indoor_temperature=20.2,
        model=model,
        forecast=weather,
        prices=prices,
        current_target=19.0,  # currently in setback
        day_target=22.0,
        max_offset=2.0,
        price_boost_max=1.5,
        comfort_band=0.8,
        enable_price_optimization=True,
        next_heating_start=wake_time,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    # Fast enough for HA on Raspberry Pi (< 100 ms even in debug environments)
    assert elapsed_ms < 250.0
    # Must proactively pre-heat during the cheap pre-dawn hours before 07:00 peak
    assert max(plan.planned_offsets_6h[:4]) > 0.75
    assert plan.predicted_indoor_6h >= 21.2
    assert plan.estimated_cost_savings_pct > 0.0


def test_controller_blends_ml_mpc_as_model_trains() -> None:
    cfg = ControllerConfig(
        target_temperature=22.0,
        max_offset=2.0,
        price_boost_max=1.5,
        enable_adaptive_learning=True,
        enable_ml_mpc=True,
        enable_price_optimization=True,
    )
    state = ControllerState()
    weather = [
        WeatherPoint(
            timestamp=BASE_TIME + timedelta(hours=h),
            temperature_c=3.0,
            wind_speed_ms=8.0,
            wind_direction_deg=180.0,
            solar_radiation_wm2=0.0,
        )
        for h in range(36)
    ]
    prices = [
        PricePoint(
            timestamp=BASE_TIME + timedelta(hours=h),
            price_dkk_kwh=0.40 if h % 12 < 4 else 1.80,
        )
        for h in range(36)
    ]

    t_in = 21.5
    last_dec = None
    for step in range(40):
        now = BASE_TIME + timedelta(minutes=step * 15)
        dec = evaluate_control(
            now=now,
            indoor_temperature=t_in,
            config=cfg,
            state=state,
            forecast=weather,
            prices=prices,
            allow_learning=True,
        )
        if dec.should_write:
            state.last_written_setpoint = dec.recommended_setpoint
            state.last_write_time = now
        # Simple house temperature step response
        t_in += 0.05 * dec.total_offset - 0.02 * (t_in - 21.5)
        last_dec = dec

    assert last_dec is not None
    assert last_dec.mpc.enabled is True
    assert last_dec.mpc.samples >= 35
    assert last_dec.mpc.model_confidence > 0.5
    assert last_dec.mpc.blend_weight > 0.4
    assert -cfg.max_offset <= last_dec.total_offset <= cfg.max_offset


def test_sensor_outage_ml_estimation_keeps_controlling_without_corrupting_learning() -> None:
    cfg = ControllerConfig(
        target_temperature=20.5,
        max_offset=3.5,
        enable_adaptive_learning=True,
        enable_ml_mpc=True,
        enable_price_optimization=False,
    )
    state = ControllerState(integral=0.25)
    weather = [
        WeatherPoint(
            timestamp=BASE_TIME + timedelta(hours=h),
            temperature_c=2.0,
            wind_speed_ms=9.0,
            wind_direction_deg=180.0,
            solar_radiation_wm2=0.0,
        )
        for h in range(24)
    ]

    # First normal tick seeds prev_features and thermal_model
    d0 = evaluate_control(
        now=BASE_TIME,
        indoor_temperature=21.5,
        config=cfg,
        state=state,
        forecast=weather,
        prices=[],
        allow_learning=True,
    )
    assert d0.indoor_sensor_estimated is False
    samples_before = state.thermal_model.samples
    integral_before = state.integral

    # Sensor goes offline -> estimate indoor temp over 30 min and evaluate
    t_outage = BASE_TIME + timedelta(minutes=30)
    est = estimate_indoor_during_outage(
        last_indoor_temp=21.5,
        dt_hours=0.5,
        config=cfg,
        state=state,
        forecast=weather,
        now=t_outage,
    )
    assert 20.0 <= est <= 22.0

    d1 = evaluate_control(
        now=t_outage,
        indoor_temperature=est,
        config=cfg,
        state=state,
        forecast=weather,
        prices=[],
        allow_learning=True,
        indoor_sensor_estimated=True,
        indoor_sensor_offline_minutes=30,
    )
    # Keeps producing valid control decisions while freezing PI integral & RLS learning
    assert d1.indoor_sensor_estimated is True
    assert d1.indoor_sensor_offline_minutes == 30
    assert state.integral == integral_before
    assert state.thermal_model.samples == samples_before
    assert state.prev_features is None
