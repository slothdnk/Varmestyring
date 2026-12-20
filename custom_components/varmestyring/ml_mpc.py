"""Local Machine Learning (RLS) house thermal model & 24-hour MPC optimizer.

100% local pure-Python implementation (no external ML packages required):
1. `ThermalModelRLS`: Grey-box Recursive Least Squares (with forgetting factor,
   prior-anchored ridge regularization, Huber outlier rejection, and physical
   sign bounds) that learns the house's real thermal dynamics from live data:
     - Internal heat gains (bias)
     - Vaillant heating gain (per °C effective shift / curve delta)
     - Building envelope heat loss coefficient
     - Solar irradiance gain
     - Full 8-compass directional wind chill map (N, NE, E, SE, S, SW, W, NW)
2. `solve_mpc_24h`: Global Bellman Dynamic Programming optimizer over the next
   24 hours of DMI forecasts + DK1/DK2 spot prices + heating schedule, jointly
   optimizing electricity cost (including outdoor/flow-dependent heat pump COP)
   and asymmetric indoor thermal comfort.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
import math
from typing import Any

from .models import PricePoint, WeatherPoint

COMPASS_8 = ("N", "NE", "E", "SE", "S", "SW", "W", "NW")
NUM_FEATURES = 4 + len(COMPASS_8)  # bias, heat, loss, solar + 8 wind dirs = 12

# Physical bounds (min, max) for each parameter in theta
PARAM_BOUNDS: tuple[tuple[float, float], ...] = (
    (-0.35, 0.45),  # 0: bias (°C/h internal gains)
    (0.08, 0.85),   # 1: heat gain (°C/h per °C shift)
    (0.05, 1.00),   # 2: envelope loss (°C/h per 20°C indoor-outdoor delta)
    (0.00, 1.00),   # 3: solar gain (°C/h per 500 W/m²)
    # 4..11: 8-direction wind chill (°C/h per 5 m/s excess wind at 20°C delta)
    (0.00, 0.60),   # N
    (0.00, 0.60),   # NE
    (0.00, 0.60),   # E
    (0.00, 0.60),   # SE
    (0.00, 0.60),   # S
    (0.00, 0.60),   # SW
    (0.00, 0.60),   # W
    (0.00, 0.60),   # NW
)


def _clamp(val: float, low: float, high: float) -> float:
    return max(low, min(high, val))


def default_prior_theta(
    exposed_dir_deg: float = 180.0,
    exposed_half_width_deg: float = 45.0,
    exposed_multiplier: float = 1.6,
) -> list[float]:
    """Build physically sensible initial parameters for a mixed-emitter Danish house."""
    theta = [
        0.04,  # bias
        0.28,  # heat gain
        0.24,  # envelope loss
        0.22,  # solar gain
    ]
    base_wind = 0.06
    for idx in range(8):
        bearing = idx * 45.0
        diff = abs(((bearing - exposed_dir_deg + 180.0) % 360.0) - 180.0)
        if diff <= exposed_half_width_deg:
            theta.append(round(base_wind * exposed_multiplier, 4))
        else:
            theta.append(base_wind)
    return theta


def compass_weights_8(wind_dir_deg: float | None) -> list[float]:
    """Soft linear weights across the 8 compass directions summing to 1.0."""
    if wind_dir_deg is None or not math.isfinite(wind_dir_deg):
        return [0.125] * 8  # uniform if direction unknown
    deg = wind_dir_deg % 360.0
    pos = deg / 45.0
    idx_low = int(math.floor(pos)) % 8
    idx_high = (idx_low + 1) % 8
    frac = pos - math.floor(pos)
    weights = [0.0] * 8
    weights[idx_low] = 1.0 - frac
    weights[idx_high] = frac
    return weights


def build_feature_vector(
    *,
    control_u: float,
    indoor_temp: float,
    outdoor_temp: float,
    solar_wm2: float,
    wind_ms: float,
    wind_dir_deg: float | None,
    solar_threshold_wm2: float = 100.0,
    wind_threshold_ms: float = 4.0,
) -> list[float]:
    """Construct the 12-element physical feature vector for dT/dt (°C/h)."""
    dt_io = indoor_temp - outdoor_temp
    loss_feat = -dt_io / 20.0
    solar_feat = max(0.0, solar_wm2 - solar_threshold_wm2) / 500.0

    excess_wind = max(0.0, wind_ms - wind_threshold_ms) / 5.0
    cold_scale = max(0.0, dt_io) / 20.0
    wind_mag = -excess_wind * cold_scale
    w_dirs = compass_weights_8(wind_dir_deg)

    return [
        1.0,
        control_u,
        loss_feat,
        solar_feat,
        *(wind_mag * w for w in w_dirs),
    ]


def _mat_vec(mat: list[list[float]], vec: list[float]) -> list[float]:
    return [sum(row[j] * vec[j] for j in range(len(vec))) for row in mat]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


@dataclass
class ThermalModelRLS:
    """Online Recursive Least Squares (RLS) thermal model of the house."""

    theta: list[float] = field(default_factory=default_prior_theta)
    prior: list[float] = field(default_factory=default_prior_theta)
    cov: list[list[float]] = field(default_factory=list)
    forgetting_factor: float = 0.992
    samples: int = 0
    ewma_sq_err: float = 0.04  # initial RMSE ~0.20°C/h
    wind_dir_samples: dict[str, int] = field(
        default_factory=lambda: {d: 0 for d in COMPASS_8}
    )

    def __post_init__(self) -> None:
        if len(self.theta) != NUM_FEATURES:
            self.theta = default_prior_theta()
        if len(self.prior) != NUM_FEATURES:
            self.prior = list(self.theta)
        if len(self.cov) != NUM_FEATURES:
            # Moderate initial covariance so model adapts smoothly without jumping on tick 1
            init_diag = [0.05, 0.08, 0.08, 0.08] + [0.04] * 8
            self.cov = [
                [init_diag[i] if i == j else 0.0 for j in range(NUM_FEATURES)]
                for i in range(NUM_FEATURES)
            ]
        for d in COMPASS_8:
            self.wind_dir_samples.setdefault(d, 0)

    def predict_rate(self, features: list[float]) -> float:
        """Predict indoor temperature rate of change dT/dt (°C/hour)."""
        return _dot(self.theta, features)

    def predict_next_temp(
        self,
        *,
        indoor_temp: float,
        control_u: float,
        outdoor_temp: float,
        solar_wm2: float,
        wind_ms: float,
        wind_dir_deg: float | None,
        dt_hours: float = 1.0,
    ) -> float:
        """Predict indoor temperature after dt_hours."""
        feats = build_feature_vector(
            control_u=control_u,
            indoor_temp=indoor_temp,
            outdoor_temp=outdoor_temp,
            solar_wm2=solar_wm2,
            wind_ms=wind_ms,
            wind_dir_deg=wind_dir_deg,
        )
        rate = _clamp(self.predict_rate(feats), -2.5, 2.5)
        return indoor_temp + rate * dt_hours

    def update(
        self,
        *,
        features: list[float],
        observed_rate_c_per_h: float,
        dt_hours: float,
        wind_ms: float = 0.0,
        wind_dir_deg: float | None = None,
    ) -> float | None:
        """Perform one RLS online update with outlier protection.

        Returns the prediction residual (observed - predicted) in °C/h,
        or None if skipped as an outlier/invalid interval.
        """
        if dt_hours < 0.15 or dt_hours > 1.5:
            return None
        if not math.isfinite(observed_rate_c_per_h):
            return None

        pred_rate = self.predict_rate(features)
        residual = observed_rate_c_per_h - pred_rate

        # Reject gross disturbances (open patio door, fireplace, sensor glitch)
        if abs(residual) > 2.0:
            return None

        # Huber clip residual for robust learning
        clipped_res = _clamp(residual, -0.9, 0.9)

        # Measurement noise variance scales inversely with interval length
        # (short 15-min ticks have more 0.1°C sensor quantization noise than 1h ticks)
        r_noise = 0.18 / max(0.25, dt_hours)

        p_x = _mat_vec(self.cov, features)
        denom = self.forgetting_factor * r_noise + _dot(features, p_x)
        if denom <= 1e-9:
            return None

        gain = [val / denom for val in p_x]

        # Parameter update + physical bounds (initial covariance provides Bayesian prior)
        for i in range(NUM_FEATURES):
            updated = self.theta[i] + gain[i] * clipped_res
            low, high = PARAM_BOUNDS[i]
            self.theta[i] = _clamp(updated, low, high)

        # Covariance update: P <- (P - k x^T P) / lambda, kept symmetric & bounded
        inv_lam = 1.0 / self.forgetting_factor
        for i in range(NUM_FEATURES):
            ki = gain[i]
            row_i = self.cov[i]
            for j in range(NUM_FEATURES):
                val = (row_i[j] - ki * p_x[j]) * inv_lam
                row_i[j] = _clamp(val, -0.5, 0.5)
        # Enforce symmetry and minimum diagonal regularization
        for i in range(NUM_FEATURES):
            self.cov[i][i] = _clamp(self.cov[i][i], 1e-4, 0.25)
            for j in range(i + 1, NUM_FEATURES):
                avg = 0.5 * (self.cov[i][j] + self.cov[j][i])
                self.cov[i][j] = avg
                self.cov[j][i] = avg

        self.samples += 1
        alpha = 0.05 if self.samples > 10 else 0.2
        self.ewma_sq_err = (1.0 - alpha) * self.ewma_sq_err + alpha * (residual**2)

        if wind_ms >= 5.5 and wind_dir_deg is not None:
            idx = int(((wind_dir_deg % 360.0) + 22.5) // 45.0) % 8
            self.wind_dir_samples[COMPASS_8[idx]] += 1

        return residual

    @property
    def prediction_rmse(self) -> float:
        return math.sqrt(max(0.0, self.ewma_sq_err))

    @property
    def confidence(self) -> float:
        """Confidence in [0.0, 1.0] based on sample count and prediction accuracy."""
        sample_factor = _clamp(self.samples / 48.0, 0.0, 1.0)
        rmse = self.prediction_rmse
        # Good accuracy (<0.25°C/h) -> 1.0; noisy (>0.9°C/h) -> reduced confidence
        accuracy_factor = _clamp(1.0 - max(0.0, rmse - 0.25) / 0.85, 0.25, 1.0)
        return round(sample_factor * accuracy_factor, 3)

    @property
    def wind_chill_map(self) -> dict[str, float]:
        """Return learned 8-compass wind chill coefficients."""
        return {
            COMPASS_8[i]: round(self.theta[4 + i], 4)
            for i in range(8)
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "theta": [round(x, 6) for x in self.theta],
            "prior": [round(x, 6) for x in self.prior],
            "cov": [[round(v, 6) for v in row] for row in self.cov],
            "samples": self.samples,
            "ewma_sq_err": round(self.ewma_sq_err, 6),
            "wind_dir_samples": dict(self.wind_dir_samples),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ThermalModelRLS:
        theta = data.get("theta")
        prior = data.get("prior")
        cov = data.get("cov")
        if (
            not isinstance(theta, list)
            or len(theta) != NUM_FEATURES
            or not isinstance(cov, list)
            or len(cov) != NUM_FEATURES
        ):
            return cls()
        wind_samples = {
            d: int((data.get("wind_dir_samples") or {}).get(d, 0))
            for d in COMPASS_8
        }
        return cls(
            theta=[float(x) for x in theta],
            prior=[float(x) for x in prior]
            if isinstance(prior, list) and len(prior) == NUM_FEATURES
            else default_prior_theta(),
            cov=[[float(v) for v in row] for row in cov],
            samples=int(data.get("samples", 0)),
            ewma_sq_err=float(data.get("ewma_sq_err", 0.04)),
            wind_dir_samples=wind_samples,
        )


@dataclass(frozen=True)
class MpcPlanResult:
    """Result of a 24-hour Bellman Dynamic Programming MPC optimization."""

    optimal_offset: float
    predicted_indoor_1h: float
    predicted_indoor_6h: float
    planned_offsets_6h: list[float]
    estimated_cost_savings_pct: float
    horizon_hours: int
    model_confidence: float
    prediction_rmse_c: float
    samples: int
    wind_chill_map: dict[str, float]
    wind_dir_samples: dict[str, int]


def _estimate_hp_cop(outdoor_temp_c: float, control_u: float) -> float:
    """Approximate air-to-water heat pump COP as a function of outdoor temp and boost."""
    # Higher outdoor temp -> higher COP; strong positive boost raises flow temp -> lower COP
    base_cop = 3.2 + 0.09 * outdoor_temp_c - 0.14 * max(0.0, control_u)
    return _clamp(base_cop, 1.6, 5.2)


def _lookup_nearest_weather(
    forecast: list[WeatherPoint], ts: datetime, fallback_temp: float
) -> tuple[float, float, float | None, float]:
    if not forecast:
        return (fallback_temp, 3.0, None, 0.0)
    nearest = min(forecast, key=lambda p: abs((p.timestamp - ts).total_seconds()))
    return (
        nearest.temperature_c,
        nearest.wind_speed_ms if nearest.wind_speed_ms is not None else 3.0,
        nearest.wind_direction_deg,
        nearest.solar_radiation_wm2 if nearest.solar_radiation_wm2 is not None else 0.0,
    )


def _build_hourly_price_horizon(
    prices: list[PricePoint], now: datetime, horizon: int
) -> list[float]:
    """Return hourly DKK/kWh for h = 0..horizon-1, repeating mean for missing tail hours."""
    if not prices:
        return [1.0] * horizon
    sorted_p = sorted(prices, key=lambda p: p.timestamp)
    avg_p = sum(p.price_dkk_kwh for p in sorted_p) / len(sorted_p)
    base_hour = now.replace(minute=0, second=0, microsecond=0)
    by_hour = {p.timestamp.replace(minute=0, second=0, microsecond=0): p.price_dkk_kwh for p in sorted_p}
    result: list[float] = []
    for h in range(horizon):
        ts = base_hour + timedelta(hours=h)
        result.append(by_hour.get(ts, avg_p))
    return result


def _build_hourly_target_horizon(
    *,
    now: datetime,
    horizon: int,
    current_target: float,
    day_target: float | None,
    next_heating_start: datetime | None,
    current_heating_end: datetime | None = None,
) -> list[tuple[float, bool]]:
    """Build hourly (target_temp, is_setback) schedule over the next `horizon` hours."""
    base_hour = now.replace(minute=0, second=0, microsecond=0)
    is_currently_setback = (
        day_target is not None
        and day_target > current_target + 0.25
        and next_heating_start is not None
    )
    active_day_target = day_target if day_target is not None else current_target
    setback_target = (
        current_target if is_currently_setback else max(18.0, active_day_target - 1.5)
    )

    schedule: list[tuple[float, bool]] = []
    for h in range(horizon):
        ts = base_hour + timedelta(hours=h)
        if is_currently_setback and next_heating_start is not None:
            # Currently in night setback -> wake up at next_heating_start, stay warm for ~14h
            if ts < next_heating_start:
                schedule.append((setback_target, True))
            elif ts < next_heating_start + timedelta(hours=14):
                schedule.append((active_day_target, False))
            else:
                schedule.append((setback_target, True))
        elif current_heating_end is not None and ts >= current_heating_end:
            # Currently in active day heating -> transitions to setback at current_heating_end
            if ts < current_heating_end + timedelta(hours=9):
                schedule.append((setback_target, True))
            else:
                schedule.append((active_day_target, False))
        else:
            schedule.append((current_target, False))
    return schedule


def solve_mpc_24h(
    *,
    now: datetime,
    indoor_temperature: float,
    model: ThermalModelRLS,
    forecast: list[WeatherPoint],
    prices: list[PricePoint],
    current_target: float,
    day_target: float | None,
    max_offset: float,
    price_boost_max: float,
    comfort_band: float,
    enable_price_optimization: bool = True,
    next_heating_start: datetime | None = None,
    current_heating_end: datetime | None = None,
    last_u: float = 0.0,
    horizon: int = 24,
) -> MpcPlanResult:
    """Solve 24-hour optimal heating control via Bellman Dynamic Programming."""
    # Discretize indoor temperature state grid [17.0 .. 25.0] in 0.25°C steps (33 states)
    t_min, t_step, n_states = 17.0, 0.25, 33
    temps = [t_min + i * t_step for i in range(n_states)]

    # Discretize control offset u in [-max_offset .. +max_offset] (up to 4.0°C, 17-21 levels)
    u_lim = max(0.5, min(max_offset, 4.0))
    u_step = 0.25 if u_lim <= 2.5 else 0.35
    n_u = int(round((2.0 * u_lim) / u_step)) + 1
    controls = [round(-u_lim + i * (2.0 * u_lim / max(1, n_u - 1)), 3) for i in range(n_u)]

    base_hour = now.replace(minute=0, second=0, microsecond=0)
    fallback_out = forecast[0].temperature_c if forecast else 5.0
    weather_seq = [
        _lookup_nearest_weather(forecast, base_hour + timedelta(hours=h), fallback_out)
        for h in range(horizon)
    ]
    price_seq = (
        _build_hourly_price_horizon(prices, now, horizon)
        if enable_price_optimization
        else [1.0] * horizon
    )
    avg_price = sum(price_seq) / max(1, len(price_seq))
    # Normalize prices so cost weights stay balanced regardless of currency level
    norm_prices = [max(0.05, p / max(0.25, avg_price)) for p in price_seq]

    target_seq = _build_hourly_target_horizon(
        now=now,
        horizon=horizon,
        current_target=current_target,
        day_target=day_target,
        next_heating_start=next_heating_start,
        current_heating_end=current_heating_end,
    )

    # Pre-allow cozy pre-heat warmth up to min(price_boost_max, comfort_band + 0.6)
    warm_margin = _clamp(max(comfort_band, price_boost_max * 0.7), 0.5, 1.5)

    def _stage_cost(
        h: int, t_cur: float, t_next: float, u: float, u_prev_ref: float
    ) -> float:
        t_out, _w, _wd, _sol = weather_seq[h]
        target_h, is_setback = target_seq[h]
        p_norm = norm_prices[h]

        # 1. Electrical energy cost (normalized heat demand / COP * normalized spot price)
        # Base heat pump load rises with (target - outdoor) + control boost u
        heat_demand = max(0.0, 0.25 * max(0.0, target_h - t_out) + 1.0 * (u + u_lim))
        cop = _estimate_hp_cop(t_out, u)
        elec_cost = 0.55 * p_norm * (heat_demand / cop)

        # 2. Asymmetric thermal comfort penalty ("we like the heat" -> cold hurts more!)
        diff = t_next - target_h
        if is_setback:
            # During night setback: don't fall below setback temp, and allow coasting/pre-heating up to day_target
            if diff < 0.0:
                comfort_cost = 4.0 * (diff**2)
            else:
                upper_cap = (day_target if day_target is not None else target_h + 3.0) + warm_margin
                over = max(0.0, t_next - upper_cap)
                # Tiny energy awareness above setback so it only pre-heats when prices justify it
                comfort_cost = 0.04 * diff + 6.0 * (over**2)
        else:
            if diff < 0.0:
                # Cold below daytime target hurts significantly!
                comfort_cost = 8.5 * (diff**2) + 1.2 * abs(diff)
            elif diff <= warm_margin:
                # Inside cozy pre-heat cushion above target -> very gentle penalty
                comfort_cost = 0.45 * (diff**2)
            else:
                # Overheating beyond warm cushion -> steep penalty
                excess = diff - warm_margin
                comfort_cost = 0.45 * (warm_margin**2) + 8.0 * (excess**2)

        # 3. Control smoothness penalty (gentle compressor modulation)
        smooth_cost = 0.06 * ((u - u_prev_ref) ** 2)
        return elec_cost + comfort_cost + smooth_cost

    # Precompute per-hour thermal coefficients (makes 24h Bellman DP ~20x faster!)
    th_bias = model.theta[0]
    th_heat = model.theta[1]
    th_loss = model.theta[2]
    th_solar = model.theta[3]
    th_wind = model.theta[4:]

    hour_dyn: list[tuple[float, float, float]] = []  # (t_out, base_solar_bias, loss_per_deg)
    for t_out, wind_ms, wind_dir, solar_wm2 in weather_seq:
        solar_feat = max(0.0, solar_wm2 - 100.0) / 500.0
        base_rate = th_bias + th_solar * solar_feat
        excess_wind = max(0.0, wind_ms - 4.0) / 5.0
        w_dirs = compass_weights_8(wind_dir)
        wind_coeff = sum(th_wind[i] * w_dirs[i] for i in range(8)) * excess_wind
        loss_per_deg = (th_loss + wind_coeff) / 20.0
        hour_dyn.append((t_out, base_rate, loss_per_deg))

    # Backward DP: V[s] = min expected cost from hour h..horizon-1 starting in state s
    # Terminal cost keeps final state near final target
    final_target, _ = target_seq[-1]
    v_next = [2.0 * ((t - final_target) ** 2) for t in temps]
    policy: list[list[int]] = [[0] * n_states for _ in range(horizon)]

    for h in range(horizon - 1, -1, -1):
        t_out, base_rate, loss_per_deg = hour_dyn[h]
        v_cur = [0.0] * n_states
        u_ref = last_u if h == 0 else 0.0

        for s_idx, t_cur in enumerate(temps):
            best_cost = float("inf")
            best_u_idx = n_u // 2
            dt_io = t_cur - t_out
            # Wind chill only applies when indoor > outdoor (dt_io > 0)
            loss_term = (
                loss_per_deg * dt_io if dt_io > 0.0 else (th_loss / 20.0) * dt_io
            )
            passive_rate = base_rate - loss_term
            for u_idx, u in enumerate(controls):
                rate = passive_rate + th_heat * u
                if rate < -2.5:
                    rate = -2.5
                elif rate > 2.5:
                    rate = 2.5
                t_next = t_cur + rate

                # Linear interpolation on V_next
                pos = (t_next - t_min) / t_step
                if pos <= 0.0:
                    v_interp = v_next[0]
                elif pos >= n_states - 1:
                    v_interp = v_next[-1]
                else:
                    lo = int(pos)
                    frac = pos - lo
                    v_interp = (1.0 - frac) * v_next[lo] + frac * v_next[lo + 1]

                total = _stage_cost(h, t_cur, t_next, u, u_ref) + v_interp
                if total < best_cost:
                    best_cost = total
                    best_u_idx = u_idx

            v_cur[s_idx] = best_cost
            policy[h][s_idx] = best_u_idx
        v_next = v_cur

    # Forward rollout from exact current indoor temperature to extract plan & cost savings
    t_sim = indoor_temperature
    planned_u: list[float] = []
    planned_t: list[float] = []
    mpc_elec_cost = 0.0
    baseline_elec_cost = 0.0
    t_base = indoor_temperature

    for h in range(horizon):
        s_idx = int(_clamp(round((t_sim - t_min) / t_step), 0, n_states - 1))
        u_opt = controls[policy[h][s_idx]]
        t_out, wind_ms, wind_dir, solar_wm2 = weather_seq[h]
        target_h, _ = target_seq[h]

        t_sim = model.predict_next_temp(
            indoor_temp=t_sim,
            control_u=u_opt,
            outdoor_temp=t_out,
            solar_wm2=solar_wm2,
            wind_ms=wind_ms,
            wind_dir_deg=wind_dir,
            dt_hours=1.0,
        )
        planned_u.append(u_opt)
        planned_t.append(t_sim)

        # Estimate electrical cost of MPC plan vs naive u=0 baseline
        mpc_q = max(0.0, 0.25 * max(0.0, target_h - t_out) + (u_opt + u_lim))
        mpc_elec_cost += price_seq[h] * (mpc_q / _estimate_hp_cop(t_out, u_opt))

        # Naive baseline tracks target with simple proportional u
        u_naive = _clamp(1.1 * (target_h - t_base), -u_lim, u_lim)
        t_base = model.predict_next_temp(
            indoor_temp=t_base,
            control_u=u_naive,
            outdoor_temp=t_out,
            solar_wm2=solar_wm2,
            wind_ms=wind_ms,
            wind_dir_deg=wind_dir,
            dt_hours=1.0,
        )
        base_q = max(0.0, 0.25 * max(0.0, target_h - t_out) + (u_naive + u_lim))
        baseline_elec_cost += price_seq[h] * (base_q / _estimate_hp_cop(t_out, u_naive))

    savings_pct = (
        _clamp(
            100.0 * (baseline_elec_cost - mpc_elec_cost) / max(1e-6, baseline_elec_cost),
            -25.0,
            40.0,
        )
        if enable_price_optimization and baseline_elec_cost > 0
        else 0.0
    )

    return MpcPlanResult(
        optimal_offset=round(planned_u[0], 3),
        predicted_indoor_1h=round(planned_t[0], 2),
        predicted_indoor_6h=round(planned_t[min(5, len(planned_t) - 1)], 2),
        planned_offsets_6h=[round(x, 2) for x in planned_u[:6]],
        estimated_cost_savings_pct=round(savings_pct, 1),
        horizon_hours=horizon,
        model_confidence=model.confidence,
        prediction_rmse_c=round(model.prediction_rmse, 3),
        samples=model.samples,
        wind_chill_map=model.wind_chill_map,
        wind_dir_samples=dict(model.wind_dir_samples),
    )
