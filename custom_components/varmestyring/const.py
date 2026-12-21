"""Constants for the Varmestyring integration."""

from __future__ import annotations

DOMAIN = "varmestyring"
PLATFORMS = ["sensor", "number", "switch", "button"]

# Control modes for Vaillant VR 921 (via myVAILLANT HA integration)
CONTROL_MODE_CLIMATE = "climate_setpoint"
CONTROL_MODE_HEATING_CURVE = "heating_curve"
CONTROL_MODES = [CONTROL_MODE_CLIMATE, CONTROL_MODE_HEATING_CURVE]

# Emitter profiles (thermal mass presets)
EMITTER_UNDERFLOOR = "underfloor"
EMITTER_MIXED = "mixed"
EMITTER_RADIATORS = "radiators"
EMITTER_PROFILES = [EMITTER_UNDERFLOOR, EMITTER_MIXED, EMITTER_RADIATORS]

# Danish electricity price areas (Energi Data Service)
PRICE_AREA_DK1 = "dk1"
PRICE_AREA_DK2 = "dk2"
PRICE_AREA_NONE = "none"
PRICE_AREAS = [PRICE_AREA_DK1, PRICE_AREA_DK2, PRICE_AREA_NONE]

# Config entry keys
CONF_NAME = "name"
CONF_CONTROL_MODE = "control_mode"
CONF_TARGET_ENTITY = "target_entity"
CONF_INDOOR_SENSORS = "indoor_sensors"
CONF_OUTDOOR_SENSOR = "outdoor_sensor"
CONF_EMITTER_PROFILE = "emitter_profile"
CONF_LATITUDE = "latitude"
CONF_LONGITUDE = "longitude"
CONF_PRICE_AREA = "price_area"

# Options / tuning keys
CONF_TARGET_TEMP = "target_temperature"
CONF_SCHEDULE_CALENDAR = "schedule_calendar"
CONF_DAY_TARGET_TEMP = "day_target_temperature"
CONF_PREHEAT_MAX_HOURS = "preheat_max_hours"
CONF_BASE_HEATING_CURVE = "base_heating_curve"
CONF_MIN_SETPOINT = "min_setpoint"
CONF_MAX_SETPOINT = "max_setpoint"
CONF_SETPOINT_STEP = "setpoint_step"
CONF_MAX_OFFSET = "max_offset"
CONF_MIN_WRITE_INTERVAL = "min_write_interval_minutes"
CONF_LOOKAHEAD_HOURS = "lookahead_hours"
CONF_KP = "kp"
CONF_KI = "ki"
CONF_DEADBAND = "deadband"
CONF_FORECAST_GAIN = "forecast_gain"
CONF_SOLAR_GAIN = "solar_gain"
CONF_WIND_GAIN = "wind_gain"
CONF_EXPOSED_WIND_DIR = "exposed_wind_direction"
CONF_EXPOSED_WIND_HALF_WIDTH = "exposed_wind_half_width"
CONF_EXPOSED_WIND_MULTIPLIER = "exposed_wind_multiplier"
CONF_ENABLE_ADAPTIVE_LEARNING = "enable_adaptive_learning"
CONF_ENABLE_ML_MPC = "enable_ml_mpc"
CONF_PRICE_BOOST_MAX = "price_boost_max"
CONF_PRICE_CUT_MAX = "price_cut_max"
CONF_COMFORT_BAND = "comfort_band"
CONF_CURVE_PER_DEGREE = "curve_per_degree"
CONF_DRY_RUN = "dry_run"
CONF_ENABLE_PRICE_OPT = "enable_price_optimization"

# Defaults
DEFAULT_NAME = "Varmestyring"
DEFAULT_CONTROL_MODE = CONTROL_MODE_CLIMATE
DEFAULT_EMITTER_PROFILE = EMITTER_MIXED
DEFAULT_PRICE_AREA = PRICE_AREA_DK1
DEFAULT_TARGET_TEMP = 21.0
DEFAULT_DAY_TARGET_TEMP = 22.0
DEFAULT_PREHEAT_MAX_HOURS = 4.0
DEFAULT_BASE_HEATING_CURVE = 0.50
DEFAULT_MIN_CLIMATE_SETPOINT = 18.0
DEFAULT_MAX_CLIMATE_SETPOINT = 24.0
DEFAULT_CLIMATE_STEP = 0.5
DEFAULT_MIN_CURVE = 0.15
DEFAULT_MAX_CURVE = 1.20
DEFAULT_CURVE_STEP = 0.05
DEFAULT_CURVE_PER_DEGREE = 0.08
DEFAULT_MIN_WRITE_INTERVAL = 30  # minutes (protects Vaillant cloud quota & compressor)
DEFAULT_DEADBAND = 0.15  # °C
DEFAULT_COMFORT_BAND = 0.8  # °C max deviation before price shifting backs off
DEFAULT_SOLAR_THRESHOLD_WM2 = 120.0
DEFAULT_WIND_THRESHOLD_MS = 4.0
DEFAULT_EXPOSED_WIND_DIR = 180.0  # South (degrees clockwise from North)
DEFAULT_EXPOSED_WIND_HALF_WIDTH = 45.0  # +/- 45 deg (135° SE to 225° SW)
DEFAULT_EXPOSED_WIND_MULTIPLIER = 1.6  # Initial extra chill factor for exposed direction

# Emitter profile tuning presets
EMITTER_PRESETS: dict[str, dict[str, float]] = {
    EMITTER_UNDERFLOOR: {
        CONF_LOOKAHEAD_HOURS: 8.0,
        CONF_KP: 0.9,
        CONF_KI: 0.12,
        CONF_FORECAST_GAIN: 0.25,
        CONF_SOLAR_GAIN: 0.9,
        CONF_WIND_GAIN: 0.12,
        CONF_MAX_OFFSET: 2.5,
        CONF_PRICE_BOOST_MAX: 1.2,
        CONF_PRICE_CUT_MAX: 1.5,
        CONF_PREHEAT_MAX_HOURS: 5.0,
    },
    EMITTER_MIXED: {
        CONF_LOOKAHEAD_HOURS: 5.0,
        CONF_KP: 1.1,
        CONF_KI: 0.18,
        CONF_FORECAST_GAIN: 0.20,
        CONF_SOLAR_GAIN: 0.75,
        CONF_WIND_GAIN: 0.10,
        CONF_MAX_OFFSET: 2.0,
        CONF_PRICE_BOOST_MAX: 0.9,
        CONF_PRICE_CUT_MAX: 1.2,
        CONF_PREHEAT_MAX_HOURS: 4.0,
    },
    EMITTER_RADIATORS: {
        CONF_LOOKAHEAD_HOURS: 3.0,
        CONF_KP: 1.3,
        CONF_KI: 0.25,
        CONF_FORECAST_GAIN: 0.14,
        CONF_SOLAR_GAIN: 0.6,
        CONF_WIND_GAIN: 0.08,
        CONF_MAX_OFFSET: 2.0,
        CONF_PRICE_BOOST_MAX: 0.6,
        CONF_PRICE_CUT_MAX: 0.8,
        CONF_PREHEAT_MAX_HOURS: 2.0,
    },
}

# Update cadences
CONTROL_UPDATE_INTERVAL_MINUTES = 15
DMI_CACHE_MINUTES = 120  # HARMONIE DINI updates every 3h; 2h cache avoids DMI 429s
PRICES_CACHE_MINUTES = 60
MAX_SENSOR_ESTIMATION_HOURS = 18.0  # Max duration to bridge indoor sensor dropouts with ML model

# External API base URLs
DMI_EDR_COLLECTION_URL = (
    "https://opendataapi.dmi.dk/v1/forecastedr/collections/harmonie_dini_sf"
)
DMI_EDR_POSITION_URL = f"{DMI_EDR_COLLECTION_URL}/position"
ENERGIDATASERVICE_PRICES_URL = (
    "https://api.energidataservice.dk/dataset/DayAheadPrices"
)
