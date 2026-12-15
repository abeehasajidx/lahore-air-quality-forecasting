"""Project-wide settings. Everything tunable lives here so experiments are reproducible."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
ARTIFACTS = ROOT / "artifacts"
MODELS_DIR = ARTIFACTS / "models"
FIG_DIR = ARTIFACTS / "figures"

# Location: Lahore, Pakistan
LAT, LON, TZ = 31.5204, 74.3587, "Asia/Karachi"
PLACE = {"latitude": LAT, "longitude": LON, "timezone": TZ}

# Forecasting problem
LOOKBACK = 72          # hours of history the model sees
HORIZON = 24           # hours ahead we forecast (one value per hour)
START = "2022-08-05"   # first day of CAMS global history on Open-Meteo
SEED = 42

# --- Variables -------------------------------------------------------------
TARGET = "pm25"                                   # primary pollutant (used for headline numbers)
TARGETS = ["pm25", "pm10", "ozone", "nitrogen_dioxide"]   # forecast jointly (multi-task)
POLLUTANT_NAMES = {"pm25": "PM2.5", "pm10": "PM10", "ozone": "O₃", "nitrogen_dioxide": "NO₂"}

# CAMS co-pollutants (Open-Meteo air-quality API). pm2_5 becomes the target.
AIR_VARS = ["pm2_5", "pm10", "carbon_monoxide", "nitrogen_dioxide",
            "sulphur_dioxide", "ozone", "aerosol_optical_depth", "dust"]
CO_POLLUTANTS = ["pm10", "carbon_monoxide", "nitrogen_dioxide",
                 "sulphur_dioxide", "ozone", "aerosol_optical_depth", "dust"]

# ERA5 reanalysis for history; NWP forecast for live use (same variable names)
WEATHER_VARS = ["temperature_2m", "relative_humidity_2m", "dew_point_2m",
                "wind_speed_10m", "wind_direction_10m", "precipitation",
                "surface_pressure", "boundary_layer_height", "cloud_cover"]

# Heavy-tailed variables get log1p before scaling
LOG_VARS = ["pm25", "pm10", "carbon_monoxide", "nitrogen_dioxide", "sulphur_dioxide",
            "dust", "boundary_layer_height", "ventilation", "precipitation"]

# Weather actually used as model input after wind is turned into u/v components
WEATHER_FEATS = ["temperature_2m", "relative_humidity_2m", "dew_point_2m",
                 "wind_speed_10m", "wind_u", "wind_v", "precipitation",
                 "surface_pressure", "boundary_layer_height", "cloud_cover", "ventilation"]
TIME_FEATS = ["hour_sin", "hour_cos", "doy_sin", "doy_cos", "dow_sin", "dow_cos"]
FIRE_FEATS = ["fire_count_1d", "fire_frp_1d", "fire_upwind_1d", "fire_frp_3d", "fire_upwind_3d"]

# Feature groups (used for ablations and permutation importance)
GROUPS = {
    "pm25_history": ["pm25"],
    "co_pollutants": CO_POLLUTANTS,
    "weather_past": WEATHER_FEATS,
    "time": TIME_FEATS,
    "fires": FIRE_FEATS,
    "future_weather": None,   # the whole future-covariate input
}

# --- Fires (NASA FIRMS, MODIS) ---------------------------------------------
FIRE_RADIUS_KM = 500
FIRE_BBOX = (26.0, 68.0, 36.0, 80.0)     # lat_min, lon_min, lat_max, lon_max
FIRMS_ARCHIVE = "https://firms.modaps.eosdis.nasa.gov/data/country/modis/{year}/modis_{year}_{country}.csv"
FIRMS_NRT = "https://firms.modaps.eosdis.nasa.gov/data/active_fire/modis-c6.1/csv/MODIS_C6_1_South_Asia_7d.csv"

# --- Smog season and health thresholds --------------------------------------
SMOG_MONTHS = [10, 11, 12, 1]
# US EPA PM2.5 breakpoints (2024 revision), 24-hour average, µg/m³
AQI_BANDS = [
    (9.0, "Good", "#00e400", "Enjoy outdoor activities."),
    (35.4, "Moderate", "#ffff00", "Unusually sensitive people should watch for symptoms."),
    (55.4, "Unhealthy for sensitive groups", "#ff7e00",
     "Children, the elderly and people with asthma should limit long or heavy exertion outdoors."),
    (125.4, "Unhealthy", "#ff0000", "Wear a well-fitted N95 mask outside and cut down outdoor exercise."),
    (225.4, "Very unhealthy", "#8f3f97", "Avoid outdoor exercise, keep windows closed, run an air purifier."),
    (float("inf"), "Hazardous", "#7e0023", "Stay indoors. Schools and outdoor events should be suspended."),
]
EVENT_THRESHOLDS = {"Unhealthy (>55.4)": 55.4, "Very unhealthy (>125.4)": 125.4}
AQI_EVENT_THRESHOLDS = {"AQI > 150 (Unhealthy)": 150, "AQI > 200 (Very unhealthy)": 200}

# US EPA AQI breakpoints (2024). Concentration ranges map linearly onto the AQI ranges.
AQI_LEVELS = [(0, 50), (51, 100), (101, 150), (151, 200), (201, 300), (301, 500)]
AQI_BREAKPOINTS = {
    "pm25": [(0.0, 9.0), (9.1, 35.4), (35.5, 55.4), (55.5, 125.4), (125.5, 225.4), (225.5, 325.4)],   # µg/m³, 24 h
    "pm10": [(0, 54), (55, 154), (155, 254), (255, 354), (355, 424), (425, 604)],                   # µg/m³, 24 h
    "ozone": [(0, 54), (55, 70), (71, 85), (86, 105), (106, 200), (201, 404)],                      # ppb, 8 h
    "nitrogen_dioxide": [(0, 53), (54, 100), (101, 360), (361, 649), (650, 1249), (1250, 2049)],    # ppb, 1 h
}
AQI_AVERAGING = {"pm25": "24h", "pm10": "24h", "ozone": "8h", "nitrogen_dioxide": "1h"}
UGM3_PER_PPB = {"ozone": 1.96, "nitrogen_dioxide": 1.88}      # at 25 °C, 1 atm

# --- Training -----------------------------------------------------------------
EPOCHS = 30
CONFORMAL_LEVELS = (0.8, 0.95)

# v1 = first full run (overfitted after 1-3 epochs). v2 adds regularisation against that:
#   Gaussian input noise, channel (feature) dropout, heavier dropout, decoupled weight decay
#   (AdamW), a lower learning rate and larger batches.
RECIPES = {
    "v1": {"lr": 1e-3, "batch": 128, "patience": 5, "dropout": 0.2, "noise": 0.0,
           "feature_dropout": 0.0, "weight_decay": 0.0},
    "v2": {"lr": 5e-4, "batch": 256, "patience": 6, "dropout": 0.3, "noise": 0.1,
           "feature_dropout": 0.1, "weight_decay": 1e-2},
}
RECIPE = "v2"
