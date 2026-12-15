"""Downloading and caching of every data source.

Sources (all free, no key needed for the default pipeline):
  * Open-Meteo air-quality API  - CAMS PM2.5 and co-pollutants (history + live)
  * Open-Meteo ERA5 archive     - hourly weather history
  * Open-Meteo forecast API     - recent weather and the next-24h NWP forecast (live)
  * NASA FIRMS MODIS archives   - yearly active-fire detections for Pakistan and India
  * NASA FIRMS 7-day NRT feed   - recent fires (live dashboard map)
  * OpenAQ archive (optional)   - ground-sensor PM2.5, if you download it yourself
"""
from __future__ import annotations

import glob
import io
import time
from datetime import date

import numpy as np
import pandas as pd
import requests

from . import config as C


# ----------------------------------------------------------------------------- HTTP
def get(url: str, retries: int = 4, **kwargs) -> requests.Response:
    for attempt in range(retries):
        try:
            r = requests.get(url, timeout=180, **kwargs)
            if r.status_code == 404:
                return r
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == retries - 1:
                raise
            time.sleep(2 ** attempt * 3)
    raise RuntimeError("unreachable")


def open_meteo(url: str, variables: list[str], **params) -> pd.DataFrame:
    r = get(url, params={**C.PLACE, "hourly": ",".join(variables), **params})
    r.raise_for_status()
    frame = pd.DataFrame(r.json()["hourly"])
    frame["time"] = pd.to_datetime(frame["time"])
    return frame.set_index("time").astype("float64")


def _cached(name: str, fetch) -> pd.DataFrame:
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = C.RAW_DIR / f"{name}.csv.gz"
    if path.exists():
        return pd.read_csv(path, index_col=0, parse_dates=True)
    frame = fetch()
    frame.to_csv(path)
    return frame


# ----------------------------------------------------------------------------- history
def _chunks(start: str, end: str, years: int = 1):
    """Split a date range into roughly yearly pieces (keeps each request small)."""
    s, e = pd.Timestamp(start), pd.Timestamp(end)
    while s <= e:
        stop = min(e, s + pd.DateOffset(years=years) - pd.Timedelta(days=1))
        yield s.date().isoformat(), stop.date().isoformat()
        s = stop + pd.Timedelta(days=1)


def history_air(start: str, end: str) -> pd.DataFrame:
    def fetch():
        parts = [open_meteo("https://air-quality-api.open-meteo.com/v1/air-quality", C.AIR_VARS,
                            start_date=a, end_date=b) for a, b in _chunks(start, end)]
        return pd.concat(parts)
    return _cached(f"air_{start}_{end}", fetch)


def history_weather(start: str, end: str) -> pd.DataFrame:
    def fetch():
        parts = [open_meteo("https://archive-api.open-meteo.com/v1/archive", C.WEATHER_VARS,
                            start_date=a, end_date=b) for a, b in _chunks(start, end)]
        return pd.concat(parts)
    return _cached(f"weather_{start}_{end}", fetch)


def _fire_year(year: int, country: str) -> pd.DataFrame | None:
    C.RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = C.RAW_DIR / f"fires_{year}_{country}.csv.gz"
    if path.exists():
        return pd.read_csv(path)
    r = get(C.FIRMS_ARCHIVE.format(year=year, country=country))
    if r.status_code == 404:
        return None  # year not archived yet
    raw = pd.read_csv(io.StringIO(r.text))
    lat0, lon0, lat1, lon1 = C.FIRE_BBOX
    raw = raw[raw.latitude.between(lat0, lat1) & raw.longitude.between(lon0, lon1)]
    raw = raw[["latitude", "longitude", "acq_date", "acq_time", "frp", "confidence"]]
    raw.to_csv(path, index=False)
    return raw


def history_fires(start: str, end: str) -> tuple[pd.DataFrame, pd.Timestamp | None]:
    """All MODIS detections in the bounding box, plus the last date the archive covers."""
    frames, covered = [], None
    for year in range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1):
        parts = [_fire_year(year, c) for c in ("Pakistan", "India")]
        if any(p is None for p in parts):
            break
        frames += parts
        covered = pd.Timestamp(f"{year}-12-31")
    fires = pd.concat(frames) if frames else pd.DataFrame(
        columns=["latitude", "longitude", "acq_date", "acq_time", "frp", "confidence"])
    return fires, covered


def openaq_pm25(folder: str) -> pd.Series:
    """Ground PM2.5 from OpenAQ archive .csv.gz files (see README)."""
    files = glob.glob(f"{folder}/**/*.csv.gz", recursive=True)
    if not files:
        raise SystemExit(f"No .csv.gz files found under {folder}")
    raw = pd.concat(map(pd.read_csv, files))
    raw = raw[raw["parameter"] == "pm25"]
    times = pd.to_datetime(raw["datetime"], utc=True).dt.tz_convert(C.TZ).dt.tz_localize(None)
    return pd.Series(raw["value"].to_numpy(), index=times.dt.floor("h"), name="pm25")


# ----------------------------------------------------------------------------- live
def live_air(past_days: int = 7) -> pd.DataFrame:
    return open_meteo("https://air-quality-api.open-meteo.com/v1/air-quality", C.AIR_VARS,
                      past_days=past_days, forecast_days=1)


def live_weather(past_days: int = 7) -> pd.DataFrame:
    """Observed-so-far weather plus the next two days of NWP forecast."""
    return open_meteo("https://api.open-meteo.com/v1/forecast", C.WEATHER_VARS,
                      past_days=past_days, forecast_days=2)


def live_fires() -> pd.DataFrame:
    raw = pd.read_csv(io.StringIO(get(C.FIRMS_NRT).text))
    lat0, lon0, lat1, lon1 = C.FIRE_BBOX
    raw = raw[raw.latitude.between(lat0, lat1) & raw.longitude.between(lon0, lon1)]
    return raw[["latitude", "longitude", "acq_date", "acq_time", "frp", "confidence"]]


def live_openaq_pm25(sensor_id: str, api_key: str, days: int = 7) -> pd.Series:
    start = pd.Timestamp.now(tz="UTC") - pd.Timedelta(days=days)
    r = get(f"https://api.openaq.org/v3/sensors/{sensor_id}/hours",
            headers={"X-API-Key": api_key},
            params={"datetime_from": start.strftime("%Y-%m-%dT%H:%M:%SZ"), "limit": 24 * days + 24})
    r.raise_for_status()
    rows = r.json()["results"]
    idx = pd.to_datetime([row["period"]["datetimeFrom"]["local"][:16] for row in rows]).floor("h")
    return pd.Series([row["value"] for row in rows], index=idx, name="pm25")


# ----------------------------------------------------------------------------- assembling
def haversine_km(lat, lon, lat0=C.LAT, lon0=C.LON):
    lat, lon, lat0, lon0 = map(np.radians, (lat, lon, lat0, lon0))
    a = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat0) * np.cos(lat) * np.sin((lon - lon0) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def bearing_deg(lat, lon, lat0=C.LAT, lon0=C.LON):
    """Compass bearing from Lahore to each point."""
    lat, lon, lat0, lon0 = map(np.radians, (lat, lon, lat0, lon0))
    x = np.sin(lon - lon0) * np.cos(lat)
    y = np.cos(lat0) * np.sin(lat) - np.sin(lat0) * np.cos(lat) * np.cos(lon - lon0)
    return (np.degrees(np.arctan2(x, y)) + 360) % 360


def daily_fire_features(fires: pd.DataFrame, weather: pd.DataFrame,
                        covered_until: pd.Timestamp | None) -> pd.DataFrame:
    """Per local day: fire count, total radiative power, and upwind-weighted power.

    A fire is "upwind" when the bearing from Lahore to the fire matches the direction the
    wind blows *from*; its power is weighted by cos(angle) and an e-folding distance of 200 km.
    """
    days = pd.date_range(weather.index.min().normalize(), weather.index.max().normalize(), freq="D")
    out = pd.DataFrame(0.0, index=days, columns=["count", "frp", "upwind"])
    if covered_until is None:
        return out * np.nan
    f = fires.copy()
    f = f[pd.to_numeric(f["confidence"], errors="coerce").fillna(0) >= 30]  # MODIS confidence 0-100
    f["dist"] = haversine_km(f.latitude.to_numpy(), f.longitude.to_numpy())
    f = f[f["dist"] <= C.FIRE_RADIUS_KM]
    if f.empty:
        out.loc[out.index > covered_until] = np.nan
        return out
    utc = pd.to_datetime(f["acq_date"] + " " + f["acq_time"].astype(str).str.zfill(4), format="%Y-%m-%d %H%M")
    f["day"] = utc.dt.tz_localize("UTC").dt.tz_convert(C.TZ).dt.tz_localize(None).dt.normalize()
    # circular daily-mean wind direction (where the wind comes from)
    rad = np.radians(weather["wind_direction_10m"])
    w = pd.DataFrame({"s": np.sin(rad) * weather["wind_speed_10m"], "c": np.cos(rad) * weather["wind_speed_10m"]})
    w = w.groupby(w.index.normalize()).mean()
    wind_from = (np.degrees(np.arctan2(w["s"], w["c"])) + 360) % 360
    f["wind_from"] = f["day"].map(wind_from)
    angle = np.radians(bearing_deg(f.latitude.to_numpy(), f.longitude.to_numpy()) - f["wind_from"].to_numpy())
    f["upwind"] = f["frp"] * np.clip(np.cos(angle), 0, None) * np.exp(-f["dist"] / 200)
    g = f.groupby("day").agg(count=("frp", "size"), frp=("frp", "sum"), upwind=("upwind", "sum"))
    out.loc[out.index.intersection(g.index)] = g.loc[g.index.intersection(out.index)]
    out.loc[out.index > covered_until] = np.nan
    return out


def fires_to_hourly(daily: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Hour t only sees fires from complete previous days (no look-ahead)."""
    d1 = daily.shift(1)
    d3 = daily.rolling(3, min_periods=3).sum().shift(1)
    feats = pd.DataFrame({
        "fire_count_1d": d1["count"], "fire_frp_1d": d1["frp"], "fire_upwind_1d": d1["upwind"],
        "fire_frp_3d": d3["frp"], "fire_upwind_3d": d3["upwind"],
    })
    feats = np.log1p(feats)
    return feats.reindex(index.normalize()).set_axis(index)


def impute_blh(weather: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """ERA5 on Open-Meteo has a boundary-layer-height gap (Jan-Jun 2024). Fill long gaps with a
    gradient-boosting regressor learned from the co-located surface weather and the clock."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.metrics import r2_score

    w = weather.copy()
    h, doy = w.index.hour, w.index.dayofyear
    X = w[["temperature_2m", "relative_humidity_2m", "dew_point_2m", "wind_speed_10m",
           "surface_pressure", "cloud_cover", "precipitation"]].copy()
    X["t_trend3"] = w["temperature_2m"].diff(3)
    X["hs"], X["hc"] = np.sin(2 * np.pi * h / 24), np.cos(2 * np.pi * h / 24)
    X["ds"], X["dc"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    y = w["boundary_layer_height"]
    known = y.notna() & X.notna().all(axis=1)
    if known.all():
        return w, {"imputed_hours": 0}
    cut = known[known].index[int(known.sum() * 0.8)]          # time-ordered holdout
    fit_mask, hold = known & (w.index < cut), known & (w.index >= cut)
    model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=C.SEED)
    model.fit(X[fit_mask], np.log1p(y[fit_mask]))
    r2 = r2_score(y[hold], np.expm1(model.predict(X[hold])))
    model.fit(X[known], np.log1p(y[known]))
    missing = y.isna() & X.notna().all(axis=1)
    w.loc[missing, "boundary_layer_height"] = np.expm1(model.predict(X[missing]))
    return w, {"imputed_hours": int(missing.sum()), "imputation_r2": round(float(r2), 3)}


def assemble(pm25: pd.Series, air: pd.DataFrame, weather: pd.DataFrame,
             fires_daily: pd.DataFrame | None = None) -> pd.DataFrame:
    """One clean hourly table: target, co-pollutants, raw weather (and fires)."""
    pm25 = pm25[(pm25 >= 0) & (pm25 <= 1500)].groupby(level=0).mean().sort_index()
    frame = weather[C.WEATHER_VARS].join(air[C.CO_POLLUTANTS], how="left")
    frame = frame.join(pm25.rename(C.TARGET), how="left")
    frame = frame[~frame.index.duplicated()].sort_index().asfreq("h")
    frame = frame.interpolate(limit=3, limit_area="inside")
    for col in C.CO_POLLUTANTS:          # CAMS occasionally returns small negative values
        if col in frame and col != "aerosol_optical_depth":
            frame[col] = frame[col].clip(lower=0)
    if fires_daily is not None:
        frame = frame.join(fires_to_hourly(fires_daily, frame.index))
    return frame


def load_history(pm25_folder: str | None = None, end: str | None = None):
    """Full training table plus metadata about where it came from."""
    end = end or (date.today() - pd.Timedelta(days=7)).isoformat()
    air = history_air(C.START, end)
    if pm25_folder:
        pm, source = openaq_pm25(pm25_folder), "openaq"
    else:
        pm, source = air["pm2_5"], "modelled"
    start = max(pd.Timestamp(C.START), pm.index.min()).date().isoformat()
    weather, blh_info = impute_blh(history_weather(C.START, end))
    fires, covered = history_fires(start, end)
    daily = daily_fire_features(fires, weather, covered)
    frame = assemble(pm, air, weather, daily)
    frame = frame.loc[start:end]
    meta = {"source": source, "start": start, "end": end, "blh": blh_info,
            "fires_covered_until": covered.date().isoformat() if covered is not None else None}
    return frame, meta
