"""Live inference: fetch the latest data, build one window exactly like training, run every model."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd

from . import config as C
from . import data
from .baselines import persistence, seasonal_naive
from .features import Scaler, Windows, engineer


def load_meta() -> dict:
    return json.load(open(C.ARTIFACTS / "meta.json"))


def load_models(meta: dict) -> dict:
    import keras
    from . import models  # noqa: F401  registers custom layers

    out = {}
    for name in meta["deep_models"]:
        path = C.MODELS_DIR / f"{name}.keras"
        if path.exists():
            out[name] = keras.models.load_model(path)
    for name in meta["classical_models"]:
        path = C.MODELS_DIR / f"{name}.joblib"
        if path.exists():
            out[name] = joblib.load(path)
    return out


@dataclass
class LiveInput:
    window: Windows
    issue_time: pd.Timestamp
    history: pd.DataFrame         # raw recent hours (for plotting)
    future_weather: pd.DataFrame  # raw NWP forecast for the forecast hours
    data_age_hours: float
    problems: list


def fetch_live(source: str) -> pd.DataFrame:
    air = data.live_air(past_days=7)
    weather = data.live_weather(past_days=7)
    if source == "modelled":
        pm = air["pm2_5"]
    else:
        pm = data.live_openaq_pm25(os.environ["OPENAQ_SENSOR_ID"], os.environ["OPENAQ_API_KEY"])
    return data.assemble(pm, air, weather)


def build_input(frame: pd.DataFrame, meta: dict, now: pd.Timestamp | None = None) -> LiveInput:
    L, H = meta["lookback"], meta["horizon"]
    now = (now or pd.Timestamp.now(tz=C.TZ).tz_localize(None)).floor("h")
    observed = frame.loc[:now, C.TARGET].dropna()
    if observed.empty:
        raise ValueError("No recent PM2.5 observations.")
    last = observed.index[-1]
    t0 = last + pd.Timedelta(hours=1)
    feats = engineer(frame)
    scaler = Scaler(meta["scaler"]["mean"], meta["scaler"]["std"])
    cols = list(dict.fromkeys(meta["past_cols"] + meta["future_cols"]))
    scaled = scaler.transform(feats[cols])
    past = scaled.loc[t0 - pd.Timedelta(hours=L): t0 - pd.Timedelta(hours=1), meta["past_cols"]]
    fut = scaled.loc[t0: t0 + pd.Timedelta(hours=H - 1), meta["future_cols"]]
    problems = []
    if len(past) < L or past.isna().any().any():
        problems.append(f"history incomplete ({past.notna().all(axis=1).sum()}/{L} complete hours)")
    if len(fut) < H or fut.isna().any().any():
        problems.append("weather forecast for the next 24 h is incomplete")
    age = (now - last) / pd.Timedelta(hours=1)
    if age > 6:
        problems.append(f"latest PM2.5 reading is {age:.0f} h old")
    K = len(meta.get("targets", [C.TARGET]))
    w = Windows(past.to_numpy("float32")[None], fut.to_numpy("float32")[None], np.zeros((1, H, K), "float32"),
                pd.DatetimeIndex([t0]), meta["past_cols"], meta["future_cols"])
    hist = frame.loc[t0 - pd.Timedelta(hours=L): last]            # includes all target pollutants
    fw = frame.loc[t0: t0 + pd.Timedelta(hours=H - 1), C.WEATHER_VARS]
    return LiveInput(w, t0, hist, fw, age, problems)


def run_models(models: dict, live: LiveInput, meta: dict) -> dict:
    """Forecast from every model (µg/m³, shape (H, K) for the K target pollutants),
    plus baselines and the ensemble."""
    w = live.window
    scaler = Scaler(meta["scaler"]["mean"], meta["scaler"]["std"])
    out = {"persistence": persistence(w, scaler)[0], "seasonal_naive": seasonal_naive(w, scaler)[0]}
    y_mean, y_std = np.asarray(meta["y_mean"]), np.asarray(meta["y_std"])
    for name, m in models.items():
        if name in meta["deep_models"]:
            p = m.predict([w.Xp, w.Xf], verbose=0) * y_std + y_mean
            out[name] = np.clip(p[0], 0, None)
        else:
            out[name] = m.predict(w)[0]
    members = [n for n in meta["ensemble_members"] if n in out]
    if members:
        out["ensemble"] = np.mean([out[n] for n in members], axis=0)
    return out


def best_hours(values: np.ndarray, times: pd.DatetimeIndex, span: int = 3, daytime=(6, 21)):
    """Cleanest `span`-hour block in daylight hours - practical advice for outdoor plans."""
    best, best_val = None, np.inf
    for i in range(len(values) - span + 1):
        if not all(daytime[0] <= t.hour <= daytime[1] for t in times[i:i + span]):
            continue
        v = values[i:i + span].mean()
        if v < best_val:
            best, best_val = i, v
    return (times[best], times[best + span - 1], best_val) if best is not None else None
