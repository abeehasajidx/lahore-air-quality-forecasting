"""Feature engineering and supervised windowing.

Each sample issued at hour t has
  past    X_p[t] : hours t-L .. t-1, every past feature          (L x F_p)
  future  X_f[t] : hours t .. t+H-1, known covariates only        (H x F_f)
                   (weather that an NWP forecast provides + the clock; never pollution)
  target  Y[t]   : the K target pollutants at hours t .. t+H-1    (H x K)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

from . import config as C


def engineer(frame: pd.DataFrame) -> pd.DataFrame:
    """Raw hourly table -> model-ready (unscaled) features. Same code for training and live."""
    f = pd.DataFrame(index=frame.index)
    for col in [C.TARGET] + C.CO_POLLUTANTS + C.WEATHER_VARS:
        if col in frame:
            f[col] = frame[col]
    rad = np.radians(frame["wind_direction_10m"])
    # meteorological convention: direction the wind blows FROM
    f["wind_u"] = -frame["wind_speed_10m"] * np.sin(rad)
    f["wind_v"] = -frame["wind_speed_10m"] * np.cos(rad)
    # ventilation coefficient (m^2/s): how fast the boundary layer flushes pollution out
    f["ventilation"] = frame["wind_speed_10m"] / 3.6 * frame["boundary_layer_height"]
    for col in C.LOG_VARS:
        if col in f:
            f[col] = np.log1p(f[col].clip(lower=0))
    idx = frame.index
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * idx.hour / 24), np.cos(2 * np.pi * idx.hour / 24)
    f["doy_sin"] = np.sin(2 * np.pi * idx.dayofyear / 365.25)
    f["doy_cos"] = np.cos(2 * np.pi * idx.dayofyear / 365.25)
    f["dow_sin"], f["dow_cos"] = np.sin(2 * np.pi * idx.dayofweek / 7), np.cos(2 * np.pi * idx.dayofweek / 7)
    for col in C.FIRE_FEATS:
        if col in frame:
            f[col] = frame[col]          # already log-scaled and lagged in data.py
    return f.drop(columns=["wind_direction_10m"])


def columns(groups_off: tuple[str, ...] = (), fires: bool = False) -> tuple[list[str], list[str]]:
    """Past and future column lists, optionally with whole feature groups removed."""
    past = (["pm25"] + C.CO_POLLUTANTS + C.WEATHER_FEATS + C.TIME_FEATS + (C.FIRE_FEATS if fires else []))
    for g in groups_off:
        if C.GROUPS.get(g):
            past = [c for c in past if c not in C.GROUPS[g]]
    future = C.WEATHER_FEATS + C.TIME_FEATS
    if "future_weather" in groups_off:
        future = list(C.TIME_FEATS)
    if "time" in groups_off and "future_weather" not in groups_off:
        future = [c for c in future if c not in C.TIME_FEATS]
    return past, future


@dataclass
class Scaler:
    """Per-column standardisation; JSON-serialisable so the app needs no pickles."""
    mean: dict = field(default_factory=dict)
    std: dict = field(default_factory=dict)

    @classmethod
    def fit(cls, f: pd.DataFrame) -> "Scaler":
        return cls(f.mean().to_dict(), f.std().replace(0, 1).fillna(1).to_dict())

    def transform(self, f: pd.DataFrame) -> pd.DataFrame:
        cols = list(f.columns)
        return (f - pd.Series(self.mean)[cols]) / pd.Series(self.std)[cols]


@dataclass
class Windows:
    Xp: np.ndarray
    Xf: np.ndarray
    Y: np.ndarray
    times: pd.DatetimeIndex
    past_cols: list
    future_cols: list

    def subset(self, mask) -> "Windows":
        return Windows(self.Xp[mask], self.Xf[mask], self.Y[mask], self.times[mask],
                       self.past_cols, self.future_cols)

    def __len__(self):
        return len(self.Y)


def make_windows(scaled: pd.DataFrame, target, past_cols, future_cols,
                 lookback: int = C.LOOKBACK, horizon: int = C.HORIZON) -> Windows:
    """Vectorised sliding windows; drops any sample with a missing value anywhere.
    `target` is a DataFrame (K pollutants -> Y is N x H x K) or a Series (Y is N x H x 1)."""
    P = scaled[past_cols].to_numpy("float32")
    F = scaled[future_cols].to_numpy("float32")
    y = target.to_frame() if isinstance(target, pd.Series) else target
    y = y.to_numpy("float32")
    n = len(scaled) - lookback - horizon + 1
    # windows starting at i cover rows i .. i+lookback-1 ; issue time is row i+lookback
    pw = sliding_window_view(P, (lookback, P.shape[1]))[:n, 0]
    fw = sliding_window_view(F, (horizon, F.shape[1]))[lookback:lookback + n, 0]
    yw = sliding_window_view(y, (horizon, y.shape[1]))[lookback:lookback + n, 0]
    ok = ~(np.isnan(pw).any(axis=(1, 2)) | np.isnan(fw).any(axis=(1, 2)) | np.isnan(yw).any(axis=(1, 2)))
    times = scaled.index[lookback:lookback + n][ok]
    return Windows(np.ascontiguousarray(pw[ok]), np.ascontiguousarray(fw[ok]),
                   np.ascontiguousarray(yw[ok]), times, list(past_cols), list(future_cols))


def time_split(times: pd.DatetimeIndex, train=0.70, val=0.15, gap_hours: int = C.HORIZON, cuts=None):
    """Chronological split. A gap of one horizon keeps target windows from straddling splits.
    Pass `cuts` to reuse the exact boundaries of another run (fair ablations)."""
    c1, c2 = cuts or (times[int(len(times) * train)], times[int(len(times) * (train + val))])
    gap = pd.Timedelta(hours=gap_hours)
    tr = np.asarray(times <= c1 - gap)
    va = np.asarray((times >= c1) & (times <= c2 - gap))
    te = np.asarray(times >= c2)
    return tr, va, te, (c1, c2)


def prepare(frame: pd.DataFrame, past_cols, future_cols, lookback=C.LOOKBACK, cuts=None, targets=None):
    """Engineer, scale with training-period statistics only, window and split."""
    targets = targets or C.TARGETS
    feats = engineer(frame)
    all_cols = list(dict.fromkeys(past_cols + future_cols))
    # first pass to find the split boundary (scaling does not change NaN positions)
    raw = make_windows(feats[all_cols].astype("float32"), frame[targets], past_cols, future_cols, lookback)
    _, _, _, (c1, c2) = time_split(raw.times, cuts=cuts)
    del raw
    scaler = Scaler.fit(feats.loc[feats.index < c1, all_cols])
    w = make_windows(scaler.transform(feats[all_cols]), frame[targets], past_cols, future_cols, lookback)
    tr, va, te, cuts = time_split(w.times, cuts=(c1, c2))
    return w, (tr, va, te), cuts, scaler
