"""Correctness tests for the parts where forecasting projects usually go wrong: alignment and leakage.

    python -m pytest -q
"""
import numpy as np
import pandas as pd
import pytest

from smog import config as C
from smog import metrics as M
from smog.data import daily_fire_features, fires_to_hourly
from smog.features import Scaler, columns, make_windows, time_split


def toy_frame(hours=400):
    idx = pd.date_range("2024-01-01", periods=hours, freq="h")
    return pd.DataFrame({"a": np.arange(hours, dtype=float), "f": np.arange(hours, dtype=float) * 10}, index=idx)


def test_windows_align_past_future_and_target():
    f = toy_frame()
    target = pd.Series(np.arange(len(f), dtype=float), index=f.index)
    w = make_windows(f, target, ["a"], ["f"], lookback=72, horizon=24)
    i = 5
    t = w.times[i]
    row = f.index.get_loc(t)
    # past ends one hour before the issue time, future and target start at the issue time
    assert w.Xp[i, -1, 0] == row - 1 and w.Xp[i, 0, 0] == row - 72
    assert w.Xf[i, 0, 0] == row * 10 and w.Xf[i, -1, 0] == (row + 23) * 10
    assert w.Y.shape[2] == 1 and w.Y[i, 0, 0] == row and w.Y[i, -1, 0] == row + 23


def test_windows_multi_target():
    f = toy_frame()
    targets = pd.DataFrame({"x": np.arange(len(f), dtype=float), "y": -np.arange(len(f), dtype=float)}, index=f.index)
    w = make_windows(f, targets, ["a"], ["f"], 72, 24)
    row = f.index.get_loc(w.times[3])
    assert w.Y.shape[1:] == (24, 2)
    assert w.Y[3, 0, 0] == row and w.Y[3, 5, 1] == -(row + 5)


def test_windows_drop_samples_with_gaps():
    f = toy_frame()
    f.iloc[200, 0] = np.nan
    target = pd.Series(np.arange(len(f), dtype=float), index=f.index)
    w = make_windows(f, target, ["a"], ["f"], 72, 24)
    assert not np.isnan(w.Xp).any()
    gap_t = f.index[200]
    assert not any((w.times > gap_t) & (w.times <= gap_t + pd.Timedelta(hours=72)))


def test_split_is_chronological_with_gap():
    times = pd.date_range("2023-01-01", periods=5000, freq="h")
    tr, va, te, (c1, c2) = time_split(times)
    assert times[tr].max() + pd.Timedelta(hours=C.HORIZON) <= times[va].min()
    assert times[va].max() + pd.Timedelta(hours=C.HORIZON) <= times[te].min()
    assert not (tr & va).any() and not (va & te).any()


def test_fire_features_use_only_previous_days():
    weather = pd.DataFrame({"wind_direction_10m": 90.0, "wind_speed_10m": 5.0},
                           index=pd.date_range("2024-11-01", periods=24 * 6, freq="h"))
    # a single fire on 3 Nov (UTC 06:00 = 11:00 local), 100 km east of Lahore
    fires = pd.DataFrame({"latitude": [C.LAT], "longitude": [C.LON + 1.05], "acq_date": ["2024-11-03"],
                          "acq_time": [600], "frp": [50.0], "confidence": [80]})
    daily = daily_fire_features(fires, weather, pd.Timestamp("2024-12-31"))
    hourly = fires_to_hourly(daily, weather.index)
    assert (hourly.loc["2024-11-03", "fire_count_1d"] == 0).all()        # not visible on the same day
    assert (hourly.loc["2024-11-04", "fire_count_1d"] > 0).all()         # visible the next day
    assert (hourly.loc["2024-11-04", "fire_upwind_1d"] > 0).all()        # wind from the east -> upwind


def test_fire_features_missing_after_archive_end():
    weather = pd.DataFrame({"wind_direction_10m": 0.0, "wind_speed_10m": 1.0},
                           index=pd.date_range("2025-12-29", periods=24 * 6, freq="h"))
    empty = pd.DataFrame(columns=["latitude", "longitude", "acq_date", "acq_time", "frp", "confidence"])
    daily = daily_fire_features(empty, weather, pd.Timestamp("2025-12-31"))
    assert daily.loc["2025-12-30", "count"] == 0 and np.isnan(daily.loc["2026-01-02", "count"])


def test_scaler_roundtrip():
    f = toy_frame()
    s = Scaler.fit(f)
    z = s.transform(f)
    assert np.allclose(z.mean(), 0, atol=1e-9) and np.allclose(z.std(), 1, atol=1e-9)


def test_feature_groups_remove_columns():
    past, fut = columns(("co_pollutants",))
    assert not set(C.CO_POLLUTANTS) & set(past)
    past, fut = columns(("future_weather",))
    assert fut == C.TIME_FEATS
    past, _ = columns(fires=True)
    assert set(C.FIRE_FEATS) <= set(past)


def test_event_scores():
    y = np.array([10, 60, 70, 20, 130])
    p = np.array([60, 70, 20, 10, 140])
    s = M.event_scores(y, p, 55.4)
    assert (s["hits"], s["misses"], s["false_alarms"]) == (2, 1, 1)
    assert s["CSI"] == pytest.approx(0.5)


def test_conformal_coverage_on_exchangeable_data():
    rng = np.random.default_rng(0)
    P = rng.uniform(20, 200, size=(4000, 24, 2))
    Y = P * (1 + rng.normal(0, 0.2, size=P.shape))
    q = M.conformal_fit(Y[:2000], P[:2000], (0.8, 0.95), floor=[10.0, 5.0])
    for lvl in (0.8, 0.95):
        lo, hi = M.conformal_interval(P[2000:], q, lvl, [10.0, 5.0])
        assert abs(M.coverage(Y[2000:], lo, hi) - lvl) < 0.02


def test_diebold_mariano_detects_better_model():
    rng = np.random.default_rng(1)
    e_good, e_bad = rng.normal(0, 1, 3000), rng.normal(0, 2, 3000)
    stat, p = M.diebold_mariano(e_good, e_bad, h=24)
    assert stat < 0 and p < 0.01
    stat, p = M.diebold_mariano(e_good, rng.normal(0, 1, 3000), h=24)
    assert p > 0.01


def test_aqi_category_edges():
    assert list(M.category([9.0, 9.1, 35.4, 55.5, 300])) == [0, 1, 1, 3, 5]


def test_aqi_matches_epa_reference_points():
    from smog import aqi as A
    assert A.sub_index("pm25", 35.4) == pytest.approx(100)
    assert A.sub_index("pm25", 125.4) == pytest.approx(200)
    assert A.sub_index("pm10", 154) == pytest.approx(100)
    assert A.sub_index("nitrogen_dioxide", 100) == pytest.approx(100)
    assert A.sub_index("ozone", 70) == pytest.approx(100)
    assert A.to_index_units("ozone", 196.0) == pytest.approx(100.0)     # 196 µg/m³ O3 = 100 ppb


def test_daily_aqi_uses_correct_averaging_and_picks_dominant():
    from smog import aqi as A
    pm = np.full(24, 60.0)                       # 24 h mean 60 -> Unhealthy (~153)
    o3 = np.zeros(24); o3[10:18] = 70 * 1.96     # one 8 h block at 70 ppb -> AQI 100
    no2 = np.full(24, 10.0); no2[5] = 100 * 1.88 # 1 h peak of 100 ppb -> AQI 100
    aqi, dom, subs = A.daily_aqi({"pm25": pm, "ozone": o3, "nitrogen_dioxide": no2})
    assert dom == "pm25" and 150 < aqi < 160
    assert subs["ozone"] == pytest.approx(100) and subs["nitrogen_dioxide"] == pytest.approx(100)
    assert A.band(aqi)[0] == "Unhealthy"


def test_baselines_are_multi_pollutant():
    from smog.baselines import persistence, seasonal_naive
    from smog.features import Windows
    cols = list(C.TARGETS)
    Xp = np.random.default_rng(0).normal(size=(3, 72, len(cols))).astype("float32")
    sc = Scaler({c: 0.0 for c in cols}, {c: 1.0 for c in cols})
    w = Windows(Xp, np.zeros((3, 24, 1), "float32"), np.zeros((3, 24, len(cols)), "float32"),
                pd.date_range("2024-01-01", periods=3, freq="h"), cols, ["x"])
    assert persistence(w, sc).shape == (3, 24, 4) and seasonal_naive(w, sc).shape == (3, 24, 4)
    k = cols.index("ozone")                       # ozone is not log-transformed
    assert np.allclose(seasonal_naive(w, sc)[:, :, k], Xp[:, -24:, k])


def test_models_output_shape():
    keras = pytest.importorskip("keras")
    from smog.models import BUILDERS, build
    xp, xf = np.zeros((2, 48, 5), "float32"), np.zeros((2, 24, 3), "float32")
    for name in BUILDERS:
        for recipe in C.RECIPES:
            assert build(name, 48, 5, 24, 3, 4, recipe).predict([xp, xf], verbose=0).shape == (2, 24, 4)
