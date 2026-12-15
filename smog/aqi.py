"""US EPA Air Quality Index from forecast concentrations.

Each pollutant gets a sub-index from its breakpoint table, using the averaging period the EPA
prescribes (PM: 24 h mean, O3: highest 8 h running mean, NO2: highest 1 h value). The AQI is the
largest sub-index and that pollutant is "dominant". Interpolation is continuous across the small
gaps in the official tables (e.g. 9.0 -> 9.1 µg/m³), which changes the index by < 1 point.
Simplification: above 200 ppb the EPA switches ozone to a 1-hour table; we keep the 8-hour one.
"""
from __future__ import annotations

import numpy as np

from . import config as C

INDEX_EDGES = [0, 50, 100, 150, 200, 300, 500]
CATEGORY_EDGES = [50, 100, 150, 200, 300]


def to_index_units(pollutant: str, ugm3):
    """µg/m³ -> the unit of the breakpoint table (ppb for gases)."""
    return np.asarray(ugm3, float) / C.UGM3_PER_PPB.get(pollutant, 1.0)


def sub_index(pollutant: str, conc_index_units):
    bps = C.AQI_BREAKPOINTS[pollutant]
    edges = [0.0] + [hi for _, hi in bps]
    c = np.clip(np.asarray(conc_index_units, float), 0, None)
    return np.where(c > edges[-1], 500.0, np.interp(c, edges, INDEX_EDGES))


def _rolling_max_mean(x, window):
    """Highest running mean of length `window` along the last axis."""
    k = np.ones(window) / window
    if x.ndim == 1:
        return np.convolve(x, k, mode="valid").max()
    return np.stack([np.convolve(row, k, mode="valid").max() for row in x])


def daily_sub_indices(conc: dict) -> dict:
    """conc: pollutant -> array (..., H) in µg/m³ for one forecast day. Returns sub-AQI per pollutant."""
    out = {}
    for pol, x in conc.items():
        x = to_index_units(pol, x)
        rule = C.AQI_AVERAGING[pol]
        if rule == "24h":
            v = x.mean(axis=-1)
        elif rule == "8h":
            v = _rolling_max_mean(x, 8)
        else:
            v = x.max(axis=-1)
        out[pol] = sub_index(pol, v)
    return out


def daily_aqi(conc: dict):
    """Overall daily AQI and the dominant pollutant (arrays if conc holds many forecasts)."""
    subs = daily_sub_indices(conc)
    pols = list(subs)
    stack = np.stack([subs[p] for p in pols], axis=0)
    idx = stack.argmax(axis=0)
    return stack.max(axis=0), np.asarray(pols)[idx], subs


def hourly_aqi(conc: dict):
    """Indicative hour-by-hour AQI (each hour's concentration against the tables)."""
    subs = {p: sub_index(p, to_index_units(p, x)) for p, x in conc.items()}
    pols = list(subs)
    stack = np.stack([subs[p] for p in pols], axis=0)
    return stack.max(axis=0), np.asarray(pols)[stack.argmax(axis=0)], subs


def category(aqi):
    """0 Good, 1 Moderate, 2 USG, 3 Unhealthy, 4 Very unhealthy, 5 Hazardous."""
    return np.digitize(np.asarray(aqi), CATEGORY_EDGES, right=True)


def band(aqi):
    """(name, colour, advice) for an AQI value."""
    _, name, color, advice = C.AQI_BANDS[int(category(aqi))]
    return name, color, advice
