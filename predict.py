"""Print the live 24-hour forecast and AQI in the terminal.      python predict.py [--model gru]"""
import argparse

import numpy as np
import pandas as pd

from smog import aqi as A
from smog import config as C
from smog import metrics as M
from smog.forecast import build_input, fetch_live, load_meta, load_models, run_models
from smog.models import NICE

p = argparse.ArgumentParser()
p.add_argument("--model", help="model key (default: best on validation)")
a = p.parse_args()

meta = load_meta()
T, PN = meta["targets"], C.POLLUTANT_NAMES
live = build_input(fetch_live(meta["source"]), meta)
if live.problems:
    raise SystemExit("No trustworthy forecast: " + "; ".join(live.problems))
fc = run_models(load_models(meta), live, meta)
key = a.model or meta["best"]
P = fc[key]
hours = pd.date_range(live.issue_time, periods=len(P), freq="h")
conc = {t: P[:, k] for k, t in enumerate(T)}
aqi, dom, subs = A.daily_aqi(conc)
aqi_h, dom_h, _ = A.hourly_aqi(conc)
lo, hi = M.conformal_interval(P, meta["conformal"][key], 0.8, meta["floors"]) if key in meta["conformal"] else (P, P)

print(f"\nLahore air-quality forecast from {hours[0]:%d %b %H:%M}  ({NICE[key]})")
print(f"US AQI for the next 24 h: {aqi:.0f}  ->  {A.band(aqi)[0]}   (dominant: {PN[str(dom)]})")
print("  " + "   ".join(f"{PN[t]} sub-AQI {subs[t]:.0f}" for t in T))
print(f"Advice: {A.band(aqi)[2]}\n")
print(" hour  " + "".join(f"{PN[t]:>16}" for t in T) + "   AQI")
for h, t0 in enumerate(hours):
    cells = "".join(f"{P[h, k]:6.0f} ({lo[h, k]:3.0f}-{hi[h, k]:3.0f})" for k in range(len(T)))
    print(f"{t0:%H:%M}  {cells}   {aqi_h[h]:4.0f} {'#' * int(aqi_h[h] / 10)}")
print("\n(µg/m³, 80% interval in brackets)")
print("Other models (AQI): " + ", ".join(
    f"{NICE[k]} {A.daily_aqi({t: v[:, j] for j, t in enumerate(T)})[0]:.0f}" for k, v in fc.items() if k != key))
