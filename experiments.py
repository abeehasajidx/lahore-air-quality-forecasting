"""Ablation studies on the best deep architecture (run after train.py).

    python experiments.py                         # all studies
    python experiments.py --studies fires         # one study
    python experiments.py --arch gru              # force an architecture

Studies (every variant in a study is trained and scored on exactly the same hours)
  regularisation  v1 recipe (first run, overfitted) vs v2 recipe (noise, feature dropout, AdamW...)
  multitask       PM2.5 alone vs PM2.5 + PM10 + O3 + NO2 learned jointly
  features        remove one input group at a time
  lookback        24 / 48 / 72 / 168 hours of history (not in the default set: flat in v1)
  fires           NASA FIRMS crop-fire features on vs off. The keyless yearly archive ends on
                  31 Dec of the last complete year, so this study uses data up to that date only.
Variants train for --epochs (default 20) to keep the whole set to a few hours; the regularisation
study uses the full config.EPOCHS because v2 converges slowly. Results are appended to artifacts/ablations.csv as each run finishes.
"""
from __future__ import annotations

import argparse
import json
import time

import keras
import numpy as np
import pandas as pd

from smog import config as C
from smog import metrics as M
from smog.data import load_history
from smog.features import columns, prepare
from smog.models import BUILDERS, NICE, build, fit, predict

OUT = C.ARTIFACTS / "ablations.csv"
ORDER = {"regularisation": 0, "multitask": 1, "features": 2, "lookback": 3, "fires": 4}


def reference_cuts(frame):
    """Split boundaries shared by every variant of a study (taken from the 72 h setup)."""
    past, fut = columns()
    return prepare(frame, past, fut)[2]


def run(arch, frame, past_cols, future_cols, lookback, epochs, cuts, targets=None, recipe=C.RECIPE):
    keras.utils.set_random_seed(C.SEED)
    targets = targets or C.TARGETS
    w, (tr, va, te), _, _ = prepare(frame, past_cols, future_cols, lookback, cuts=cuts, targets=targets)
    first = frame.index[0] + pd.Timedelta(hours=168)
    tr, va, te = (m & np.asarray(w.times >= first) for m in (tr, va, te))
    train, val, test = w.subset(tr), w.subset(va), w.subset(te)
    y_mean, y_std = train.Y.mean(axis=(0, 1)), train.Y.std(axis=(0, 1))
    model = build(arch, lookback, len(past_cols), C.HORIZON, len(future_cols), len(targets), recipe)
    t0 = time.time()
    hist = fit(model, train, val, y_mean, y_std, epochs=epochs, recipe=recipe, verbose=0)
    P = predict(model, test, y_mean, y_std)
    pm = M.summarize(test.Y[:, :, 0], P[:, :, 0], test.times)        # PM2.5 is always target 0
    row = {"pm25_MAE": pm["hourly_MAE"], "pm25_RMSE": pm["hourly_RMSE"], "pm25_24h_MAE": pm["24h_MAE"],
           "pm25_smog_MAE": pm.get("smog_MAE", np.nan),
           "nMAE_all": M.normalised_mae(test.Y, P, y_std) if len(targets) > 1 else np.nan,
           "n_test": len(test), "epochs": len(hist["loss"]), "best_epoch": int(np.argmin(hist["val_loss"])) + 1,
           "seconds": round(time.time() - t0), "params": model.count_params()}
    return row, hist


def record(row):
    df = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame()
    if len(df) and "pm25_MAE" not in df:          # results from an older format
        df = pd.DataFrame()
    if len(df):
        df = df[~((df["study"] == row["study"]) & (df["variant"] == row["variant"]))]
    df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    df["_o"], df["_r"] = df["study"].map(ORDER), (df["role"] != "baseline")
    df = df.sort_values(["_o", "_r", "pm25_MAE"]).drop(columns=["_o", "_r"])
    base = df[df.role == "baseline"].set_index("study")["pm25_MAE"]
    df["delta_vs_baseline"] = df["pm25_MAE"] - df["study"].map(base)
    df.round(4).to_csv(OUT, index=False)
    print(f"  {row['study']:>14} | {row['variant']:<38} PM2.5 MAE {row['pm25_MAE']:.2f}  smog "
          f"{row['pm25_smog_MAE']:.2f}  best epoch {row['best_epoch']}/{row['epochs']} ({row['seconds']}s)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--studies", nargs="+", default=["regularisation", "multitask", "features", "fires"],
                   choices=list(ORDER))
    p.add_argument("--arch", choices=list(BUILDERS))
    p.add_argument("--epochs", type=int, default=20)
    a = p.parse_args()
    meta = json.load(open(C.ARTIFACTS / "meta.json")) if (C.ARTIFACTS / "meta.json").exists() else {}
    arch = a.arch or meta.get("best_deep", "gru")
    print(f"Ablations with {NICE[arch]}", flush=True)
    frame, info = load_history(meta.get("pm25_folder"), end=meta.get("end"))
    cuts = reference_cuts(frame)
    past, fut = columns()

    if "regularisation" in a.studies:
        curves = {"arch": arch}
        for recipe in ("v2", "v1"):
            row, hist = run(arch, frame, past, fut, C.LOOKBACK, C.EPOCHS, cuts, recipe=recipe)
            curves[recipe] = hist
            record({"study": "regularisation", "variant": f"recipe {recipe}" + (" (current)" if recipe == C.RECIPE else ""),
                    "role": "baseline" if recipe == C.RECIPE else "variant", **row})
        json.dump(curves, open(C.ARTIFACTS / "regularisation_curves.json", "w"))

    if "multitask" in a.studies:
        for label, targets in (("4 pollutants jointly (multi-task)", C.TARGETS), ("PM2.5 only (single-task)", ["pm25"])):
            row, _ = run(arch, frame, past, fut, C.LOOKBACK, a.epochs, cuts, targets=targets)
            record({"study": "multitask", "variant": label, "role": "baseline" if len(targets) > 1 else "variant", **row})

    if "features" in a.studies:
        variants = [("All inputs", ()), ("- PM2.5 history", ("pm25_history",)),
                    ("- co-pollutants (CAMS)", ("co_pollutants",)), ("- past weather", ("weather_past",)),
                    ("- future weather forecast", ("future_weather",)), ("- calendar features", ("time",))]
        for label, off in variants:
            pc, fc = columns(off)
            row, _ = run(arch, frame, pc, fc, C.LOOKBACK, a.epochs, cuts)
            record({"study": "features", "variant": label, "role": "baseline" if not off else "variant", **row})

    if "lookback" in a.studies:
        for L in (24, 48, 72, 168):
            row, _ = run(arch, frame, past, fut, L, a.epochs, cuts)
            record({"study": "lookback", "variant": f"{L} hours", "role": "baseline" if L == C.LOOKBACK else "variant", **row})

    if "fires" in a.studies:
        end = info.get("fires_covered_until")
        if not end:
            print("No fire archive available - skipping fire study.")
        else:
            sub = frame.loc[:end]
            sub_cuts = reference_cuts(sub)
            for label, fires in (("Without fire features", False), ("With fire features", True)):
                pc, fc = columns(fires=fires)
                row, _ = run(arch, sub, pc, fc, C.LOOKBACK, a.epochs, sub_cuts)
                record({"study": "fires", "variant": f"{label} (to {end})",
                        "role": "baseline" if not fires else "variant", **row})

    from smog import figures
    figures.ablation_figures()
    print(pd.read_csv(OUT).to_string(index=False))


if __name__ == "__main__":
    main()
