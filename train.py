"""Train and evaluate every model on four pollutants, then write everything the dashboard and
report need.

    python train.py                       # full run (~1.5-2 h on a laptop CPU)
    python train.py --quick               # 2-epoch smoke test on a data subset
    python train.py --models gru lstm     # only some deep models
    python train.py --recipe v1           # the original (un-regularised) training recipe
    python train.py --pm25 data/pm25      # ground-sensor PM2.5 from the OpenAQ archive
"""
from __future__ import annotations

import argparse
import json
import time

import joblib
import keras
import numpy as np
import pandas as pd

from smog import aqi as A
from smog import config as C
from smog import explain, metrics as M
from smog.baselines import GBM_BACKEND, GBMForecaster, RidgeForecaster, persistence, seasonal_naive
from smog.data import load_history
from smog.features import columns, prepare
from smog.models import BUILDERS, NICE, build, fit, predict

T = C.TARGETS
PN = C.POLLUTANT_NAMES


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--models", nargs="+", default=list(BUILDERS), choices=list(BUILDERS))
    p.add_argument("--pm25", help="folder of OpenAQ .csv.gz files (ground-sensor mode)")
    p.add_argument("--epochs", type=int, default=C.EPOCHS)
    p.add_argument("--recipe", default=C.RECIPE, choices=list(C.RECIPES))
    p.add_argument("--quick", action="store_true", help="tiny run to check the pipeline end to end")
    p.add_argument("--no-gbm", action="store_true", help="skip the (slowest) classical baseline")
    return p.parse_args()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def daily_aqi(P, idx):
    """Overall AQI + dominant pollutant for the forecasts issued at `idx`."""
    return A.daily_aqi({t: P[idx][:, :, k] for k, t in enumerate(T)})


def main():
    a = parse()
    keras.utils.set_random_seed(C.SEED)
    for d in (C.ARTIFACTS, C.MODELS_DIR, C.FIG_DIR):
        d.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ data
    log("Loading data (downloads are cached in data/raw)...")
    frame, meta = load_history(a.pm25)
    if a.quick:
        frame = frame.loc["2024-06-01":"2025-06-30"]
        a.epochs = 2
    past_cols, future_cols = columns(fires=False)   # fire archive stops a year early; see experiments.py
    w, (tr, va, te), cuts, scaler = prepare(frame, past_cols, future_cols)
    train, val, test = w.subset(tr), w.subset(va), w.subset(te)
    y_mean, y_std = train.Y.mean(axis=(0, 1)), train.Y.std(axis=(0, 1))
    floors = M.floors_for(train.Y)
    log(f"Windows: train {len(train)}, val {len(val)}, test {len(test)} | past {len(past_cols)} x {C.LOOKBACK} h, "
        f"future {len(future_cols)} x {C.HORIZON} h -> {len(T)} pollutants x {C.HORIZON} h | recipe {a.recipe}")

    # ------------------------------------------------------------------ models
    pv, pt, histories, train_secs, params = {}, {}, {}, {}, {}
    for name, fn in [("persistence", persistence), ("seasonal_naive", seasonal_naive)]:
        pv[name], pt[name] = fn(val, scaler), fn(test, scaler)

    classical = [RidgeForecaster()] + ([] if a.no_gbm else [GBMForecaster()])
    for m in classical:
        t0 = time.time()
        log(f"Fitting {NICE[m.name]}{' (' + GBM_BACKEND + ')' if m.name == 'gbm' else ''}...")
        m.fit(train, val)
        train_secs[m.name] = time.time() - t0
        pv[m.name], pt[m.name] = m.predict(val), m.predict(test)
        joblib.dump(m, C.MODELS_DIR / f"{m.name}.joblib", compress=3)

    for name in a.models:
        keras.utils.set_random_seed(C.SEED)
        log(f"Training {NICE[name]}...")
        model = build(name, C.LOOKBACK, len(past_cols), C.HORIZON, len(future_cols), len(T), a.recipe)
        params[name] = int(model.count_params())
        t0 = time.time()
        histories[name] = fit(model, train, val, y_mean, y_std, epochs=a.epochs, recipe=a.recipe)
        train_secs[name] = time.time() - t0
        model.save(C.MODELS_DIR / f"{name}.keras")
        pv[name], pt[name] = predict(model, val, y_mean, y_std), predict(model, test, y_mean, y_std)
        best_ep = int(np.argmin(histories[name]["val_loss"])) + 1
        log(f"  {NICE[name]}: val nMAE {M.normalised_mae(val.Y, pv[name], y_std):.4f}, PM2.5 MAE "
            f"{np.abs(pv[name] - val.Y)[:, :, 0].mean():.2f}  ({train_secs[name]:.0f}s, best epoch {best_ep} "
            f"of {len(histories[name]['loss'])})")

    # ------------------------------------------------------------------ ensemble + model selection
    learned = [n for n in pv if n not in ("persistence", "seasonal_naive")]
    val_score = {n: M.normalised_mae(val.Y, pv[n], y_std) for n in pv}   # unit-free, all pollutants
    members = sorted(learned, key=val_score.get)[:3]
    pv["ensemble"] = np.mean([pv[n] for n in members], axis=0)
    pt["ensemble"] = np.mean([pt[n] for n in members], axis=0)
    val_score["ensemble"] = M.normalised_mae(val.Y, pv["ensemble"], y_std)
    best = min(val_score, key=val_score.get)                    # chosen on validation, never on test
    best_dl = min(a.models, key=val_score.get)
    log(f"Ensemble members: {members}. Best on validation: {best}; best deep model: {best_dl}")

    # ------------------------------------------------------------------ evaluation
    rows = []
    for n, P in pt.items():
        for k, t in enumerate(T):
            r = {"key": n, "Model": NICE[n], "pollutant": t, "Pollutant": PN[t],
                 **M.summarize(test.Y[:, :, k], P[:, :, k], test.times)}
            rows.append(r)
    table = pd.DataFrame(rows)
    pers = table[table.key == "persistence"].set_index("pollutant")["hourly_MAE"]
    table["skill_vs_persistence"] = 1 - table["hourly_MAE"] / table["pollutant"].map(pers)
    table["test_nMAE"] = table["key"].map({n: M.normalised_mae(test.Y, P, y_std) for n, P in pt.items()})
    table["val_nMAE"] = table["key"].map(val_score)
    table["params"], table["train_s"] = table["key"].map(params), table["key"].map(train_secs)
    table.sort_values(["pollutant", "hourly_MAE"]).round(4).to_csv(C.ARTIFACTS / "metrics.csv", index=False)

    ph = [{"Model": NICE[n], "key": n, "pollutant": t, "hours_ahead": h + 1, "MAE": v}
          for n, P in pt.items() for k, t in enumerate(T)
          for h, v in enumerate(M.per_horizon_mae(test.Y[:, :, k], P[:, :, k]))]
    pd.DataFrame(ph).round(3).to_csv(C.ARTIFACTS / "per_horizon.csv", index=False)

    # daily warnings: one forecast per day issued at midnight
    daily = M.daily_issues(test.times)
    aqi_obs, dom_obs, _ = daily_aqi(test.Y, daily)
    ev, aq = [], []
    for n, P in pt.items():
        aqi_fc, dom_fc, _ = daily_aqi(P, daily)
        pm_y, pm_p = test.Y[daily][:, :, 0].mean(1), P[daily][:, :, 0].mean(1)
        for label, thr in C.EVENT_THRESHOLDS.items():
            ev.append({"key": n, "Model": NICE[n], "Threshold": f"PM2.5 {label}", **M.event_scores(pm_y, pm_p, thr)})
        for label, thr in C.AQI_EVENT_THRESHOLDS.items():
            ev.append({"key": n, "Model": NICE[n], "Threshold": label, **M.event_scores(aqi_obs, aqi_fc, thr)})
        cy, cp = A.category(aqi_obs), A.category(aqi_fc)
        aq.append({"key": n, "Model": NICE[n], "AQI_MAE": float(np.abs(aqi_fc - aqi_obs).mean()),
                   "AQI_bias": float((aqi_fc - aqi_obs).mean()),
                   "category_accuracy": float((cy == cp).mean()), "within_one_category": float((abs(cy - cp) <= 1).mean()),
                   "dominant_pollutant_accuracy": float((dom_fc == dom_obs).mean())})
    pd.DataFrame(ev).round(4).to_csv(C.ARTIFACTS / "events.csv", index=False)
    pd.DataFrame(aq).sort_values("AQI_MAE").round(4).to_csv(C.ARTIFACTS / "aqi.csv", index=False)
    names = [b[1] for b in C.AQI_BANDS]
    aqi_best, _, _ = daily_aqi(pt[best], daily)
    cm = pd.crosstab(pd.Categorical([names[i] for i in A.category(aqi_obs)], names),
                     pd.Categorical([names[i] for i in A.category(aqi_best)], names), dropna=False)
    cm.index.name, cm.columns.name = "Observed", "Forecast"
    cm.to_csv(C.ARTIFACTS / "confusion.csv")
    json.dump(pd.Series(dom_obs).map(PN).value_counts().to_dict(), open(C.ARTIFACTS / "dominant.json", "w"))

    dm = []
    for k, t in enumerate(T):
        err_best = pt[best][:, :, k].mean(1) - test.Y[:, :, k].mean(1)
        for n in pt:
            if n == best:
                continue
            stat, p = M.diebold_mariano(err_best, pt[n][:, :, k].mean(1) - test.Y[:, :, k].mean(1))
            dm.append({"Pollutant": PN[t], "Model A": NICE[best], "Model B": NICE[n], "DM": stat, "p_value": p,
                       "Verdict": ("A better" if stat < 0 else "B better") if p < 0.05 else "no significant difference"})
    pd.DataFrame(dm).round(5).to_csv(C.ARTIFACTS / "dm_tests.csv", index=False)

    # conformal prediction intervals, calibrated on validation
    conformal, cov = {}, []
    season = np.isin(test.times.month, C.SMOG_MONTHS)
    for n in learned + ["ensemble"]:
        conformal[n] = M.conformal_fit(val.Y, pv[n], floor=floors)
        for lvl in C.CONFORMAL_LEVELS:
            lo, hi = M.conformal_interval(pt[n], conformal[n], lvl, floors)
            for k, t in enumerate(T):
                cov.append({"key": n, "Model": NICE[n], "Pollutant": PN[t], "Nominal": lvl,
                            "Coverage": M.coverage(test.Y[:, :, k], lo[:, :, k], hi[:, :, k]),
                            "Coverage (smog season)": M.coverage(test.Y[season][:, :, k], lo[season][:, :, k],
                                                                 hi[season][:, :, k]) if season.any() else np.nan,
                            "Mean width (µg/m³)": float((hi - lo)[:, :, k].mean())})
    pd.DataFrame(cov).round(4).to_csv(C.ARTIFACTS / "coverage.csv", index=False)

    # ------------------------------------------------------------------ explainability
    log(f"Explaining {NICE[best_dl]}...")
    model = keras.models.load_model(C.MODELS_DIR / f"{best_dl}.keras")
    rng = np.random.default_rng(C.SEED)
    sample = test.subset(np.sort(rng.choice(len(test), size=min(4000, len(test)), replace=False)))
    importance = {"model": best_dl,
                  "permutation": explain.permutation_importance(model, sample, y_mean, y_std),
                  "saliency": explain.saliency(model, sample)}
    if "seq2seq_attn" in a.models:
        s2s = keras.models.load_model(C.MODELS_DIR / "seq2seq_attn.keras")
        importance["attention_all"] = explain.mean_attention(s2s, test).tolist()
        if season.any() and (~season).any():
            importance["attention_smog"] = explain.mean_attention(s2s, test, season).tolist()
            importance["attention_clean"] = explain.mean_attention(s2s, test, ~season).tolist()
    json.dump(importance, open(C.ARTIFACTS / "importance.json", "w"))
    json.dump(histories, open(C.ARTIFACTS / "history.json", "w"))

    np.savez_compressed(C.ARTIFACTS / "test_predictions.npz",
                        times=np.array(test.times.strftime("%Y-%m-%d %H:%M"), dtype="U16"),
                        Y=test.Y, **{f"P_{n}": P.astype("float32") for n, P in pt.items()})

    meta.update({
        "trained_at": pd.Timestamp.now().isoformat(timespec="seconds"), "pm25_folder": a.pm25,
        "quick": a.quick, "recipe": a.recipe, "recipe_params": C.RECIPES[a.recipe],
        "lookback": C.LOOKBACK, "horizon": C.HORIZON, "targets": T,
        "past_cols": past_cols, "future_cols": future_cols,
        "scaler": {"mean": scaler.mean, "std": scaler.std},
        "y_mean": y_mean.tolist(), "y_std": y_std.tolist(), "floors": floors,
        "split": {"train_end": str(cuts[0]), "val_end": str(cuts[1]), "test_end": str(test.times[-1]),
                  "n_train": len(train), "n_val": len(val), "n_test": len(test)},
        "deep_models": a.models, "classical_models": [m.name for m in classical], "gbm_backend": GBM_BACKEND,
        "ensemble_members": members, "best": best, "best_deep": best_dl, "val_nmae": val_score,
        "conformal": conformal,
    })
    json.dump(meta, open(C.ARTIFACTS / "meta.json", "w"), indent=1, default=str)

    log("Rendering figures...")
    from smog import figures
    figures.render_all()

    show = table[table.pollutant == "pm25"].sort_values("hourly_MAE")
    cols = [c for c in ["Model", "hourly_MAE", "24h_MAE", "24h_R2", "smog_MAE", "skill_vs_persistence", "test_nMAE"]
            if c in show]
    print("\nPM2.5 test-set results (µg/m³)\n" + show[cols].round(3).to_string(index=False))
    piv = table.pivot_table(index="Model", columns="Pollutant", values="hourly_MAE").round(2)
    print("\nHourly MAE by pollutant (µg/m³)\n" + piv.sort_values("PM2.5").to_string())
    print("\nDaily AQI\n" + pd.DataFrame(aq).sort_values("AQI_MAE").round(3).to_string(index=False))
    log("Done. Next: python experiments.py  |  streamlit run app.py")


if __name__ == "__main__":
    main()
