"""Hyperparameter search + multi-seed repeats for the deep models (run after train.py).

    python tune.py                    # all three phases (about 7 h on a laptop CPU)
    python tune.py --phases search    # one phase
    python tune.py --summary          # only rebuild the summary tables from tuning.csv

Phases
  search   random search over size and training settings for GRU and Seq2Seq + Attention
           (the best deep models on validation). Seed 42. Selection uses VALIDATION nMAE only.
  seeds    every deep architecture with the default v2 settings, trained with 3 seeds
           -> mean +/- std, so differences between models can be told apart from luck.
  tuned    the best searched configuration of each architecture, repeated with the same 3 seeds,
           so "tuned vs default" is also compared as mean +/- std.

Every run is appended to artifacts/tuning.csv as it finishes; finished runs are skipped on restart.
Summaries: artifacts/tuning_summary.csv (mean/std per architecture and setting) and
artifacts/tuning_best.json (chosen configuration per architecture).
"""
from __future__ import annotations

import argparse
import json
import time

import keras
import numpy as np
import pandas as pd

from smog import aqi as A
from smog import config as C
from smog import metrics as M
from smog.data import load_history
from smog.features import columns, prepare
from smog.models import BUILDERS, NICE, build, fit, predict

OUT = C.ARTIFACTS / "tuning.csv"
SUMMARY = C.ARTIFACTS / "tuning_summary.csv"
BEST = C.ARTIFACTS / "tuning_best.json"
T = C.TARGETS
SEEDS = [42, 7, 123]
SEARCH = {"gru": 6, "seq2seq_attn": 10}          # random configurations per architecture
SPACE = {
    "units": [32, 64, 96],
    "lr": [3e-4, 5e-4, 1e-3],
    "dropout": [0.2, 0.3, 0.4],
    "noise": [0.05, 0.1, 0.2],
    "feature_dropout": [0.0, 0.1, 0.2],
    "weight_decay": [1e-3, 1e-2, 5e-2],
    "batch": [128, 256],
}
DEFAULT = {"units": 64, **{k: C.RECIPES["v2"][k] for k in SPACE if k != "units"}}
HP = list(SPACE)


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sample_configs(arch: str, n: int) -> list[dict]:
    """Reproducible random configurations, never repeating the default or each other."""
    rng = np.random.default_rng({"gru": 1, "seq2seq_attn": 2}[arch])
    seen, out = {tuple(DEFAULT.values())}, []
    while len(out) < n:
        cfg = {k: v[rng.integers(len(v))] for k, v in SPACE.items()}
        cfg = {k: (float(v) if k not in ("units", "batch") else int(v)) for k, v in cfg.items()}
        if tuple(cfg.values()) not in seen:
            seen.add(tuple(cfg.values()))
            out.append(cfg)
    return out


def config_id(cfg: dict) -> str:
    return "default" if cfg == DEFAULT else "u{units}-lr{lr:g}-d{dropout:g}-n{noise:g}-fd{feature_dropout:g}-wd{weight_decay:g}-b{batch}".format(**cfg)


class Data:
    def __init__(self):
        meta = json.loads((C.ARTIFACTS / "meta.json").read_text())       # same hours as train.py
        frame, _ = load_history(meta.get("pm25_folder"), end=meta.get("end"))
        self.past, self.fut = columns(fires=False)
        w, (tr, va, te), _, _ = prepare(frame, self.past, self.fut)      # identical to train.py
        self.train, self.val, self.test = w.subset(tr), w.subset(va), w.subset(te)
        self.y_mean = self.train.Y.mean(axis=(0, 1))
        self.y_std = self.train.Y.std(axis=(0, 1))
        self.daily = M.daily_issues(self.test.times)
        self.aqi_obs = self._aqi(self.test.Y)

    def _aqi(self, P):
        return A.daily_aqi({t: P[self.daily][:, :, k] for k, t in enumerate(T)})[0]


def run(d: Data, arch: str, cfg: dict, seed: int, epochs: int = C.EPOCHS) -> dict:
    keras.utils.set_random_seed(seed)
    recipe = {**C.RECIPES["v2"], **{k: v for k, v in cfg.items() if k != "units"}}
    size = {"dim": cfg["units"]} if arch == "transformer" else {"units": cfg["units"]}
    model = build(arch, C.LOOKBACK, len(d.past), C.HORIZON, len(d.fut), len(T), recipe, **size)
    t0 = time.time()
    hist = fit(model, d.train, d.val, d.y_mean, d.y_std, epochs=epochs, recipe=recipe, verbose=0)
    pv, pt = predict(model, d.val, d.y_mean, d.y_std), predict(model, d.test, d.y_mean, d.y_std)
    aqi_fc = d._aqi(pt)
    row = {"arch": arch, "config": config_id(cfg), "seed": seed, **cfg,
           "val_nMAE": M.normalised_mae(d.val.Y, pv, d.y_std),
           "test_nMAE": M.normalised_mae(d.test.Y, pt, d.y_std)}
    for k, t in enumerate(T):
        row[f"{t}_MAE"] = float(np.abs(pt[:, :, k] - d.test.Y[:, :, k]).mean())
    pm = M.summarize(d.test.Y[:, :, 0], pt[:, :, 0], d.test.times)
    row["pm25_smog_MAE"] = pm.get("smog_MAE", np.nan)
    row["AQI_MAE"] = float(np.abs(aqi_fc - d.aqi_obs).mean())
    for label, thr in C.AQI_EVENT_THRESHOLDS.items():
        row[f"CSI_AQI>{int(thr)}"] = M.event_scores(d.aqi_obs, aqi_fc, thr)["CSI"]
    row.update(best_epoch=int(np.argmin(hist["val_loss"])) + 1, epochs=len(hist["loss"]),
               seconds=round(time.time() - t0), params=int(model.count_params()))
    keras.backend.clear_session()
    return row


def done() -> pd.DataFrame:
    return pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["phase", "arch", "config", "seed"])


def record(phase: str, row: dict):
    df = pd.concat([done(), pd.DataFrame([{"phase": phase, **row}])], ignore_index=True)
    df.round(5).to_csv(OUT, index=False)
    log(f"  {phase:>6} | {NICE[row['arch']]:<20} {row['config']:<42} seed {row['seed']:>3} | val nMAE "
        f"{row['val_nMAE']:.4f}  test nMAE {row['test_nMAE']:.4f}  PM2.5 {row['pm25_MAE']:.2f}  "
        f"best epoch {row['best_epoch']}/{row['epochs']} ({row['seconds']}s)")


def has(phase, arch, cid, seed) -> bool:
    df = done()
    return bool(((df.phase == phase) & (df.arch == arch) & (df.config == cid) & (df.seed == seed)).any())


def best_configs() -> dict:
    """Per searched architecture: the config with the lowest validation nMAE (seed 42),
    the default (from the seeds phase, seed 42) included as a candidate."""
    df = done()
    out = {}
    for arch in SEARCH:
        cand = df[(df.arch == arch) & (df.seed == 42) & ((df.phase == "search") | (df.config == "default"))]
        if len(cand):
            r = cand.loc[cand.val_nMAE.idxmin()]
            out[arch] = {"config": r.config, "val_nMAE": float(r.val_nMAE),
                         **{k: (int(r[k]) if k in ("units", "batch") else float(r[k])) for k in HP}}
    return out


def summarize():
    df = done()
    if not len(df):
        return
    df["setting"] = np.where(df.config == "default", "default", "tuned")
    rep = df[df.phase.isin(["seeds", "tuned"]) | ((df.phase == "search") & df.config.isin(
        [b["config"] for b in best_configs().values()]))]
    rep = rep.drop_duplicates(["arch", "config", "seed"])
    metrics = ["val_nMAE", "test_nMAE"] + [f"{t}_MAE" for t in T] + ["pm25_smog_MAE", "AQI_MAE"] + \
              [c for c in df if c.startswith("CSI_")] + ["best_epoch", "seconds"]
    g = rep.groupby(["arch", "setting", "config"])
    s = g[metrics].agg(["mean", "std"])
    s.columns = [f"{a}_{b}" for a, b in s.columns]
    s.insert(0, "runs", g.size())
    s = s.reset_index()
    s.insert(1, "Model", s.arch.map(NICE))
    s.sort_values("val_nMAE_mean").round(4).to_csv(SUMMARY, index=False)
    BEST.write_text(json.dumps(best_configs(), indent=2))
    log(f"Summary -> {SUMMARY.name}")
    cols = ["Model", "setting", "runs", "val_nMAE_mean", "test_nMAE_mean", "test_nMAE_std", "pm25_MAE_mean",
            "pm25_MAE_std", "CSI_AQI>200_mean"]
    print(s.sort_values("val_nMAE_mean")[[c for c in cols if c in s]].round(3).to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--phases", nargs="+", default=["search", "seeds", "tuned"], choices=["search", "seeds", "tuned"])
    p.add_argument("--summary", action="store_true", help="only rebuild the summary tables")
    a = p.parse_args()
    if a.summary:
        return summarize()

    log("Loading data...")
    d = Data()
    log(f"Windows: train {len(d.train)}, val {len(d.val)}, test {len(d.test)}")

    if "search" in a.phases:
        log("Phase 1/3: random hyperparameter search")
        for arch, n in SEARCH.items():
            for cfg in sample_configs(arch, n):
                if not has("search", arch, config_id(cfg), 42):
                    record("search", run(d, arch, cfg, 42))
        summarize()

    if "seeds" in a.phases:
        log("Phase 2/3: default settings, 3 seeds per architecture")
        for seed in SEEDS:
            for arch in BUILDERS:
                if not has("seeds", arch, "default", seed):
                    record("seeds", run(d, arch, DEFAULT, seed))
            summarize()

    if "tuned" in a.phases:
        log("Phase 3/3: best searched configuration, repeated with the other seeds")
        for arch, b in best_configs().items():
            if b["config"] == "default":
                log(f"  {NICE[arch]}: no searched configuration beat the default on validation")
                continue
            cfg = {k: b[k] for k in HP}
            for seed in SEEDS[1:]:                              # seed 42 already ran in the search
                if not has("tuned", arch, b["config"], seed):
                    record("tuned", run(d, arch, cfg, seed))
        summarize()
    log("Done.")


if __name__ == "__main__":
    main()
