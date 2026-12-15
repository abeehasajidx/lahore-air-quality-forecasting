"""Static figures for the written report (artifacts/figures/*.png)."""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import aqi as A
from . import config as C
from .metrics import conformal_interval
from .models import NICE

plt.rcParams.update({"figure.dpi": 130, "savefig.bbox": "tight", "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25, "font.size": 9})
ACCENT, MUTED, ORANGE = "#2a6fdb", "#8a8f98", "#e8743b"
PN = C.POLLUTANT_NAMES
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def load_test():
    z = np.load(C.ARTIFACTS / "test_predictions.npz", allow_pickle=False)
    times = pd.to_datetime(z["times"])
    preds = {k[2:]: z[k] for k in z.files if k.startswith("P_")}
    return times, z["Y"], preds


def _save(fig, name):
    C.FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(C.FIG_DIR / f"{name}.png")
    plt.close(fig)


def data_figures(meta):
    from .data import load_history
    frame, _ = load_history(meta.get("pm25_folder"), end=meta["end"])
    targets = meta.get("targets", [C.TARGET])
    s = meta["split"]

    fig, axes = plt.subplots(len(targets), 1, figsize=(10, 1.9 * len(targets)), sharex=True, squeeze=False)
    for ax, t in zip(axes[:, 0], targets):
        d = frame[t].resample("D").mean()
        ax.plot(d.index, d, color=ACCENT, lw=0.7)
        ax.axvspan(pd.Timestamp(s["train_end"]), pd.Timestamp(s["val_end"]), color="#f2c14e", alpha=0.15)
        ax.axvspan(pd.Timestamp(s["val_end"]), d.index[-1], color="#5fb49c", alpha=0.15)
        ax.set_ylabel(f"{PN[t]}\n(µg/m³)")
    axes[0, 0].set_title("Daily means of the four forecast pollutants (yellow = validation, green = test)")
    _save(fig, "01_timeline")

    fig, axes = plt.subplots(1, len(targets), figsize=(3.2 * len(targets), 3.2), sharey=True, squeeze=False)
    for ax, t in zip(axes[0], targets):
        hm = frame[t].groupby([frame.index.month, frame.index.hour]).mean().unstack()
        im = ax.imshow(hm, aspect="auto", cmap="magma_r")
        ax.set_title(PN[t])
        ax.set_xlabel("Hour of day")
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.05)
    axes[0, 0].set_yticks(range(12), MONTHS)
    fig.suptitle("Mean concentration by month and hour: particles peak on winter nights, ozone on summer afternoons",
                 y=1.03)
    _save(fig, "02_seasonality")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    d = frame[["pm25", "boundary_layer_height"]].dropna()
    hb = axes[0].hexbin(d["boundary_layer_height"], d["pm25"], gridsize=45, bins="log", cmap="Blues",
                        xscale="log", mincnt=1)
    axes[0].set_xlabel("Boundary-layer height (m, log)")
    axes[0].set_ylabel("PM2.5 (µg/m³)")
    axes[0].set_title("Shallow mixing layer = high PM2.5")
    axes[0].grid(False)
    fig.colorbar(hb, ax=axes[0], label="hours (log)")
    m = frame.groupby(frame.index.month).agg(pm=("pm25", "mean"), fires=("fire_count_1d", lambda x: np.expm1(x).mean()))
    axes[1].bar(m.index, m["fires"], color=ORANGE, alpha=0.7, label="fire detections / day (≤500 km)")
    axes[1].set_ylabel("Fire detections per day")
    ax2 = axes[1].twinx()
    ax2.plot(m.index, m["pm"], color=ACCENT, marker="o", label="PM2.5")
    ax2.set_ylabel("Mean PM2.5 (µg/m³)")
    ax2.grid(False)
    axes[1].set_xticks(range(1, 13))
    axes[1].set_xlabel("Month")
    axes[1].set_title("Crop-residue burning (Oct-Nov, May) vs PM2.5")
    h1, l1 = axes[1].get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    axes[1].legend(h1 + h2, l1 + l2, loc="upper center", fontsize=7, frameon=False)
    _save(fig, "03_drivers")


def result_figures(meta):
    times, Y, preds = load_test()
    targets = meta.get("targets", [C.TARGET])
    table = pd.read_csv(C.ARTIFACTS / "metrics.csv")
    best = meta["best"]
    floors = meta.get("floors", [10.0] * len(targets))

    fig, axes = plt.subplots(1, len(targets), figsize=(3.6 * len(targets), 3.8), squeeze=False)
    for ax, t in zip(axes[0], targets):
        g = table[table.pollutant == t].sort_values("hourly_MAE")
        colors = [ORANGE if k == best else ACCENT if k in meta["deep_models"] or k == "ensemble" else MUTED
                  for k in g["key"]]
        ax.barh(g["Model"], g["hourly_MAE"], color=colors)
        ax.invert_yaxis()
        ax.set_title(PN[t])
        ax.set_xlabel("MAE (µg/m³)")
    fig.suptitle("Test-set MAE per pollutant (orange = selected model, blue = deep / ensemble, grey = classical)", y=1.02)
    fig.tight_layout()
    _save(fig, "04_model_comparison")

    ph = pd.read_csv(C.ARTIFACTS / "per_horizon.csv")
    fig, axes = plt.subplots(1, len(targets), figsize=(3.6 * len(targets), 3.2), squeeze=False)
    for ax, t in zip(axes[0], targets):
        for key, g in ph[ph.pollutant == t].groupby("key"):
            strong = key in (best, "ensemble", "persistence", "gbm")
            ax.plot(g["hours_ahead"], g["MAE"], lw=2 if strong else 0.8, alpha=1 if strong else 0.5, label=NICE[key])
        ax.set_title(PN[t])
        ax.set_xlabel("Hours ahead")
    axes[0, 0].set_ylabel("MAE (µg/m³)")
    axes[0, -1].legend(fontsize=6, frameon=False, loc="upper left", bbox_to_anchor=(1, 1))
    fig.suptitle("Error grows with lead time", y=1.02)
    _save(fig, "05_per_horizon")

    q = meta["conformal"][best]
    lo80, hi80 = conformal_interval(preds[best], q, 0.8, floors)
    lo95, hi95 = conformal_interval(preds[best], q, 0.95, floors)
    daily = np.where(times.hour == 0)[0]
    aqi_obs, _, _ = A.daily_aqi({t: Y[daily][:, :, k] for k, t in enumerate(targets)})
    picks = [daily[np.argmax(aqi_obs)], daily[np.argsort(aqi_obs)[len(aqi_obs) // 2]]]
    fig, axes = plt.subplots(len(picks), len(targets), figsize=(3.4 * len(targets), 2.8 * len(picks)), squeeze=False)
    for row, (i, title) in enumerate(zip(picks, ["Worst AQI day", "Typical day"])):
        h = pd.date_range(times[i], periods=C.HORIZON, freq="h")
        for k, t in enumerate(targets):
            ax = axes[row, k]
            ax.fill_between(h, lo95[i, :, k], hi95[i, :, k], color=ACCENT, alpha=0.12, label="95% interval")
            ax.fill_between(h, lo80[i, :, k], hi80[i, :, k], color=ACCENT, alpha=0.25, label="80% interval")
            ax.plot(h, preds[best][i, :, k], color=ACCENT, lw=2, label=NICE[best])
            ax.plot(h, preds["persistence"][i, :, k], color=MUTED, ls="--", label="Persistence")
            ax.plot(h, Y[i, :, k], color="black", lw=1.4, label="Actual")
            ax.set_title(f"{title} ({times[i]:%d %b %Y}): {PN[t]}", fontsize=8)
            ax.set_xticks(h[::6], [f"{x:%H}h" for x in h[::6]])
    for row in range(len(picks)):
        axes[row, 0].set_ylabel("µg/m³")
    axes[0, 0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    _save(fig, "06_example_forecasts")

    aqi_fc, _, _ = A.daily_aqi({t: preds[best][daily][:, :, k] for k, t in enumerate(targets)})
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    for edge, (_, _, color, _) in zip(A.CATEGORY_EDGES, C.AQI_BANDS):
        ax.axhline(edge, color=color, lw=0.8)
        ax.axvline(edge, color=color, lw=0.8)
    ax.scatter(aqi_obs, aqi_fc, s=10, alpha=0.6, color=ACCENT)
    top = max(aqi_obs.max(), aqi_fc.max()) * 1.05
    ax.plot([0, top], [0, top], color="black", lw=0.8)
    ax.set(xlim=(0, top), ylim=(0, top), xlabel="Observed daily AQI", ylabel="Forecast daily AQI",
           title=f"{NICE[best]}: daily US AQI (all 4 pollutants)")
    _save(fig, "07_aqi_scatter")

    hist = json.load(open(C.ARTIFACTS / "history.json"))
    fig, ax = plt.subplots(figsize=(7, 3.2))
    for i, (n, h) in enumerate(hist.items()):
        c = plt.cm.tab10(i)
        ax.plot(h["loss"], color=c, ls="--", lw=1)
        ax.plot(h["val_loss"], color=c, lw=1.6, label=NICE[n])
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Huber loss (standardised)")
    ax.set_title(f"Training (dashed) and validation (solid) loss, recipe {meta.get('recipe', 'v1')}")
    ax.legend(fontsize=7, frameon=False)
    _save(fig, "08_training_curves")

    cov = pd.read_csv(C.ARTIFACTS / "coverage.csv")
    c = cov[cov["key"] == best]
    fig, ax = plt.subplots(figsize=(6, 3.2))
    labels = [f"{p}\n{int(n * 100)}%" for p, n in zip(c["Pollutant"], c["Nominal"])]
    x = np.arange(len(c))
    ax.bar(x - 0.2, c["Nominal"], 0.4, color=MUTED, label="Target")
    ax.bar(x + 0.2, c["Coverage"], 0.4, color=ACCENT, label="Achieved (test)")
    ax.set_xticks(x, labels, fontsize=7)
    ax.set_ylim(0.5, 1.0)
    ax.set_title(f"Conformal interval coverage ({NICE[best]})")
    ax.legend(frameon=False, fontsize=7)
    _save(fig, "09_coverage")


def explain_figures(meta):
    imp = json.load(open(C.ARTIFACTS / "importance.json"))
    targets = meta.get("targets", [C.TARGET])
    perm = pd.DataFrame({g: {PN[t]: v[t][0] for t in targets} for g, v in imp["permutation"].items()}).T
    perm = perm.loc[perm.sum(axis=1).sort_values().index]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.6))
    perm.plot.barh(ax=axes[0], width=0.8)
    axes[0].set_xlabel("Increase in 24h-mean MAE when shuffled (µg/m³)")
    axes[0].set_title(f"Permutation importance ({NICE[imp['model']]})")
    axes[0].legend(fontsize=7, frameon=False)
    for t in targets:
        sal = np.array(imp["saliency"][t]["temporal"])
        axes[1].plot(-np.arange(len(sal), 0, -1), sal, label=PN[t])
    axes[1].set_xlabel("Hours before forecast time")
    axes[1].set_ylabel("Share of |gradient × input|")
    axes[1].set_title("Which past hours drive each pollutant's forecast")
    axes[1].legend(fontsize=7, frameon=False)
    _save(fig, "10_importance")

    panels = ([("attention_smog", "Smog season"), ("attention_clean", "Rest of year")] if "attention_smog" in imp
              else [("attention_all", "All test windows")] if "attention_all" in imp else [])
    if panels:
        fig, axes = plt.subplots(1, len(panels), figsize=(5.5 * len(panels), 3.2), sharey=True, squeeze=False)
        for ax, (key, title) in zip(axes[0], panels):
            a = np.array(imp[key])
            im = ax.imshow(a, aspect="auto", cmap="viridis", extent=[-a.shape[1], 0, a.shape[0], 0])
            ax.set_xlabel("Past hour (relative to forecast time)")
            ax.set_title(f"Seq2Seq attention: {title}")
            ax.grid(False)
        axes[0, 0].set_ylabel("Forecast hour")
        fig.colorbar(im, ax=axes, label="attention weight")
        _save(fig, "11_attention")


def ablation_figures():
    path = C.ARTIFACTS / "ablations.csv"
    if path.exists():
        ab = pd.read_csv(path)
        metric = "pm25_MAE" if "pm25_MAE" in ab else "hourly_MAE"
        for study, grp in ab.groupby("study"):
            fig, ax = plt.subplots(figsize=(6.5, 0.45 * len(grp) + 1))
            colors = [ACCENT if r == "baseline" else ORANGE for r in grp["role"]]
            ax.barh(grp["variant"], grp[metric], color=colors)
            for yv, v in enumerate(grp[metric]):
                ax.text(v, yv, f" {v:.2f}", va="center", fontsize=8)
            ax.invert_yaxis()
            ax.set_xlabel("PM2.5 test MAE (µg/m³)")
            ax.set_title(f"Ablation: {study}")
            _save(fig, f"12_ablation_{study}")

    rc = C.ARTIFACTS / "regularisation_curves.json"
    if rc.exists():
        curves = json.load(open(rc))
        fig, ax = plt.subplots(figsize=(6.5, 3.2))
        for recipe, color in (("v1", ORANGE), ("v2", ACCENT)):
            if recipe in curves:
                ep = np.arange(1, len(curves[recipe]["loss"]) + 1)
                ax.plot(ep, curves[recipe]["loss"], color=color, ls="--", label=f"{recipe} train")
                ax.plot(ep, curves[recipe]["val_loss"], color=color, lw=2, label=f"{recipe} validation")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Huber loss (standardised)")
        ax.set_title(f"Regularisation: v1 vs v2 recipe ({NICE.get(curves.get('arch'), curves.get('arch'))})")
        ax.legend(frameon=False, fontsize=7)
        _save(fig, "13_regularisation")


def tuning_figures():
    """Outputs of tune.py: 3-seed mean +/- std per model, and the search itself."""
    path = C.ARTIFACTS / "tuning_summary.csv"
    if not path.exists():
        return
    s = pd.read_csv(path).sort_values("test_nMAE_mean", ascending=False)
    labels = [f"{m} ({st})" for m, st in zip(s["Model"], s["setting"])]
    fig, ax = plt.subplots(figsize=(6.5, 0.4 * len(s) + 1.2))
    colors = [ORANGE if st == "tuned" else ACCENT for st in s["setting"]]
    ax.barh(labels, s["test_nMAE_mean"], xerr=s["test_nMAE_std"], color=colors, capsize=3)
    for yv, (v, e) in enumerate(zip(s["test_nMAE_mean"], s["test_nMAE_std"])):
        ax.text(v + e, yv, f"  {v:.3f} ± {e:.3f}", va="center", fontsize=7)
    mp = C.ARTIFACTS / "metrics.csv"
    if mp.exists():
        ref = pd.read_csv(mp).groupby("key")["test_nMAE"].mean()
        for key, ls in (("gbm", "--"), ("ensemble", ":")):
            if key in ref:
                ax.axvline(ref[key], color=MUTED, ls=ls, lw=1.2, label=f"{NICE[key]} ({ref[key]:.3f})")
        ax.legend(frameon=False, fontsize=7, loc="upper right")
    ax.set_xlim(0.27, 0.36)
    ax.set_xlabel("Test nMAE, mean ± std over 3 seeds (lower is better)")
    ax.set_title("Deep models: default vs tuned settings, 3 seeds each")
    _save(fig, "14_seed_robustness")

    runs = pd.read_csv(C.ARTIFACTS / "tuning.csv")
    sr = runs[(runs.seed == 42) & ((runs.phase == "search") |
                                   ((runs.config == "default") & runs.arch.isin(runs[runs.phase == "search"].arch)))]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for arch, color in zip(sr.arch.unique(), (ACCENT, ORANGE, MUTED)):
        g = sr[sr.arch == arch]
        d = g.config == "default"
        ax.scatter(g[~d].val_nMAE, g[~d].test_nMAE, color=color, s=22, label=f"{NICE[arch]}: searched")
        ax.scatter(g[d].val_nMAE, g[d].test_nMAE, color=color, s=90, marker="*", edgecolor="k",
                   label=f"{NICE[arch]}: default")
    ax.set_xlabel("Validation nMAE (used for selection)")
    ax.set_ylabel("Test nMAE")
    ax.set_title("Hyperparameter search (seed 42)")
    ax.legend(frameon=False, fontsize=7)
    _save(fig, "15_search")


def render_all():
    meta = json.load(open(C.ARTIFACTS / "meta.json"))
    data_figures(meta)
    result_figures(meta)
    explain_figures(meta)
    ablation_figures()
    tuning_figures()


if __name__ == "__main__":
    render_all()
