"""Model interpretation: which inputs, which hours of history, and which past moments matter -
computed separately for every forecast pollutant."""
from __future__ import annotations

import numpy as np
import tensorflow as tf

from . import config as C
from .models import attention_model


def _daily_mae(model, Xp, Xf, Y, y_mean, y_std):
    p = np.clip(model.predict([Xp, Xf], batch_size=1024, verbose=0) * y_std + y_mean, 0, None)
    return np.abs(p.mean(1) - Y.mean(1)).mean(0)          # (K,) MAE of the 24 h mean


def permutation_importance(model, w, y_mean, y_std, n_repeats=3, seed=C.SEED) -> dict:
    """Increase in 24h-mean MAE (per pollutant) when a whole feature group is shuffled.

    Each sample's time series for the group is swapped with another sample's, so the temporal
    shape inside the window stays realistic while its link to the target is broken.
    Returns {group: {pollutant: [mean, std]}}.
    """
    rng = np.random.default_rng(seed)
    targets = C.TARGETS[: w.Y.shape[2]]
    base = _daily_mae(model, w.Xp, w.Xf, w.Y, y_mean, y_std)
    groups = {g: [w.past_cols.index(c) for c in cols if c in w.past_cols]
              for g, cols in C.GROUPS.items() if cols}
    groups = {g: idx for g, idx in groups.items() if idx}
    future_idx = [i for i, c in enumerate(w.future_cols) if c not in C.TIME_FEATS]
    out = {}
    for g, idx in list(groups.items()) + ([("future_weather", None)] if future_idx else []):
        scores = []
        for _ in range(n_repeats):
            perm = rng.permutation(len(w))
            Xp, Xf = w.Xp.copy(), w.Xf.copy()
            if idx is None:
                Xf[:, :, future_idx] = Xf[perm][:, :, future_idx]
            else:
                Xp[:, :, idx] = Xp[perm][:, :, idx]
            scores.append(_daily_mae(model, Xp, Xf, w.Y, y_mean, y_std) - base)
        scores = np.array(scores)
        out[g] = {t: [float(scores[:, k].mean()), float(scores[:, k].std())] for k, t in enumerate(targets)}
    return out


def _grad_x_input(model, w, k, n, seed):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(w), size=min(n, len(w)), replace=False)
    total = np.zeros(w.Xp.shape[1:])
    for chunk in np.array_split(idx, max(1, len(idx) // 256)):
        xp, xf = tf.convert_to_tensor(w.Xp[chunk]), tf.convert_to_tensor(w.Xf[chunk])
        with tf.GradientTape() as tape:
            tape.watch(xp)
            out = tf.reduce_mean(model([xp, xf], training=False)[:, :, k], axis=1)
        total += np.abs(tape.gradient(out, xp).numpy() * w.Xp[chunk]).sum(axis=0)
    return total / total.sum()                              # (L, F) shares


def saliency(model, w, n=1500, seed=C.SEED) -> dict:
    """Gradient x input of each pollutant's 24 h-mean forecast.
    Returns {pollutant: {"temporal": [L], "features": {name: share}}}."""
    out = {}
    for k, t in enumerate(C.TARGETS[: w.Y.shape[2]]):
        s = _grad_x_input(model, w, k, n, seed)
        out[t] = {"temporal": s.sum(1).tolist(), "features": dict(zip(w.past_cols, s.sum(0).tolist()))}
    return out


def mean_attention(model, w, mask=None) -> np.ndarray:
    """Average decoder-over-encoder attention (horizon x lookback) for a seq2seq_attn model."""
    sub = attention_model(model)
    sel = w if mask is None else w.subset(mask)
    return sub.predict([sel.Xp, sel.Xf], batch_size=512, verbose=0).mean(axis=0)
