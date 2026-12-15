"""Reference forecasters the deep models must beat."""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import Ridge

from . import config as C

try:  # LightGBM needs the OpenMP runtime (brew install libomp on macOS)
    import lightgbm as lgb
    GBM_BACKEND = "LightGBM"
except Exception:  # pragma: no cover - depends on the machine
    lgb = None
    GBM_BACKEND = "sklearn HistGradientBoosting"


def _raw(w, scaler, col):
    """Undo scaling (and log1p where used) for one history channel -> (N, L) concentrations."""
    i = w.past_cols.index(col)
    x = w.Xp[:, :, i] * scaler.std[col] + scaler.mean[col]
    return np.expm1(x) if col in C.LOG_VARS else x


def _targets(w):
    return C.TARGETS[: w.Y.shape[2]]


def persistence(w, scaler):
    """The prototype's baseline: tomorrow = mean of the last 24 hours, flat. (N, H, K)"""
    H = w.Y.shape[1]
    return np.stack([np.repeat(_raw(w, scaler, c)[:, -24:].mean(1, keepdims=True), H, axis=1)
                     for c in _targets(w)], axis=2)


def seasonal_naive(w, scaler):
    """Each hour = same hour yesterday (captures the diurnal cycle). (N, H, K)"""
    H = w.Y.shape[1]
    return np.stack([_raw(w, scaler, c)[:, -24:][:, :H] for c in _targets(w)], axis=2)


def tabular(w):
    """Hand-crafted summary features for the classical models."""
    Xp, Xf = w.Xp, w.Xf
    lags = [k for k in (1, 2, 3, 6, 12, 24, 48, Xp.shape[1]) if k <= Xp.shape[1]]
    parts = [Xp[:, -1, :], Xp[:, -6:, :].mean(1), Xp[:, -24:, :].mean(1), Xp.mean(1)]
    for col in C.TARGETS:                       # lags and 24 h shape of every target pollutant
        if col in w.past_cols:
            x = Xp[:, :, w.past_cols.index(col)]
            parts += [x[:, [-k for k in lags]], x[:, -24:].std(1, keepdims=True), x[:, -24:].max(1, keepdims=True)]
    for block in np.array_split(np.arange(Xf.shape[1]), 4):       # 6-hour blocks of the future
        parts.append(Xf[:, block, :].mean(1))
    return np.concatenate(parts, axis=1).astype("float32")


class RidgeForecaster:
    name = "ridge"

    ALPHAS = (1.0, 10.0, 100.0, 1000.0, 10000.0)

    def __init__(self, alpha=10.0):
        self.model, self.alpha = Ridge(alpha=alpha), alpha

    def _x(self, w):
        return np.concatenate([w.Xp.reshape(len(w), -1), w.Xf.reshape(len(w), -1)], axis=1)

    def fit(self, train, val=None):
        """L2 strength is picked on the validation split (scale-free error), then kept."""
        X, Y = self._x(train), train.Y.reshape(len(train), -1)
        self.shape = train.Y.shape[1:]
        if val is not None:
            Xv, sd = self._x(val), train.Y.std((0, 1))
            err = lambda a: (np.abs(Ridge(alpha=a).fit(X, Y).predict(Xv).reshape(val.Y.shape) - val.Y) / sd).mean()
            scores = {a: err(a) for a in self.ALPHAS}
            self.alpha = min(scores, key=scores.get)
        self.model = Ridge(alpha=self.alpha).fit(X, Y)
        return self

    def predict(self, w):
        return np.clip(self.model.predict(self._x(w)).reshape(len(w), *self.shape), 0, None)


class GBMForecaster:
    """Direct multi-horizon strategy: one boosted-tree model per pollutant at 12 anchor lead times
    (dense early, sparse later); the hours in between are linearly interpolated. Halves the cost of
    96 separate models with negligible loss, because errors change smoothly with lead time."""
    name = "gbm"
    ANCHORS = (1, 2, 3, 4, 6, 8, 10, 12, 15, 18, 21, 24)

    def __init__(self):
        self.models = []

    def _new(self):
        if lgb is not None:
            return lgb.LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31,
                                     subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                                     random_state=C.SEED, verbose=-1)
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, max_leaf_nodes=31,
                                             l2_regularization=1.0, early_stopping=True,
                                             validation_fraction=0.15, n_iter_no_change=30,
                                             random_state=C.SEED)

    def fit(self, train, val=None):
        X = tabular(train)
        H, K = train.Y.shape[1:]
        self.H = H
        self.anchors = [a - 1 for a in self.ANCHORS if a <= H]
        self.models = [[self._new().fit(X, train.Y[:, h, k]) for k in range(K)] for h in self.anchors]
        return self

    def predict(self, w):
        X = tabular(w)
        at = np.stack([np.stack([m.predict(X) for m in row], axis=1) for row in self.models], axis=1)  # N, A, K
        # (H x A) linear-interpolation weights: hour h = mix of its two neighbouring anchors
        hours, eye = np.arange(self.H), np.eye(len(self.anchors))
        W = np.stack([np.interp(hours, self.anchors, e) for e in eye], axis=1)
        return np.clip(np.einsum("ha,nak->nhk", W, at), 0, None)
