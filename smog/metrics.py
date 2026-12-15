"""Evaluation: accuracy, smog-season skill, hazardous-day detection, significance, uncertainty."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from . import config as C


# ----------------------------------------------------------------------------- accuracy
def regression(y, p) -> dict:
    y, p = np.asarray(y, float).ravel(), np.asarray(p, float).ravel()
    err = p - y
    ss = ((y - y.mean()) ** 2).sum()
    return {"MAE": np.abs(err).mean(), "RMSE": np.sqrt((err ** 2).mean()),
            "R2": 1 - (err ** 2).sum() / ss if ss > 0 else np.nan,
            "Bias": err.mean(), "sMAPE%": 100 * np.mean(2 * np.abs(err) / (np.abs(y) + np.abs(p) + 1e-6))}


def summarize(Y, P, times) -> dict:
    """Headline numbers for one model on one split."""
    season = np.isin(times.month, C.SMOG_MONTHS)
    daily_y, daily_p = Y.mean(1), P.mean(1)
    out = {f"hourly_{k}": v for k, v in regression(Y, P).items()}
    out.update({f"24h_{k}": v for k, v in regression(daily_y, daily_p).items()})
    if season.any():
        out.update({f"smog_{k}": v for k, v in regression(Y[season], P[season]).items() if k in ("MAE", "RMSE", "R2")})
        out.update({f"clean_{k}": v for k, v in regression(Y[~season], P[~season]).items() if k in ("MAE", "RMSE")})
    return out


def per_horizon_mae(Y, P) -> np.ndarray:
    return np.abs(P - Y).mean(axis=0)


def skill(mae_model, mae_reference) -> float:
    """1 = perfect, 0 = no better than the reference, <0 = worse."""
    return 1 - mae_model / mae_reference


# ----------------------------------------------------------------------------- health events
def category(v) -> np.ndarray:
    edges = [b[0] for b in C.AQI_BANDS[:-1]]
    return np.digitize(np.asarray(v), edges, right=True)


def daily_issues(times) -> np.ndarray:
    """One forecast per day, issued at midnight, so days are independent."""
    return np.asarray(times.hour == 0)


def event_scores(y_mean, p_mean, threshold) -> dict:
    """Contingency-table scores used in operational air-quality warning verification."""
    obs, fc = y_mean > threshold, p_mean > threshold
    hits, misses = int((obs & fc).sum()), int((obs & ~fc).sum())
    false_al, correct_neg = int((~obs & fc).sum()), int((~obs & ~fc).sum())
    pod = hits / (hits + misses) if hits + misses else np.nan           # recall
    far = false_al / (hits + false_al) if hits + false_al else np.nan    # 1 - precision
    csi = hits / (hits + misses + false_al) if hits + misses + false_al else np.nan
    prec = 1 - far if not np.isnan(far) else np.nan
    f1 = 2 * prec * pod / (prec + pod) if prec and pod and not np.isnan(prec * pod) else np.nan
    n = hits + misses + false_al + correct_neg
    exp = ((hits + misses) * (hits + false_al) + (correct_neg + misses) * (correct_neg + false_al)) / n
    hss = ((hits + correct_neg) - exp) / (n - exp) if n != exp else np.nan
    return {"events": hits + misses, "hits": hits, "misses": misses, "false_alarms": false_al,
            "POD": pod, "FAR": far, "CSI": csi, "F1": f1, "HSS": hss}


def category_scores(y_mean, p_mean) -> dict:
    cy, cp = category(y_mean), category(p_mean)
    return {"category_accuracy": float((cy == cp).mean()),
            "within_one_category": float((np.abs(cy - cp) <= 1).mean())}


def confusion(y_mean, p_mean) -> pd.DataFrame:
    names = [b[1] for b in C.AQI_BANDS]
    cy, cp = category(y_mean), category(p_mean)
    m = pd.crosstab(pd.Categorical([names[i] for i in cy], names),
                    pd.Categorical([names[i] for i in cp], names), dropna=False)
    m.index.name, m.columns.name = "Observed", "Forecast"
    return m


# ----------------------------------------------------------------------------- significance
def diebold_mariano(e1, e2, h: int = C.HORIZON, power: int = 2) -> tuple[float, float]:
    """DM test with Harvey-Leybourne-Newbold correction.

    e1, e2: forecast errors of two models on the same targets, ordered in time.
    Overlapping multi-step targets are autocorrelated up to lag h-1, so the long-run variance
    uses a Newey-West/Bartlett estimator. Negative statistic => model 1 is more accurate.
    """
    d = np.abs(e1) ** power - np.abs(e2) ** power
    n, mean = len(d), d.mean()
    dc = d - mean
    gamma = [dc @ dc / n] + [dc[k:] @ dc[:-k] / n for k in range(1, h)]
    lrv = gamma[0] + 2 * sum((1 - k / h) * g for k, g in enumerate(gamma[1:], 1))
    dm = mean / np.sqrt(max(lrv, 1e-12) / n)
    dm *= np.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(dm), float(2 * stats.t.sf(abs(dm), df=n - 1))


# ----------------------------------------------------------------------------- uncertainty
FLOOR = 10.0  # µg/m³ - default floor keeping relative intervals from collapsing at very clean hours


def floors_for(train_Y) -> list:
    """Per-pollutant floor = 20% of its training mean (at least 5 µg/m³)."""
    m = np.asarray(train_Y).mean(axis=(0, 1))
    return [max(5.0, 0.2 * float(v)) for v in np.atleast_1d(m)]


def conformal_fit(Y_cal, P_cal, levels=C.CONFORMAL_LEVELS, floor=FLOOR) -> dict:
    """Split-conformal, normalised by the forecast level (pollution errors grow with the level).

    Score = |y - p| / max(p, floor), one quantile per horizon (and pollutant) and level, with the
    finite-sample (n+1) correction, giving marginal coverage >= level on exchangeable data.
    Works on (N, H) or (N, H, K) arrays; `floor` may be a scalar or one value per pollutant.
    """
    score = np.abs(Y_cal - P_cal) / np.maximum(P_cal, np.asarray(floor))
    n = len(score)
    return {str(a): np.quantile(score, min(1.0, np.ceil((n + 1) * a) / n), axis=0).tolist() for a in levels}


def conformal_interval(P, q: dict, level, floor=FLOOR) -> tuple[np.ndarray, np.ndarray]:
    width = np.asarray(q[str(level)]) * np.maximum(P, np.asarray(floor))
    return np.clip(P - width, 0, None), P + width


def coverage(Y, lo, hi) -> float:
    return float(((Y >= lo) & (Y <= hi)).mean())


def normalised_mae(Y, P, scale) -> float:
    """MAE of each pollutant divided by its training std, averaged - compares across units."""
    return float((np.abs(P - Y).mean(axis=(0, 1)) / np.asarray(scale)).mean())
