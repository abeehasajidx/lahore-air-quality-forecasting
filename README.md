# Lahore Smog Forecaster: multi-pollutant air-quality forecasting with deep learning

Forecasts **PM2.5, PM10, ozone (O₃) and NO₂ for each of the next 24 hours** in Lahore, and
combines them into the official **US EPA Air Quality Index**. Inputs are the past 72 hours of
air pollution, weather and crop-fire activity plus the numerical weather forecast. Five deep
architectures are benchmarked against classical baselines, and forecasts come with
calibrated uncertainty. They are evaluated the way air-quality warnings are judged in
practice, and served live in an interactive dashboard.

> Deep Learning semester project. Grew out of an earlier single-LSTM prototype (one 24h-mean PM2.5 value; test MAE 12.34).

## What it adds to the prototype

| | Prototype | This project |
|---|---|---|
| Output | one number (24 h mean of PM2.5) | 24 hours × 4 pollutants (multi-task), plus the US AQI and its dominant pollutant |
| Inputs | PM2.5 + 6 weather variables | + 7 CAMS co-pollutants, boundary-layer height, dew point, cloud, wind u/v, ventilation coefficient, cyclical calendar, NASA FIRMS upwind crop fires |
| Future information | none | numerical weather forecast for the 24 forecast hours (second input branch) |
| Models | LSTM, Ridge, persistence | LSTM, GRU, dilated CNN-LSTM, Transformer, **Seq2Seq LSTM + Luong attention**, top-3 ensemble, gradient boosting, Ridge (tuned), persistence, seasonal-naive |
| Training | Adam, dropout | two recipes compared: v1 (overfitted) vs v2 (Gaussian input noise, feature dropout, AdamW weight decay, lower LR) |
| Uncertainty | none | normalised split-conformal 80% / 95% prediction intervals per pollutant, with measured coverage |
| Evaluation | MAE/RMSE/R² | per pollutant: + per-lead-time error, smog-season vs rest-of-year, Diebold–Mariano significance tests; combined: daily AQI error, AQI-category and dominant-pollutant accuracy, warning skill (POD/FAR/CSI/HSS) |
| Interpretability | none | permutation importance by input group, gradient×input saliency over time and features, attention maps |
| Research questions | none | ablations: regularisation recipe, multi-task vs single-task, input groups, look-back length, value of crop-fire data |
| Data quality | interpolation | learned imputation of a 6-month ERA5 boundary-layer gap, leakage-safe fire lags |
| App | one metric + chart | 7-page dashboard: live forecast with uncertainty and health advice, benchmark, backtest replay, explainability, ablations, data explorer with live fire map |
| Engineering | 2 scripts | package, cached downloads, JSON scaler (no pickles for the app), unit tests for alignment and leakage, CLI |

## Project layout

```
smog/                    Python package
  config.py              every setting in one place
  data.py                Open-Meteo (CAMS + ERA5 + NWP), NASA FIRMS, OpenAQ; caching; BLH imputation; fire features
  features.py            feature engineering, vectorised windowing, chronological split, scaler
  models.py              LSTM, GRU, CNN-LSTM, Transformer, Seq2Seq+attention (Keras 3), v1/v2 recipes
  aqi.py                 US EPA AQI from the four pollutant forecasts
  baselines.py           persistence, seasonal-naive, Ridge, gradient boosting
  metrics.py             accuracy, season split, warning skill, Diebold-Mariano, conformal intervals
  explain.py             permutation importance, saliency, attention extraction
  forecast.py            live inference (same feature code as training)
  figures.py             report figures
train.py                 trains and evaluates everything -> artifacts/
experiments.py           ablation studies -> artifacts/ablations.csv
tune.py                  hyperparameter search + 3-seed repeats -> artifacts/tuning*.csv
predict.py               live forecast in the terminal
app.py                   Streamlit dashboard
tests/                   pytest: window alignment, split gaps, no look-ahead, metric sanity
REPORT.md                written report
artifacts/               trained models, metrics, predictions, figures (created by train.py)
artifacts_v1/            results of the first (PM2.5-only, un-regularised) run, kept for comparison
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m pytest -q          # 16 tests, ~30 s
python train.py              # downloads ~4 years of data (cached), trains 9 models, ~2 h on a laptop CPU
python experiments.py        # ablation studies, ~2.5 h (optional; fills the "Ablation studies" page)
python tune.py               # hyperparameter search + 3-seed repeats, ~4.5 h (optional)
streamlit run app.py         # dashboard
python predict.py            # live forecast in the terminal
```

**Trained models in this repository.** All results, figures and the five deep models are included,
so the dashboard and `predict.py` work straight after cloning. The gradient-boosting model
(`artifacts/models/gbm.joblib`, 51 MB) is too large to version. Until you run `python train.py`,
the live forecast uses the other models; the benchmark and backtest pages are unaffected.

`python train.py --quick` runs a 2-epoch smoke test on one year of data (~15 minutes).
`python train.py --recipe v1` reproduces the original un-regularised training.

**LightGBM on macOS** needs the OpenMP runtime (`brew install libomp`). Without it the code
automatically uses scikit-learn's `HistGradientBoostingRegressor`, which uses the same
histogram-based algorithm.

### Ground-sensor mode
Download Lahore PM2.5 files from the [OpenAQ S3 archive](https://docs.openaq.org/aws/about)
into `data/pm25/`, then `python train.py --pm25 data/pm25`. For live forecasts also set
`OPENAQ_API_KEY` and `OPENAQ_SENSOR_ID`. Co-pollutants and weather still come from CAMS / ERA5.

## Data sources (all free, no key needed)

| Source | Use |
|---|---|
| Open-Meteo air-quality API (CAMS global) | targets PM2.5, PM10, O₃, NO₂; inputs also CO, SO₂, aerosol optical depth, dust |
| Open-Meteo ERA5 archive | hourly weather history incl. boundary-layer height |
| Open-Meteo forecast API | live weather and the next-24h forecast |
| NASA FIRMS MODIS yearly country archives (Pakistan, India) | crop-residue fire detections 2022-2025 |
| NASA FIRMS 7-day near-real-time feed | live fire map |

## Results

See [`REPORT.md`](REPORT.md) for full results, figures and discussion.
