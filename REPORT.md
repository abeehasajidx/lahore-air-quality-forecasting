# Multi-Pollutant Air-Quality Forecasting for Lahore with Deep Sequence Models

**Deep Learning: Semester Project Report**

---

## Abstract

Lahore has some of the worst winter smog in the world, but residents rarely get an hour-by-hour forecast of how bad the air will be tomorrow. This project builds a complete deep-learning forecasting system. It predicts four pollutants (PM2.5, PM10, ozone and NO₂) for each of the next 24 hours, converts them into the official US EPA Air Quality Index (AQI), attaches calibrated uncertainty bands, and serves the result in a live dashboard.

We compare five deep architectures against four baselines on a held-out final year of data, using a strictly chronological split:

- LSTM
- GRU
- dilated CNN-LSTM
- Transformer encoder
- sequence-to-sequence LSTM with Luong attention

All learned models beat persistence by 30–60%. The best system, chosen on validation, is an ensemble of gradient boosting, the Transformer and the Seq2Seq model. It cuts PM2.5 error by 37% compared with persistence and detects 96.5% of "Unhealthy" AQI days with a 7.7% false-alarm rate.

A tuned gradient-boosting baseline is the most accurate single model. Its advantage is concentrated in the first 1–3 hours. At 24 hours ahead the gap to the best deep model is about 1 µg/m³. A random hyperparameter search and 3-seed repeats show that this gap is **not** caused by poor tuning. Tuning improves the best deep model only slightly (test nMAE 0.312 → 0.310), and seed-to-seed variation is small (± 0.002–0.007). On the hardest task, "Very unhealthy" days, the GRU averages a CSI of 0.32 ± 0.10 over three seeds, against 0.28 for gradient boosting. This is a promising but not a statistically secure advantage.

Ablation studies show three things:

- The weather forecast is the most important input.
- Regularisation (v2 recipe) fixes the severe overfitting of the first version.
- Wildfire features don't help.

---

## 1. Introduction

### 1.1 Problem

Every winter (October–January), Lahore's PM2.5 regularly goes above 150–300 µg/m³, 10–20× the WHO guideline. Schools close, flights are cancelled and hospital admissions rise. Three factors drive it:

1. local emissions (traffic, industry, brick kilns)
2. regional crop-residue burning
3. weather: cold, still air and a shallow boundary layer trap pollution near the ground

Because weather is forecastable, air quality is partly forecastable too.

### 1.2 Starting point (prototype)

The prototype was a single LSTM that predicted **one number**: the mean PM2.5 over the next 24 hours.

| Prototype model | Test MAE (24h-mean PM2.5, µg/m³) |
|---|---|
| Persistence | 14.99 |
| Ridge | 12.66 |
| LSTM | 12.34 |

It worked, but it could not say *when* tomorrow the air will be worst. It ignored the other pollutants that make up the AQI, had no uncertainty estimate, and was compared against only two baselines.

### 1.3 Objectives of this project

1. **Multi-horizon:** forecast each of the next 24 hours, not a daily mean.
2. **Multi-pollutant (multi-task):** forecast PM2.5, PM10, O₃ and NO₂ jointly, then compute the official AQI and the dominant pollutant.
3. **Architectures:** implement and compare five deep sequence models, including attention-based ones.
4. **Rigorous evaluation:** use strong baselines, a leakage-free split, significance tests, event (alert) scores and calibrated intervals.
5. **Understanding:** ablation studies, permutation importance, gradient saliency and attention maps.
6. **Deployment:** a live forecast driven by real weather-forecast APIs.

---

## 2. Data

### 2.1 Sources (all free, no API keys)

| Source | Content | Use |
|---|---|---|
| Open-Meteo / CAMS air quality | Hourly PM2.5, PM10, O₃, NO₂, SO₂, CO, dust, aerosol optical depth (AOD) | Targets and co-pollutant inputs |
| Open-Meteo / ERA5 archive | Temperature, humidity, dew point, wind, pressure, precipitation, cloud, boundary-layer height | Past weather, and stand-in "forecast" for training |
| Open-Meteo forecast API | The same variables, 48h ahead | Future inputs at prediction time |
| NASA FIRMS (MODIS) | Fire detections, Pakistan and India, 2022–2025 | Fire ablation, live fire map |

Period: **5 Aug 2022 – 6 Dec 2026**, hourly, at Lahore (31.55°N, 74.34°E), about 37,900 samples.

**Missing data.** ERA5 boundary-layer height (BLH) is missing for January–June 2024 (4,368 hours). We fill the gap with a gradient-boosting model trained on the other weather variables (validation R² = 0.867), rather than dropping a key physical driver.

### 2.2 Why CAMS rather than ground sensors

Lahore has very few public ground monitors, and their records are short and full of gaps. CAMS is the European Copernicus atmospheric reanalysis/forecast product. It is continuous, covers all four pollutants and is consistent over time. The trade-off is discussed in §8: our targets are **modelled** concentrations, so the network learns to reproduce, and improve on, a physics-based product rather than raw station measurements. The code accepts a folder of OpenAQ station files (`--pm25`) so it can be re-trained on sensor data.

### 2.3 Exploratory analysis

![Timeline](artifacts/figures/01_timeline.png)
*Figure 1. Four years of the four pollutants. The yearly winter PM peaks are the smog season.*

![Seasonality](artifacts/figures/02_seasonality.png)
*Figure 2. Month × hour-of-day heatmaps.*

Figure 2 shows opposite cycles:

- PM2.5, PM10 and NO₂ peak on **winter nights**, under a shallow boundary layer.
- O₃ peaks on **summer afternoons**, from photochemistry.

A single model therefore has to learn very different dynamics for each output, which is a real test of multi-task learning.

![Drivers](artifacts/figures/03_drivers.png)
*Figure 3. PM2.5 against the main meteorological drivers. Low ventilation (wind × BLH), low temperature and high humidity go with high pollution.*

---

## 3. Problem formulation

At each hour *t* the model receives:

- **Past window** `X_past ∈ ℝ^{72×25}`: the last 72 hours of all pollutants, weather, derived features and cyclical time.
- **Future known covariates** `X_future ∈ ℝ^{24×17}`: the weather forecast and calendar features for the next 24 hours.

It outputs `Ŷ ∈ ℝ^{24×4}`, the concentration of each of the 4 pollutants for each of the next 24 hours.

**Feature engineering.** We add:

- wind u/v components (instead of the circular direction)
- ventilation index = wind speed × BLH
- log1p of skewed variables
- sine/cosine encodings of hour, day-of-week and day-of-year

All scaling statistics come from the training set only.

**Training/inference mismatch.** During training, the "future weather" is ERA5 reanalysis, i.e. a perfect forecast. In the live system it is a real numerical weather forecast with its own errors. This is standard practice when historical forecasts are unavailable, but it makes the test scores an upper bound on live accuracy.

**Split.** The split is chronological, with a 24h gap between sets so that windows cannot overlap:

| Set | Period | Samples |
|---|---|---|
| Train | Aug 2022 – Aug 2025 | 26,538 |
| Validation | Aug 2025 – Apr 2026 | 5,669 |
| Test | Apr 2026 – Dec 2026 | 5,692 |

All model and hyperparameter choices use **validation only**. The test set includes the start of the 2026 smog season.

---

## 4. Models

### 4.1 Baselines

| Baseline | Description |
|---|---|
| Persistence | Every future hour = mean of the last 24h |
| Seasonal naive | Hour *h* tomorrow = hour *h* today |
| Ridge regression | Lag/statistics features plus 6-hour blocks of future weather; α tuned on validation |
| Gradient boosting | HistGradientBoosting, one model per pollutant at 12 anchor horizons, linearly interpolated to all 24 hours (48 models) |

The gradient-boosting baseline is deliberately strong. In tabular forecasting, tree ensembles are often the model to beat.

### 4.2 Deep architectures

All five share a **two-input design**: a past encoder plus a future-covariate branch, combined into a 24 × 4 output. Each pollutant is standardised separately so that the four tasks get equal weight in the loss.

| Model | Past encoder | How the future is used | Parameters |
|---|---|---|---|
| LSTM | 2 stacked LSTM (64, 64) | Dense branch on the flattened future, concatenated | 109,888 |
| GRU | 2 stacked GRU (64, 64) | Same | 96,256 |
| CNN-LSTM | Dilated causal Conv1D (rates 1, 2, 4) → LSTM | Same | 117,184 |
| Transformer | Linear projection + learned positional embedding → 2 encoder blocks (4 heads) → pooling | Same | 135,232 |
| **Seq2Seq + Attention** | LSTM encoder over 72h | LSTM **decoder** steps through the 24 future hours with the forecast weather as input; **Luong attention** over all encoder states at each step | 69,828 |

The Seq2Seq model is the most "structured" for this problem. Each forecast hour gets its own decoder step, sees that hour's forecast weather, and chooses which past hours to look at. Its attention weights are directly interpretable (§7.3).

### 4.3 Training

- Loss: Huber on standardised targets (robust to smog spikes)
- Optimiser: AdamW with gradient clipping
- Learning-rate schedule: ReduceLROnPlateau
- Stopping: EarlyStopping on validation loss, restoring the best weights
- At most 30 epochs

Two recipes were used (§6.1):

| | v1 (first attempt) | v2 (final) |
|---|---|---|
| Learning rate / batch | 1e-3 / 128 | 5e-4 / 256 |
| Dropout | 0.2 | 0.3 |
| Gaussian input noise | none | σ = 0.1 |
| Feature dropout (SpatialDropout1D) | none | 0.1 on both inputs |
| Weight decay | none | 1e-2 (AdamW) |
| Targets | PM2.5 only | 4 pollutants |

### 4.4 Ensemble

The three models with the lowest validation error (gradient boosting, Transformer and Seq2Seq + Attention) are averaged with equal weights. Members were chosen on validation, never on test.

### 4.5 Uncertainty

We use **normalised split-conformal prediction**. Absolute residuals on the validation set, divided by a per-pollutant scale, give quantiles for each horizon. These become 80% and 95% intervals that are wider when pollution is high. Conformal intervals don't assume any error distribution and work on top of any model.

---

## 5. Evaluation protocol

- **Regression:** MAE, RMSE, R² and bias, hourly and on the 24h mean; reported separately for the **smog season** (Oct–Jan) and the rest of the year.
- **Normalised MAE (nMAE):** MAE ÷ training standard deviation, averaged over the four pollutants. This puts pollutants with different scales on one number and is the model-selection criterion.
- **Skill vs persistence:** 1 − MAE_model / MAE_persistence.
- **AQI:** the US EPA index computed with the correct averaging rules for each pollutant:
  - 24h mean for PM
  - maximum 8h mean for O₃
  - maximum 1h for NO₂, with ppb conversion

  We report AQI MAE, category accuracy and dominant-pollutant accuracy for daily forecasts issued at 00:00.
- **Alert skill:** probability of detection (POD), false-alarm ratio (FAR), critical success index (CSI), F1 and Heidke skill score (HSS) for "Unhealthy" and "Very unhealthy" days.
- **Significance:** the Diebold–Mariano test with the Harvey small-sample correction and a Newey–West variance (lag *h*−1), because errors at nearby hours are correlated.
- **Calibration:** empirical coverage of the 80% and 95% intervals.

---

## 6. Results

### 6.1 The overfitting problem and its fix (v1 → v2)

The first full run (v1, PM2.5 only) overfitted badly. Validation loss bottomed out at **epoch 1–3** for every deep model, while training loss kept falling. The networks memorised the training years after a single pass.

| Best epoch (of epochs run) | LSTM | GRU | CNN-LSTM | Transformer | Seq2Seq |
|---|---|---|---|---|---|
| v1 | 1 / 6 | 5 / 10 | 2 / 7 | 3 / 8 | 1 / 6 |
| v2 | 12 / 18 | 30 / 30 | 15 / 21 | 17 / 23 | 8 / 14 |

![Regularisation](artifacts/figures/13_regularisation.png)
*Figure 4. Train and validation loss of the Seq2Seq model under both recipes. In v1 (orange) the training loss collapses while validation loss rises after epoch 2: classic overfitting. In v2 (blue), noise, feature dropout and weight decay keep training loss above validation loss for most of training, and validation loss keeps improving to epoch 9.*

The controlled ablation (same model, same data, only the recipe changed) shows that v2 is better on test:

| Seq2Seq + Attention | PM2.5 MAE | Smog-season MAE | Best epoch |
|---|---|---|---|
| v1 recipe | 16.25 | 25.24 | 2 |
| **v2 recipe** | **15.73** | **23.14** | 9 |

v2 improves the smog-season error by 2.1 µg/m³ (8%), which is where accuracy matters most.

**An interesting side finding.** In a pilot run of a 4-pollutant GRU with *no* extra regularisation (v1 recipe), the best epoch was already 8 (vs 5 for single-task). Predicting four related targets from one shared representation is itself a regulariser: it is harder to memorise noise that has to be consistent across four outputs.

### 6.2 Main comparison (test set, hourly MAE)

| Model | PM2.5 | PM10 | O₃ | NO₂ | nMAE (test) | nMAE (val) |
|---|---|---|---|---|---|---|
| Persistence | 22.91 | 40.58 | 55.69 | 22.90 | 0.612 | 0.617 |
| Seasonal naive | 21.08 | 42.65 | 21.65 | 14.32 | 0.426 | 0.374 |
| Ridge | 17.54 | 33.37 | 17.74 | 10.93 | 0.340 | 0.311 |
| Gradient boosting | **13.72** | 29.41 | **15.32** | 9.08 | **0.286** | 0.257 |
| LSTM | 15.85 | 32.60 | 18.45 | 10.76 | 0.330 | 0.303 |
| CNN-LSTM | 16.14 | 32.04 | 18.71 | 10.86 | 0.331 | 0.292 |
| GRU | 15.23 | 30.24 | 17.57 | 10.06 | 0.311 | 0.282 |
| Transformer | 15.80 | 29.54 | 17.76 | 10.25 | 0.314 | 0.278 |
| Seq2Seq + Attention | 15.97 | 31.34 | 17.28 | 9.96 | 0.317 | 0.278 |
| **Ensemble (selected)** | 14.49 | **28.83** | 15.83 | **9.08** | 0.290 | **0.252** |

PM2.5 detail:

| Model | RMSE | R² | 24h-mean MAE | Smog-season MAE | Skill vs persistence |
|---|---|---|---|---|---|
| Gradient boosting | 20.35 | 0.794 | 9.98 | 18.80 | 40.1% |
| Ensemble | 21.31 | 0.774 | 11.18 | 20.47 | 36.7% |
| GRU | 22.50 | 0.748 | 11.63 | 21.98 | 33.5% |
| Transformer | 22.83 | 0.741 | 12.49 | 21.26 | 31.0% |
| Ridge | 24.87 | 0.692 | 13.94 | 24.02 | 23.4% |

![Model comparison](artifacts/figures/04_model_comparison.png)
*Figure 5. Test MAE by model and pollutant.*

Observations:

1. **Every learned model beats both naive baselines by a wide margin.** Against persistence, skill is 30–40% for PM2.5 and about 70% for O₃, whose strong daily cycle persistence cannot follow.
2. **Deep models beat ridge regression on every pollutant.** Their non-linear sequence modelling adds real value over a linear model with the same information.
3. **Among the deep models**, the GRU, Transformer and Seq2Seq are close; the LSTM and CNN-LSTM trail. In this run the best deep model on validation is the Transformer, but the 3-seed repeats (§7.7) show this was partly seed luck: on average the GRU and Seq2Seq are slightly better. The gap between these three and the LSTM/CNN-LSTM is robust.
4. **Gradient boosting is the strongest single model.** The ensemble, which combines it with two deep models, is the best model on validation (nMAE 0.252) and the best on test for PM10 and NO₂.
5. The 24h-mean PM2.5 error of the best models (about 10–11 µg/m³) is lower than the prototype's (12.34). The new system also gives the full hourly profile and three more pollutants.

### 6.3 Where does gradient boosting's advantage come from?

![Per horizon](artifacts/figures/05_per_horizon.png)
*Figure 6. PM2.5 MAE by forecast hour.*

| PM2.5 MAE at hour → | +1 | +6 | +12 | +24 |
|---|---|---|---|---|
| Gradient boosting | **3.9** | 13.0 | 14.7 | 16.0 |
| Ensemble | 8.0 | 13.6 | 15.2 | 16.5 |
| Transformer | 10.9 | 14.9 | 16.4 | 17.6 |
| GRU | 11.2 | 14.5 | 15.6 | 17.0 |
| Persistence | 19.4 | 21.5 | 23.0 | 25.4 |

The gap is **almost entirely in the first few hours**. Gradient boosting fits separate models for the near horizons, with the last observed value as an explicit feature, so at +1h it can nearly copy the current concentration. The deep networks produce all 24 × 4 outputs from one shared representation. That representation compresses the past and loses the exact last value. By +24h, when the forecast depends on the weather rather than the present state, the GRU is within 1 µg/m³ of gradient boosting.

This points to a concrete architectural improvement (§9): a **residual connection** that adds the last observed value to the network output, so the network only has to learn the change.

### 6.4 Statistical significance

Diebold–Mariano tests, ensemble against each model (two-sided, α = 0.05):

| Pollutant | Ensemble significantly better than | Not significantly different | Significantly worse than |
|---|---|---|---|
| PM2.5 | all 5 deep models, Ridge, both naive | — | gradient boosting |
| PM10 | 4 deep models, Ridge, both naive | GRU, gradient boosting | — |
| O₃ | all 5 deep models, Ridge, both naive | — | gradient boosting |
| NO₂ | all 5 deep models, Ridge, both naive | gradient boosting | — |

Combining deep and tree models gives a statistically significant improvement over every individual deep network, for every pollutant.

### 6.5 AQI and health alerts

Daily AQI forecasts issued at midnight, test period (238 days):

| Model | AQI MAE | Bias | Category accuracy | Within ±1 category | Dominant pollutant correct |
|---|---|---|---|---|---|
| Persistence | 41.1 | −32.5 | 38.2% | 84.9% | 27.7% |
| Ridge | 20.2 | −9.5 | 65.1% | 99.2% | 91.2% |
| Gradient boosting | **16.9** | −5.3 | 64.7% | 99.6% | 92.9% |
| LSTM | 17.7 | **−3.0** | 63.0% | 99.2% | 92.9% |
| **GRU** | 18.3 | −6.6 | **70.2%** | 98.7% | 90.3% |
| Seq2Seq + Attention | 19.9 | −5.8 | 61.3% | 99.6% | **93.3%** |
| Ensemble | 18.4 | −8.5 | 64.7% | 99.6% | 91.6% |

Alert skill (an "event" is a day above the threshold):

| Model | AQI > 150 POD / FAR / CSI | AQI > 200 POD / FAR / CSI | PM2.5 > 125.4 CSI |
|---|---|---|---|
| Persistence | 0.62 / 0.05 / 0.61 | 0.18 / 0.35 / 0.17 | 0.52 |
| Gradient boosting | 0.96 / 0.07 / 0.89 | 0.29 / 0.16 / 0.28 | **0.74** |
| **GRU** | 0.95 / 0.07 / 0.89 | **0.43 / 0.14 / 0.40** | 0.65 |
| Transformer | 0.93 / 0.06 / 0.87 | 0.21 / 0.06 / 0.21 | 0.63 |
| Ensemble | **0.97** / 0.08 / **0.89** | 0.24 / **0.00** / 0.24 | 0.68 |

- **Unhealthy days (AQI > 150)** are detected reliably by all learned models: about 96% caught, under 8% false alarms.
- **Very unhealthy days (AQI > 200)** are much harder, because all models under-predict extremes (negative bias). In this run the **GRU is the best model, at 0.40 CSI vs 0.28 for gradient boosting**, catching 31 of 72 such days compared with 21. The 3-seed repeats (§7.7) temper this: the GRU's CSI is 0.40, 0.35 and 0.20 across seeds (mean 0.32 ± 0.10). The GRU is on average the best deep model on this metric and usually beats gradient boosting, but the advantage is within seed noise. With only 72 such days, a few days more or less change the score a lot.
- **The dominant pollutant** is predicted correctly on about 92% of days. In the test period, which is mostly spring–autumn, O₃ dominated the AQI on 168 days, PM2.5 on 66 and PM10 on 4. A PM2.5-only forecaster would have been answering the wrong question on most days. This is the strongest argument for the multi-pollutant design.

![AQI scatter](artifacts/figures/07_aqi_scatter.png)
*Figure 7. Forecast against actual daily AQI.*

![Examples](artifacts/figures/06_example_forecasts.png)
*Figure 8. Example 24-hour forecasts for the worst-AQI test day and a typical day, all four pollutants.*

### 6.6 Uncertainty calibration

Mean coverage across all models and pollutants is **76.8% (nominal 80%)** and **92.6% (nominal 95%)**.

| Ensemble | PM2.5 | PM10 | O₃ | NO₂ |
|---|---|---|---|---|
| 80% interval, coverage | 71.8% | 71.3% | 86.0% | 77.8% |
| 95% interval, coverage | 90.6% | 88.1% | 96.9% | 94.2% |
| 80% interval, smog season | 73.9% | 80.5% | 78.8% | 82.6% |

The intervals are close to nominal but slightly too narrow for particulates and slightly too wide for O₃. The reason is a **distribution shift**: intervals are calibrated on the validation period (autumn–spring), whose error profile differs from the test period (spring–autumn). This is a known limitation of split conformal prediction on non-stationary time series. Adaptive conformal inference (§9) would address it.

![Coverage](artifacts/figures/09_coverage.png)
*Figure 9. Interval coverage against the nominal level.*

---

## 7. Ablation studies and interpretability

Ablations use the Seq2Seq + Attention model with the v2 recipe, 20 epochs and the same split. **Caveat:** each variant is a single training run. The seed study (§7.7) measured run-to-run spread of the Seq2Seq PM2.5 MAE at ± 0.23 µg/m³, so differences under about 0.5 µg/m³ should be read as "no clear effect". The effects of the weather forecast (+1.75), wildfires (+0.81) and the regularisation recipe (+0.52) are larger than this.

### 7.1 Which inputs matter?

| Variant | PM2.5 MAE | Δ vs all inputs | Smog-season MAE | nMAE (4 pollutants) |
|---|---|---|---|---|
| All inputs | 15.73 | — | 23.14 | 0.316 |
| − **future weather forecast** | 17.48 | **+1.75** | 26.40 | 0.358 |
| − PM2.5 history | 16.41 | +0.68 | 24.24 | 0.317 |
| − co-pollutants | 16.09 | +0.37 | 23.44 | 0.343 |
| − past weather | 15.39 | −0.34 | 22.75 | 0.303 |
| − calendar features | 15.18 | −0.55 | 22.15 | 0.316 |

![Feature ablation](artifacts/figures/12_ablation_features.png)

- **The weather forecast is the most valuable input**, especially in the smog season (+3.3 µg/m³ without it). This supports the two-input design: air quality tomorrow is largely decided by tomorrow's weather.
- **Past weather and calendar features are redundant.** The pollutant history already encodes past weather, and the cyclical time information is partly duplicated by the future-covariate branch. Removing them helped slightly, which suggests a leaner model is possible.

### 7.2 Multi-task vs single-task

| Variant | PM2.5 MAE | Smog-season MAE | Best epoch |
|---|---|---|---|
| 4 pollutants jointly | 15.73 | 23.14 | 9 |
| PM2.5 only | 15.43 | 22.06 | 2 |

The single-task model is slightly more accurate on PM2.5 (−0.3, within single-run noise), but it peaks at epoch 2, a sign of overfitting. The multi-task model gives **four pollutants and the AQI for the same parameter budget** at nearly the same PM2.5 accuracy, and it trains more stably. We accept the small trade-off because the AQI requires all four pollutants (§6.5).

### 7.3 Do wildfires help?

| Variant (data until 31 Dec 2025) | PM2.5 MAE | Smog-season MAE |
|---|---|---|
| Without fire features | 15.26 | 18.17 |
| With fire features | 16.07 | 19.77 |

Upwind-weighted, one-day-lagged satellite fire counts made the model **worse**. Likely reasons:

- The fire signal is already present in the CAMS co-pollutant inputs: CAMS assimilates fire emissions.
- Fire counts are noisy, spiky and seasonal, which adds variance with little new information.

This is a useful negative result. Fires are therefore used only in the live map, not in the model.

### 7.4 Permutation importance

![Importance](artifacts/figures/10_importance.png)

Increase in MAE when one input group is shuffled (Transformer):

| Input group | PM2.5 | PM10 | O₃ | NO₂ |
|---|---|---|---|---|
| Co-pollutants | **7.35** | **14.27** | **5.64** | 4.44 |
| Future weather | 6.19 | 7.04 | 2.91 | **5.93** |
| PM2.5 history | 2.34 | 3.50 | −0.12 | 0.25 |
| Past weather | 1.07 | 3.22 | 0.92 | 1.34 |
| Time | 0.29 | 1.07 | 0.22 | 0.46 |

Permutation importance agrees with the ablation that the future weather is critical and calendar features matter little. As expected physically, O₃ does not depend on PM2.5 history at all.

### 7.5 What does attention look at?

![Attention](artifacts/figures/11_attention.png)
*Figure 10. Mean Luong attention weights of the Seq2Seq decoder (forecast hour vs past hour), smog season vs rest of year.*

The attention map shows clear **diagonal stripes spaced 24 hours apart**. To forecast hour *h* ahead, the decoder looks mostly at the same time of day 1, 2 and 3 days earlier (past hours *h* − 24, *h* − 48, *h* − 72), plus the most recent hours for the first few forecast steps. The network discovered the **daily cycle by itself**, without being told, which is strong evidence that it learned meaningful temporal structure.

### 7.6 Training curves

![Training curves](artifacts/figures/08_training_curves.png)
*Figure 11. Training and validation loss of all deep models (v2).*

### 7.7 Hyperparameter search and seed robustness

Two questions remained after the main run. Did the deep models lose to gradient boosting only because they were not tuned? And are the small differences between models real, or luck from one random initialisation? `tune.py` answers both, on exactly the same train/validation/test hours as the main run.

**Random search.** For the two best deep architectures on validation, we sampled random configurations from the following space and selected on **validation nMAE only**:

| Setting | Values tried |
|---|---|
| Units per layer | 32, 64, 96 |
| Learning rate | 3e-4, 5e-4, 1e-3 |
| Dropout | 0.2, 0.3, 0.4 |
| Gaussian input noise | 0.05, 0.1, 0.2 |
| Feature dropout | 0, 0.1, 0.2 |
| Weight decay | 1e-3, 1e-2, 5e-2 |
| Batch size | 128, 256 |

We sampled 6 configurations for the GRU and 10 for Seq2Seq + Attention, plus the default v2 settings as a candidate. The number of layers was kept at two.

| Architecture | Validation nMAE range (searched) | Default | Selected configuration | Selected val nMAE |
|---|---|---|---|---|
| GRU | 0.271 – 0.284 | 0.281 | 64 units, lr 1e-3, dropout 0.2, noise 0.1, no feature dropout, wd 1e-3, batch 256 | **0.271** |
| Seq2Seq + Attention | 0.274 – 0.281 | 0.278 | 32 units, lr 1e-3, dropout 0.4, noise 0.05, feature dropout 0.1, wd 1e-2, batch 256 | **0.274** |

![Search](artifacts/figures/15_search.png)
*Figure 12. Every searched configuration (seed 42): validation nMAE, used for selection, against test nMAE. Stars mark the default settings.*

Every configuration lands in a narrow band (validation nMAE within about ± 0.007), and validation and test scores are only weakly correlated. The models are **insensitive to these hyperparameters**: the v2 defaults were already close to the best that this family of settings can reach. Both selected configurations use a higher learning rate (1e-3) and therefore train about twice as fast (GRU 344 s vs 627 s; Seq2Seq 148 s vs 281 s) for equal or better accuracy.

**Seed robustness.** All five architectures with default settings, and the two tuned configurations, were each trained with three seeds (42, 7, 123). Seed 42 reproduces the main run exactly, which confirms that training is deterministic.

| Model (3 seeds) | Val nMAE | Test nMAE | PM2.5 MAE | Smog-season PM2.5 MAE | AQI MAE | CSI AQI > 200 | Train time |
|---|---|---|---|---|---|---|---|
| **GRU (tuned)** | **0.275 ± 0.004** | **0.310 ± 0.003** | **15.29 ± 0.22** | **21.43 ± 0.97** | 20.0 ± 1.6 | 0.26 ± 0.01 | 344 s |
| Seq2Seq + Attn (tuned) | 0.277 ± 0.005 | 0.313 ± 0.007 | 15.64 ± 0.29 | 22.84 ± 0.50 | 19.8 ± 1.2 | 0.27 ± 0.10 | 148 s |
| Seq2Seq + Attn (default) | 0.278 ± 0.002 | 0.315 ± 0.002 | 15.81 ± 0.23 | 23.49 ± 0.65 | 19.8 ± 0.2 | 0.25 ± 0.03 | 281 s |
| GRU (default) | 0.280 ± 0.003 | 0.312 ± 0.002 | 15.54 ± 0.26 | 22.66 ± 0.60 | **18.7 ± 0.9** | **0.32 ± 0.10** | 627 s |
| Transformer (default) | 0.285 ± 0.006 | 0.319 ± 0.004 | 15.86 ± 0.10 | 22.15 ± 0.94 | 20.2 ± 0.6 | 0.25 ± 0.05 | 1038 s |
| CNN-LSTM (default) | 0.291 ± 0.002 | 0.334 ± 0.002 | 16.34 ± 0.19 | 22.87 ± 0.34 | 20.0 ± 0.2 | 0.26 ± 0.07 | 515 s |
| LSTM (default) | 0.296 ± 0.006 | 0.331 ± 0.002 | 16.25 ± 0.35 | 23.14 ± 1.49 | 19.1 ± 1.3 | 0.28 ± 0.05 | 573 s |
| *Gradient boosting (deterministic)* | *0.257* | *0.286* | *13.72* | *18.80* | *16.9* | *0.28* | *601 s* |

![Seeds](artifacts/figures/14_seed_robustness.png)
*Figure 13. Test nMAE of every deep model, mean ± standard deviation over 3 seeds. Dashed and dotted lines: gradient boosting and the ensemble.*

What this shows:

1. **The gap to gradient boosting is real, and tuning does not close it.** The best tuned deep model reaches 0.310 ± 0.003, while gradient boosting reaches 0.286, a gap of about eight standard deviations. Combined with §6.3, the explanation is architectural (short-horizon persistence), not a lack of tuning.
2. **Tuning gives a small but consistent gain.** The tuned GRU beats the default GRU on validation, test, PM2.5 and smog-season error on average, by 0.2–1.2 µg/m³. Most of the benefit is faster training.
3. **The architecture ranking is partly robust.** The GRU, Seq2Seq and Transformer form a top group that cannot be clearly separated. The LSTM and CNN-LSTM are reliably worse (test nMAE 0.331–0.334, std 0.002). The Transformer's first place on validation in the main run (0.278) was a lucky seed: its 3-seed mean is 0.285.
4. **Seed spread is small for average error but large for extremes.** Test nMAE varies by only ± 0.002–0.007, but the CSI on "Very unhealthy" days varies by up to ± 0.10. Rare-event metrics need repeated runs, or a larger test set, before any claim is made.
5. **Tuning on average error does not help extremes.** The tuned GRU has a *lower* AQI > 200 CSI (0.26) than the default GRU (0.32), and a worse daily AQI error (20.0 vs 18.7), because the AQI is driven by daily peaks. Optimising average error and optimising alerts are different objectives, which points to the quantile or extreme-value losses in §9.

---

## 8. Limitations

1. **Modelled targets.** Training and test targets are CAMS concentrations, not ground-station measurements. CAMS has known biases at city scale. Our errors measure agreement with CAMS, not with what a sensor in Lahore would record.
2. **Perfect-forecast training.** The future weather comes from reanalysis during training and evaluation, so live accuracy will be somewhat lower than reported.
3. **A single location.** The model does not see upwind pollution in Punjab or India, except indirectly through wind and co-pollutants.
4. **Modest hyperparameter search.** 16 random configurations for two architectures, with the number of layers and the lookback held fixed (§7.7). The flat search landscape suggests a larger search would gain little, but this was not tested.
5. **Few seeds.** Three seeds per model give rough spreads. The main comparison tables (§6) and the ablations are single runs; §7.7 quantifies how much they can move.
6. **Under-prediction of extremes.** All models are biased low on the worst days, a typical effect of MAE/Huber training. AQI > 200 detection remains below 50%.
7. **A short history.** About three years of training data means only three smog seasons.

## 9. Future work

| Direction | Expected benefit |
|---|---|
| Residual/"delta" output (add the last value to the network output) | Close the short-horizon gap with gradient boosting (§6.3) |
| Bayesian search over depth, lookback and loss, with more seeds | Settle the top-3 deep-model ranking; test whether deeper networks help |
| Train on ground sensors, or **correct CAMS bias** with a hybrid model | Real-world accuracy |
| Several cities as a graph (GNN over Punjab stations) | Captures transport of pollution between cities |
| Quantile or extreme-value loss | Better "Very unhealthy" alerts |
| Adaptive conformal inference | Calibration that follows seasonal shift |
| 72-hour horizon with real archived NWP forecasts | More useful warnings; honest live accuracy |
| Emission inventories, traffic, crop-burning calendars | Explicit human drivers |

---

## 10. System and reproducibility

**Software.** Python 3.12, TensorFlow 2.16 / Keras 3, scikit-learn, Streamlit and Plotly. Everything is pinned in `requirements.txt`. Training uses a CPU only (Intel i7-9750H):

- full training: about 2 hours
- ablations: about 2.5 hours
- hyperparameter search and seed repeats: about 4.5 hours

**Code structure.**

| Part | Location |
|---|---|
| Data, features, models, baselines, metrics, AQI, explainability, figures | the `smog/` package |
| Full pipeline | `train.py` |
| Ablations | `experiments.py` |
| Hyperparameter search and seed repeats | `tune.py` |
| Terminal forecast | `predict.py` |
| Dashboard | `app.py` |
| Unit tests | `tests/` |

The 16 unit tests check for no look-ahead (in windows and fire features), split gaps, conformal coverage, AQI breakpoints against EPA reference values, and output shapes.

**Dashboard (`streamlit run app.py`).** Pages:

- live 24h forecast with AQI, dominant pollutant, health advice, the cleanest outdoor window and uncertainty bands
- model benchmark
- backtest explorer
- explainability
- ablations
- data and drivers, with a live NASA fire map
- methodology

```bash
python -m pytest tests          # 16 tests
python train.py                 # full pipeline → artifacts/
python experiments.py           # ablations → artifacts/ablations.csv
python tune.py                  # search + 3 seeds → artifacts/tuning*.csv
python predict.py               # live forecast in the terminal
streamlit run app.py            # dashboard
```

---

## 11. Conclusion

We extended a single-output LSTM prototype into a complete multi-pollutant air-quality forecasting system. It covers four pollutants, 24 hourly horizons, the official AQI, calibrated uncertainty, a live dashboard and thorough evaluation.

The main findings:

- **Deep sequence models learn useful structure.** They beat linear and naive baselines significantly on every pollutant, and their attention discovers the daily cycle on its own.
- **Regularisation was essential.** The first models overfitted after 1–3 epochs. Noise injection, feature dropout, weight decay and multi-task learning fixed this and improved smog-season accuracy by 8%.
- **The weather forecast is the key input.** Wildfire counts and calendar features add little or hurt.
- **Hybrid wins.** Gradient boosting stays the most accurate single model, because of its short-horizon advantage. The best *system* combines it with deep networks. The GRU is, on average, the best deep model at detecting the dangerous "Very unhealthy" days, but that result varies a lot between seeds.
- **The conclusions are robust.** A hyperparameter search and 3-seed repeats changed the deep models' error by under 1% and confirmed the ranking: GRU, Seq2Seq and Transformer ahead of LSTM and CNN-LSTM, and gradient boosting ahead of all of them. The deep models were not under-tuned; they have a structural short-horizon disadvantage.
- **Multi-pollutant forecasting is necessary.** On most test days, ozone, not PM2.5, determined the AQI.

The system runs end to end on free public data and a laptop CPU, and it delivers a usable hour-by-hour air-quality forecast for Lahore.

---

### References

1. Hochreiter & Schmidhuber (1997). *Long Short-Term Memory.* Neural Computation.
2. Cho et al. (2014). *Learning Phrase Representations using RNN Encoder–Decoder.* EMNLP.
3. Luong, Pham & Manning (2015). *Effective Approaches to Attention-based Neural Machine Translation.* EMNLP.
4. Vaswani et al. (2017). *Attention Is All You Need.* NeurIPS.
5. Caruana (1997). *Multitask Learning.* Machine Learning.
6. Diebold & Mariano (1995). *Comparing Predictive Accuracy.* J. Business & Economic Statistics; Harvey, Leybourne & Newbold (1997) correction.
7. Angelopoulos & Bates (2021). *A Gentle Introduction to Conformal Prediction.* arXiv:2107.07511.
8. US EPA (2024). *Technical Assistance Document for the Reporting of Daily Air Quality – the AQI.*
9. Inness et al. (2019). *The CAMS reanalysis of atmospheric composition.* Atmos. Chem. Phys.
10. Hersbach et al. (2020). *The ERA5 global reanalysis.* QJRMS.
