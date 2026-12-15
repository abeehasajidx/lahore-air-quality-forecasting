"""Lahore smog forecasting dashboard.      streamlit run app.py      (run train.py first)"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from smog import aqi as A
from smog import config as C
from smog import metrics as M
from smog.models import NICE

st.set_page_config(page_title="Lahore Smog Forecaster", page_icon="🌫️", layout="wide")

if not (C.ARTIFACTS / "meta.json").exists():
    st.error("No trained models found. Run `python train.py` first.")
    st.stop()

PAGES = ["Live forecast", "Model benchmark", "Backtest explorer", "Explainability",
         "Ablation studies", "Data & drivers", "Methodology"]
PN = C.POLLUTANT_NAMES
BAND_COLORS = {b[1]: b[2] for b in C.AQI_BANDS}
BAND_NAMES = [b[1] for b in C.AQI_BANDS]


# ----------------------------------------------------------------------------- loaders
@st.cache_data
def meta():
    return json.load(open(C.ARTIFACTS / "meta.json"))


@st.cache_data
def csv(name, **kw):
    path = C.ARTIFACTS / name
    return pd.read_csv(path, **kw) if path.exists() else None


@st.cache_data
def test_set():
    z = np.load(C.ARTIFACTS / "test_predictions.npz")
    return pd.to_datetime(z["times"]), z["Y"], {k[2:]: z[k] for k in z.files if k.startswith("P_")}


@st.cache_data
def jload(name):
    p = C.ARTIFACTS / name
    return json.load(open(p)) if p.exists() else None


@st.cache_resource(show_spinner="Loading models...")
def models():
    from smog.forecast import load_models
    return load_models(meta())


@st.cache_data(ttl=1800, show_spinner="Fetching live pollution and weather...")
def live_frame(source):
    from smog.forecast import fetch_live
    return fetch_live(source)


@st.cache_data(ttl=3600, show_spinner="Fetching NASA FIRMS fires...")
def live_fires():
    from smog.data import haversine_km, live_fires as lf
    f = lf()
    f["distance_km"] = haversine_km(f.latitude.to_numpy(), f.longitude.to_numpy())
    return f[f.distance_km <= C.FIRE_RADIUS_KM]


@st.cache_data(show_spinner="Loading history...")
def history():
    from smog.data import load_history
    m = meta()
    return load_history(m.get("pm25_folder"), end=m["end"])[0]


def badge(name, color, text=None):
    dark = name in ("Unhealthy", "Very unhealthy", "Hazardous")
    return (f"<span style='background:{color};color:{'white' if dark else 'black'};padding:4px 12px;"
            f"border-radius:12px;font-weight:600'>{text or name}</span>")


def band_shapes(fig, pollutant, ymax):
    """Shade the chart with the concentration ranges of each AQI category for this pollutant."""
    factor = C.UGM3_PER_PPB.get(pollutant, 1.0)
    lo = 0.0
    for (_, hi), (_, name, color, _) in zip(C.AQI_BREAKPOINTS[pollutant], C.AQI_BANDS):
        hi_ug = hi * factor
        if lo < ymax:
            fig.add_hrect(y0=lo, y1=min(hi_ug, ymax), fillcolor=color, opacity=0.09, line_width=0, layer="below")
        lo = hi_ug


def interval(P, key, level):
    q = M_["conformal"].get(key)
    return M.conformal_interval(P, q, level, M_["floors"]) if q else (None, None)


M_ = meta()
T = M_["targets"]
st.sidebar.title("🌫️ Lahore Smog Forecaster")
page = st.sidebar.radio("Page", PAGES, label_visibility="collapsed")
st.sidebar.caption(
    f"Forecasts **{', '.join(PN[t] for t in T)}** and the US AQI  \n"
    f"Source: **{'CAMS model (Open-Meteo)' if M_['source'] == 'modelled' else 'OpenAQ ground sensor'}**  \n"
    f"Data {M_['start']} → {M_['end']}  \nTrained {M_['trained_at']} (recipe {M_.get('recipe', 'v1')})  \n"
    f"Best model (validation): **{NICE[M_['best']]}**")
if M_.get("quick"):
    st.sidebar.warning("These artifacts come from a `--quick` smoke-test run.")


# ============================================================================= live
if page == "Live forecast":
    st.title("Lahore air quality: next 24 hours")
    if M_["source"] == "modelled":
        st.caption("Pollution history comes from the CAMS atmospheric model, not ground sensors; weather for the "
                   "next 24 h comes from the Open-Meteo numerical weather forecast.")
    from smog.forecast import best_hours, build_input, run_models
    try:
        live = build_input(live_frame(M_["source"]), M_)
    except Exception as e:  # network or API problems
        st.error(f"Live data unavailable: {e}")
        st.stop()
    if live.problems:
        st.warning("No trustworthy forecast right now: " + "; ".join(live.problems))
        st.stop()

    fc = run_models(models(), live, M_)
    choices = list(dict.fromkeys(k for k in [M_["best"], "ensemble", *M_["deep_models"], *M_["classical_models"],
                                             "persistence", "seasonal_naive"] if k in fc))
    c1, c2 = st.columns([2, 1])
    chosen = c1.selectbox("Model", choices,
                          format_func=lambda k: NICE[k] + (" ★ best on validation" if k == M_["best"] else ""))
    show_all = c2.toggle("Overlay all models", value=False)
    hours = pd.date_range(live.issue_time, periods=M_["horizon"], freq="h")
    P = fc[chosen]                                             # (H, K)
    conc = {t: P[:, k] for k, t in enumerate(T)}
    aqi_day, dominant, subs = A.daily_aqi(conc)
    aqi_hour, dom_hour, _ = A.hourly_aqi(conc)
    name, color, advice = A.band(aqi_day)

    k1, k2, k3, k4 = st.columns(4)
    k1.markdown(f"**Tomorrow's US AQI**<br><span style='font-size:2.6rem;font-weight:700;color:{color}'>"
                f"{aqi_day:.0f}</span>", unsafe_allow_html=True)
    k2.markdown(f"**Category**<br>{badge(name, color)}", unsafe_allow_html=True)
    k3.metric("Dominant pollutant", PN[str(dominant)])
    peak = int(np.argmax(aqi_hour))
    k4.metric("Worst hour", f"{hours[peak]:%H:%M}", f"AQI {aqi_hour[peak]:.0f} ({PN[str(dom_hour[peak])]})",
              delta_color="off")
    st.info(f"**Health advice:** {advice}")
    bh = best_hours(aqi_hour, hours)
    if bh:
        st.success(f"**Cleanest daytime window:** {bh[0]:%H:%M}–{(bh[1] + pd.Timedelta(hours=1)):%H:%M} "
                   f"(AQI about {bh[2]:.0f}) - best time for a walk or opening windows.")

    st.subheader("Hour-by-hour AQI")
    strip = pd.DataFrame({"time": hours, "AQI": aqi_hour, "category": [A.band(v)[0] for v in aqi_hour],
                          "driven by": [PN[str(d)] for d in dom_hour]})
    bar = px.bar(strip, x="time", y="AQI", color="category", hover_data=["driven by"],
                 color_discrete_map=BAND_COLORS, category_orders={"category": BAND_NAMES})
    bar.update_layout(height=260, margin=dict(t=10), xaxis_title=None, bargap=0.05)
    st.plotly_chart(bar, width="stretch")
    st.caption("Hourly AQI is indicative (each hour against the tables). The headline AQI uses the official "
               "averaging: 24 h mean for PM2.5 and PM10, worst 8 h for ozone, worst hour for NO₂.")

    st.subheader("Pollutant forecasts")
    st.dataframe(pd.DataFrame({"Pollutant": [PN[t] for t in T],
                               "24 h mean (µg/m³)": [P[:, k].mean() for k in range(len(T))],
                               "Peak (µg/m³)": [P[:, k].max() for k in range(len(T))],
                               "Sub-AQI": [float(subs[t]) for t in T],
                               "Category": [A.band(subs[t])[0] for t in T]}).round(0),
                 hide_index=True, width="stretch")
    tabs = st.tabs([PN[t] for t in T])
    for k, (tab, t) in enumerate(zip(tabs, T)):
        with tab:
            fig = go.Figure()
            hist = live.history[t]
            p = P[:, k]
            ymax = max(hist.max(), p.max()) * 1.35
            for lvl, alpha in ((0.95, 0.12), (0.8, 0.25)):
                lo, hi = interval(P, chosen, lvl)
                if lo is not None:
                    ymax = max(ymax, hi[:, k].max() * 1.05)
                    fig.add_trace(go.Scatter(x=np.r_[hours, hours[::-1]], y=np.r_[hi[:, k], lo[::-1, k]],
                                             fill="toself", fillcolor=f"rgba(42,111,219,{alpha})", line_width=0,
                                             name=f"{int(lvl * 100)}% interval", hoverinfo="skip"))
            fig.add_trace(go.Scatter(x=hist.index, y=hist, name="Recent (CAMS)", line=dict(color="black", width=2)))
            if show_all:
                for key, v in fc.items():
                    if key != chosen:
                        fig.add_trace(go.Scatter(x=hours, y=v[:, k], name=NICE[key], line=dict(width=1), opacity=0.6))
            fig.add_trace(go.Scatter(x=hours, y=p, name=NICE[chosen], line=dict(color="#2a6fdb", width=3)))
            band_shapes(fig, t, ymax)
            fig.add_vline(x=live.issue_time, line_dash="dot", line_color="grey")
            fig.update_layout(height=400, yaxis_title=f"{PN[t]} (µg/m³)", yaxis_range=[0, ymax],
                              hovermode="x unified", margin=dict(t=10), legend=dict(orientation="h", y=-0.15))
            st.plotly_chart(fig, width="stretch")

    with st.expander("Weather driving this forecast (NWP forecast for the next 24 h)"):
        fw = live.future_weather
        w1, w2 = st.columns(2)
        f1 = px.line(fw, y="boundary_layer_height", title="Boundary-layer height, m (low = pollution trapped)")
        f2 = px.line(fw, y="wind_speed_10m", title="Wind speed, km/h")
        for f, col in ((f1, w1), (f2, w2)):
            f.update_layout(height=260, showlegend=False, margin=dict(t=40), xaxis_title=None, yaxis_title=None)
            col.plotly_chart(f, width="stretch")
        st.caption(f"Data age: latest observation is {live.data_age_hours:.0f} h old.")

    with st.expander("Every model's AQI for tomorrow"):
        rows = []
        for key, v in fc.items():
            a_, d_, _ = A.daily_aqi({t: v[:, k] for k, t in enumerate(T)})
            rows.append({"Model": NICE[key], "AQI": float(a_), "Category": A.band(a_)[0], "Dominant": PN[str(d_)],
                         **{f"{PN[t]} mean": v[:, k].mean() for k, t in enumerate(T)}})
        st.dataframe(pd.DataFrame(rows).sort_values("AQI").round(0), hide_index=True, width="stretch")


# ============================================================================= benchmark
elif page == "Model benchmark":
    st.title("How the models compare on unseen data")
    s = M_["split"]
    st.caption(f"Chronological split. Train until {s['train_end'][:10]}, validate until {s['val_end'][:10]}, "
               f"test {s['val_end'][:10]} → {s['test_end'][:10]} ({s['n_test']:,} forecasts). Model selection "
               f"(mean of each pollutant's MAE ÷ its spread) and interval calibration use validation only.")
    t = csv("metrics.csv")
    aq = csv("aqi.csv")
    b = aq.set_index("key").loc[M_["best"]]
    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Best model", NICE[M_["best"]])
    a2.metric("Daily AQI error", f"±{b['AQI_MAE']:.0f} points")
    a3.metric("AQI category correct", f"{b['category_accuracy'] * 100:.0f}%")
    a4.metric("Within one category", f"{b['within_one_category'] * 100:.0f}%")

    pol = st.radio("Pollutant", T, format_func=PN.get, horizontal=True)
    g = t[t.pollutant == pol].sort_values("hourly_MAE")
    cols = {"Model": "Model", "hourly_MAE": "MAE", "hourly_RMSE": "RMSE", "hourly_R2": "R²",
            "24h_MAE": "24h-mean MAE", "24h_R2": "24h-mean R²", "smog_MAE": "Smog MAE",
            "clean_MAE": "Rest-of-year MAE", "skill_vs_persistence": "Skill", "test_nMAE": "nMAE (all 4)",
            "params": "Parameters", "train_s": "Train time (s)"}
    show = g[[c for c in cols if c in g]].rename(columns=cols)
    st.dataframe(show.style.format(precision=2, thousands=",", na_rep="–")
                 .highlight_min(subset=["MAE", "RMSE"], color="#c8e6c9"), hide_index=True, width="stretch")

    l, r = st.columns(2)
    long = g.melt(id_vars="Model", value_vars=[c for c in ("hourly_MAE", "smog_MAE", "clean_MAE") if c in g],
                  var_name="Subset", value_name="MAE")
    long["Subset"] = long["Subset"].map({"hourly_MAE": "All", "smog_MAE": "Smog season", "clean_MAE": "Rest of year"})
    f = px.bar(long, y="Model", x="MAE", color="Subset", barmode="group", orientation="h",
               title=f"{PN[pol]} MAE by season (µg/m³)")
    f.update_layout(height=430, yaxis={"categoryorder": "total descending"})
    l.plotly_chart(f, width="stretch")
    ph = csv("per_horizon.csv")
    f = px.line(ph[ph.pollutant == pol], x="hours_ahead", y="MAE", color="Model", title="Error vs lead time")
    f.update_layout(height=430, xaxis_title="Hours ahead")
    r.plotly_chart(f, width="stretch")

    st.subheader("Air Quality Index (all four pollutants combined)")
    st.dataframe(aq.drop(columns="key").rename(columns={
        "AQI_MAE": "Daily AQI MAE", "AQI_bias": "Bias", "category_accuracy": "Category acc.",
        "within_one_category": "±1 category", "dominant_pollutant_accuracy": "Dominant pollutant acc."})
        .style.format(precision=2), hide_index=True, width="stretch")

    st.subheader("Warning skill: will tomorrow be an unhealthy day?")
    st.caption("One forecast per day issued at midnight. POD = share of bad days caught, FAR = share of warnings "
               "that were false alarms, CSI = hits / (hits + misses + false alarms), HSS = Heidke skill score.")
    ev = csv("events.csv")
    thr = st.radio("Event", ev["Threshold"].unique(), horizontal=True)
    e = ev[ev["Threshold"] == thr].sort_values("CSI", ascending=False)
    st.dataframe(e[["Model", "events", "hits", "misses", "false_alarms", "POD", "FAR", "CSI", "F1", "HSS"]]
                 .style.format(precision=2, na_rep="–"), hide_index=True, width="stretch")

    l, r = st.columns(2)
    cm = csv("confusion.csv", index_col=0)
    f = px.imshow(cm, text_auto=True, color_continuous_scale="Blues",
                  title=f"Daily AQI category: observed vs forecast ({NICE[M_['best']]})")
    f.update_layout(height=420)
    l.plotly_chart(f, width="stretch")
    with r:
        st.markdown(f"**Is the best model significantly better?** (Diebold–Mariano on {PN[pol]} 24 h-mean "
                    "squared errors, Newey–West variance for overlapping forecasts)")
        dm = csv("dm_tests.csv")
        st.dataframe(dm[dm.Pollutant == PN[pol]].drop(columns="Pollutant")
                     .style.format({"DM": "{:.2f}", "p_value": "{:.4f}"}), hide_index=True, width="stretch")

    st.subheader("Uncertainty: conformal prediction intervals")
    cov = csv("coverage.csv")
    st.dataframe(cov[cov.Pollutant == PN[pol]].drop(columns=["key", "Pollutant"]).style.format(precision=3),
                 hide_index=True, width="stretch")
    st.caption("Normalised split-conformal intervals: calibrated on validation residuals relative to the forecast "
               "level, so they widen when concentrations (and errors) are high.")

    hist = jload("history.json")
    if hist:
        st.subheader("Training curves")
        rows = [{"Model": NICE[n], "Epoch": i + 1, "Loss": v, "Split": sp}
                for n, h in hist.items() for sp, key in (("train", "loss"), ("validation", "val_loss"))
                for i, v in enumerate(h[key])]
        f = px.line(pd.DataFrame(rows), x="Epoch", y="Loss", color="Model", line_dash="Split")
        f.update_layout(height=380)
        st.plotly_chart(f, width="stretch")


# ============================================================================= backtest
elif page == "Backtest explorer":
    st.title("Replay any day from the test period")
    times, Y, P = test_set()
    daily = np.where(times.hour == 0)[0]
    aqi_obs, dom_obs, _ = A.daily_aqi({t: Y[daily][:, :, k] for k, t in enumerate(T)})
    lookup = dict(zip(times[daily].date, zip(daily, aqi_obs)))
    worst = times[daily[int(np.argmax(aqi_obs))]].date()
    pick = st.select_slider("Forecast issued at midnight on", options=list(lookup), value=worst,
                            format_func=lambda d: f"{d:%d %b %Y}  (AQI {lookup[d][1]:.0f})")
    i = int(lookup[pick][0])
    c1, c2 = st.columns([1, 2])
    pol = c1.radio("Pollutant", T, format_func=PN.get, horizontal=True)
    k = T.index(pol)
    shown = c2.multiselect("Models", list(P), default=list(dict.fromkeys([M_["best"], "ensemble", "persistence"])),
                           format_func=NICE.get)
    hours = pd.date_range(times[i], periods=M_["horizon"], freq="h")
    fig = go.Figure()
    lo, hi = interval(P[M_["best"]][i], M_["best"], 0.8)
    if lo is not None:
        fig.add_trace(go.Scatter(x=np.r_[hours, hours[::-1]], y=np.r_[hi[:, k], lo[::-1, k]], fill="toself",
                                 fillcolor="rgba(42,111,219,0.18)", line_width=0,
                                 name=f"80% interval ({NICE[M_['best']]})"))
    fig.add_trace(go.Scatter(x=hours, y=Y[i, :, k], name="Actual", line=dict(color="black", width=3)))
    for key in shown:
        fig.add_trace(go.Scatter(x=hours, y=P[key][i, :, k], name=NICE[key], line=dict(width=2)))
    band_shapes(fig, pol, max(Y[i, :, k].max(), max(P[key][i, :, k].max() for key in P)) * 1.3)
    fig.update_layout(height=430, yaxis_title=f"{PN[pol]} (µg/m³)", hovermode="x unified", margin=dict(t=10))
    st.plotly_chart(fig, width="stretch")
    rows = []
    for key in P:
        a_, d_, _ = A.daily_aqi({t: P[key][i, :, kk] for kk, t in enumerate(T)})
        rows.append({"Model": NICE[key], f"{PN[pol]} MAE": np.abs(P[key][i, :, k] - Y[i, :, k]).mean(),
                     "Forecast AQI": float(a_), "Actual AQI": float(lookup[pick][1]), "Category": A.band(a_)[0],
                     "Dominant": PN[str(d_)]})
    st.dataframe(pd.DataFrame(rows).sort_values(f"{PN[pol]} MAE").round(1), hide_index=True, width="stretch")

    st.subheader("The whole test period: daily AQI")
    aqi_best, _, _ = A.daily_aqi({t: P[M_["best"]][daily][:, :, kk] for kk, t in enumerate(T)})
    aqi_pers, _, _ = A.daily_aqi({t: P["persistence"][daily][:, :, kk] for kk, t in enumerate(T)})
    df = pd.DataFrame({"Actual": aqi_obs, NICE[M_["best"]]: aqi_best, "Persistence": aqi_pers}, index=times[daily])
    f = px.line(df, labels={"value": "US AQI", "index": ""})
    f.update_layout(height=360, hovermode="x unified")
    st.plotly_chart(f, width="stretch")


# ============================================================================= explain
elif page == "Explainability":
    st.title("What the network has learned")
    imp = jload("importance.json")
    if not imp:
        st.info("Run train.py to compute explanations.")
        st.stop()
    st.caption(f"Analysed model: **{NICE[imp['model']]}** (best deep model on validation), on test windows.")
    perm = pd.DataFrame([{"Input group": g, "Pollutant": PN[t], "Increase in MAE": d[t][0], "std": d[t][1]}
                         for g, d in imp["permutation"].items() for t in T])
    f = px.bar(perm, y="Input group", x="Increase in MAE", color="Pollutant", error_x="std", barmode="group",
               orientation="h", title="Permutation importance: µg/m³ of 24 h-mean error added when a group is shuffled")
    f.update_layout(height=430)
    st.plotly_chart(f, width="stretch")
    pol = st.radio("Saliency for", T, format_func=PN.get, horizontal=True)
    l, r = st.columns(2)
    fs = pd.Series(imp["saliency"][pol]["features"]).sort_values().tail(15)
    f = px.bar(fs, orientation="h", title=f"Gradient × input: top 15 inputs for {PN[pol]}")
    f.update_layout(height=420, showlegend=False, yaxis_title=None, xaxis_title="share")
    l.plotly_chart(f, width="stretch")
    sal = np.array(imp["saliency"][pol]["temporal"])
    f = px.bar(x=-np.arange(len(sal), 0, -1), y=sal, labels={"x": "Hours before forecast time", "y": "share"},
               title=f"How far back the model looks for {PN[pol]}")
    f.update_layout(height=420)
    r.plotly_chart(f, width="stretch")
    keys = [k for k in ("attention_smog", "attention_clean") if k in imp] or [k for k in ("attention_all",) if k in imp]
    if keys:
        st.subheader("Seq2Seq attention: which past hours each forecast hour attends to")
        cols = st.columns(len(keys))
        for col, key in zip(cols, keys):
            a = np.array(imp[key])
            f = px.imshow(a, aspect="auto", color_continuous_scale="Viridis", origin="upper",
                          x=-np.arange(a.shape[1], 0, -1), y=np.arange(1, a.shape[0] + 1),
                          labels={"x": "past hour", "y": "forecast hour", "color": "weight"},
                          title={"attention_smog": "Smog season", "attention_clean": "Rest of year",
                                 "attention_all": "All test windows"}[key])
            col.plotly_chart(f, width="stretch")
        st.caption("Diagonal stripes 24 h apart mean the decoder looks at the same clock hour on previous days: "
                   "the network discovered the daily cycle on its own.")


# ============================================================================= ablations
elif page == "Ablation studies":
    st.title("Ablation studies")
    ab = csv("ablations.csv")
    if ab is None or "pm25_MAE" not in ab:
        st.info("Run `python experiments.py` to fill this page.")
        st.stop()
    st.caption("Each study retrains the best deep architecture; every variant in a study is scored on the same "
               "test hours. Differences below ~0.5 µg/m³ are within run-to-run noise (single seed).")
    titles = {"regularisation": "Does regularisation fix the overfitting? (v1 vs v2 training recipe)",
              "multitask": "Does learning four pollutants together help PM2.5?",
              "features": "Which inputs matter? (one group removed at a time)",
              "lookback": "How much history does the model need?",
              "fires": "Do NASA FIRMS crop-fire detections help?"}
    for study, g in ab.groupby("study", sort=False):
        st.subheader(titles.get(study, study))
        f = px.bar(g, x="pm25_MAE", y="variant", orientation="h", color="role", text="pm25_MAE",
                   color_discrete_map={"baseline": "#2a6fdb", "variant": "#e8743b"})
        f.update_traces(texttemplate="%{text:.2f}")
        f.update_layout(height=90 + 45 * len(g), xaxis_title="PM2.5 test MAE (µg/m³)", yaxis_title=None,
                        yaxis={"categoryorder": "total descending"}, showlegend=False, margin=dict(t=10))
        st.plotly_chart(f, width="stretch")
        if study == "regularisation":
            curves = jload("regularisation_curves.json")
            if curves:
                rows = [{"Recipe": r, "Split": sp, "Epoch": i + 1, "Loss": v} for r in ("v1", "v2") if r in curves
                        for sp, key in (("train", "loss"), ("validation", "val_loss"))
                        for i, v in enumerate(curves[r][key])]
                f = px.line(pd.DataFrame(rows), x="Epoch", y="Loss", color="Recipe", line_dash="Split",
                            color_discrete_map={"v1": "#e8743b", "v2": "#2a6fdb"})
                f.update_layout(height=320)
                st.plotly_chart(f, width="stretch")
        st.dataframe(g.drop(columns=["study"]).style.format(precision=2, na_rep="–"), hide_index=True, width="stretch")


# ============================================================================= data
elif page == "Data & drivers":
    st.title("What drives Lahore's air pollution")
    h = history()
    tab1, tab2, tab3 = st.tabs(["Seasonal patterns", "Meteorology", "Crop fires"])
    with tab1:
        pol = st.radio("Pollutant", T, format_func=PN.get, horizontal=True)
        daily = h[pol].resample("D").mean()
        f = px.line(daily, labels={"value": "µg/m³", "time": ""}, title=f"Daily mean {PN[pol]}")
        f.update_layout(showlegend=False, height=330)
        st.plotly_chart(f, width="stretch")
        hm = h[pol].groupby([h.index.month, h.index.hour]).mean().unstack()
        hm.index = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        f = px.imshow(hm, aspect="auto", color_continuous_scale="Magma_r",
                      labels={"x": "hour of day", "y": "month", "color": "µg/m³"}, title="Month × hour of day")
        st.plotly_chart(f, width="stretch")
        st.caption("Particles (PM2.5, PM10) and NO₂ peak on winter nights when the boundary layer collapses; "
                   "ozone peaks on sunny afternoons because sunlight drives its formation.")
    with tab2:
        s = h.dropna(subset=["pm25"]).sample(6000, random_state=0)
        l, r = st.columns(2)
        f = px.scatter(s, x="boundary_layer_height", y="pm25", color=s.index.month, log_x=True, opacity=0.4,
                       labels={"color": "month"}, title="Boundary-layer height vs PM2.5")
        l.plotly_chart(f, width="stretch")
        f = px.scatter(s, x="temperature_2m", y="ozone", color=s.index.hour, opacity=0.4,
                       labels={"color": "hour"}, title="Temperature vs ozone (colour = hour of day)")
        r.plotly_chart(f, width="stretch")
        corr = h[T + [c for c in C.CO_POLLUTANTS if c not in T] + C.WEATHER_VARS].corr(method="spearman")[T]
        corr = corr.drop(index=T)
        f = px.imshow(corr.rename(columns=PN), text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                      aspect="auto", title="Spearman correlation of each input with each target pollutant")
        f.update_layout(height=560)
        st.plotly_chart(f, width="stretch")
    with tab3:
        try:
            fires = live_fires()
            st.markdown(f"**{len(fires)} active fires within {C.FIRE_RADIUS_KM} km in the last 7 days** (NASA FIRMS MODIS)")
            f = px.scatter_map(fires, lat="latitude", lon="longitude", size="frp", color="frp", size_max=14,
                               color_continuous_scale="YlOrRd", zoom=5, height=480,
                               hover_data={"acq_date": True, "distance_km": ":.0f"})
            f.add_trace(go.Scattermap(lat=[C.LAT], lon=[C.LON], mode="markers+text", text=["Lahore"],
                                      marker=dict(size=14, color="#2a6fdb"), textposition="top right", name="Lahore"))
            f.update_layout(map_style="carto-positron", map_center={"lat": C.LAT, "lon": C.LON}, margin=dict(t=0))
            st.plotly_chart(f, width="stretch")
        except Exception as e:
            st.warning(f"Live fire feed unavailable: {e}")
        if "fire_count_1d" in h:
            m = pd.DataFrame({"fires/day": np.expm1(h["fire_count_1d"]).groupby(h.index.month).mean(),
                              "PM2.5": h["pm25"].groupby(h.index.month).mean()})
            f = go.Figure([go.Bar(x=m.index, y=m["fires/day"], name="fire detections/day", marker_color="#e8743b"),
                           go.Scatter(x=m.index, y=m["PM2.5"], name="PM2.5", yaxis="y2", line=dict(color="#2a6fdb", width=3))])
            f.update_layout(title="Fires within 500 km vs PM2.5, by month (2022-2025)", height=360,
                            yaxis=dict(title="fires/day"), yaxis2=dict(title="µg/m³", overlaying="y", side="right"))
            st.plotly_chart(f, width="stretch")


# ============================================================================= method
else:
    st.title("Methodology")
    r = M_.get("recipe_params", {})
    st.markdown(f"""
**Task.** Given the last {M_['lookback']} h of pollution and weather, plus the numerical weather forecast for the
next {M_['horizon']} h, predict **{', '.join(PN[t] for t in T)}** for each of the next {M_['horizon']} hours in
Lahore, and combine them into the official US EPA Air Quality Index.

**Data.** CAMS pollutants (Open-Meteo air-quality API), ERA5 hourly weather including boundary-layer height (a
6-month ERA5 gap is filled by a gradient-boosting imputer, R² = {M_['blh'].get('imputation_r2', '–')}), and NASA
FIRMS MODIS fire detections within {C.FIRE_RADIUS_KM} km, weighted by how directly upwind each fire is.

**Inputs.** {len(M_['past_cols'])} past features × {M_['lookback']} h (log-transformed pollutants, wind as u/v
components, ventilation coefficient = wind × mixing height, cyclical hour/day-of-year/weekday) and
{len(M_['future_cols'])} known future covariates × {M_['horizon']} h.

**Models.** Persistence, seasonal-naive, Ridge, {M_['gbm_backend']} (one model per hour and pollutant), and five
deep networks with a shared two-branch design and a {M_['horizon']} × {len(T)} multi-task output: LSTM, GRU,
dilated CNN-LSTM, Transformer encoder, and an LSTM encoder-decoder with Luong attention whose decoder reads the
hourly weather forecast. Ensemble = mean of the 3 best on validation.

**Training (recipe {M_.get('recipe', 'v1')}).** Huber loss on per-pollutant standardised targets;
{'AdamW (weight decay ' + str(r.get('weight_decay')) + ')' if r.get('weight_decay') else 'Adam'}, learning rate
{r.get('lr')}, batch {r.get('batch')}, Gaussian input noise σ = {r.get('noise')}, feature (channel) dropout
{r.get('feature_dropout')}, dropout {r.get('dropout')}, gradient clipping, learning-rate decay on plateau, early
stopping (patience {r.get('patience')}), seed {C.SEED}.

**Evaluation.** Chronological 70/15/15 split with a 24 h gap. Per pollutant: MAE/RMSE/R² hourly and for the 24 h
mean, smog season (Oct–Jan) separately, Diebold–Mariano tests. Combined: daily AQI error, AQI-category accuracy,
dominant-pollutant accuracy, warning skill (POD, FAR, CSI, HSS). Normalised split-conformal prediction intervals.

**Explainability.** Group permutation importance and gradient × input saliency per pollutant; attention maps.

**Limitations.** All targets are CAMS model output, not ground measurements (use `--pm25` with OpenAQ data for real
PM2.5). Training uses ERA5 reanalysis as a stand-in for the future weather forecast, so live skill will be a
little lower when the NWP forecast itself is wrong. The AQI keeps the 8-hour ozone table above 200 ppb.
""")
