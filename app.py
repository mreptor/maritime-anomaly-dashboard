import math
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Maritime Anomaly Dashboard", layout="wide")
st.title("AI-Driven Maritime Vessel Anomaly Detection Dashboard")
st.caption("Baltic Sea AIS data | Isolation Forest | Replay of Vessel Positions Over Time")


@st.cache_data
def load(season):
    d = pd.read_csv(f"scored_{season}.csv", parse_dates=["timestamp"])
    return d.sort_values("timestamp").reset_index(drop=True)


@st.cache_data
def prepare(season, pct, sel):
    df = load(season).copy()
    thr = df["anomaly_score"].quantile(1 - pct / 100)
    df["flag"] = df["anomaly_score"] >= thr
    if sel:
        df = df[df["mmsi"].isin(sel)]
    df["reason"] = np.select(
        [df["speed_mismatch"] > 10, df["d_speed"] > 5, df["d_bearing"] > 90, df["dt_min"] > 60],
        ["Position jump / speed mismatch", "Sudden speed change", "Sharp course change", "Signal gap"],
        default="Unusual pattern",
    )
    return df.reset_index(drop=True)


@st.cache_data
def make_fig(season, pct, sel, window_h, step_h, speed_ms, unit="h"):
    """Build the whole replay in the browser: the map stays fixed, only the dots change."""
    df = prepare(season, pct, sel)
    ts = df["timestamp"].values
    tmin, tmax = df["timestamp"].min(), df["timestamp"].max()
    span = (tmax - tmin).total_seconds() / (3600 if unit == "h" else 60)
    step = max(step_h, math.ceil(span / 150))             # at most about 150 frames
    freq = f"{step}h" if unit == "h" else f"{step}min"
    times = pd.date_range(tmin.ceil("h" if unit == "h" else "min"), tmax, freq=freq)
    if len(times) == 0:
        times = pd.DatetimeIndex([tmax])
    win = np.timedelta64(window_h, "h" if unit == "h" else "m")

    def traces(last, an):
        return [
            go.Scattermap(lat=last["lat"], lon=last["lon"], mode="markers",
                          marker=dict(size=9, color="#1f77b4"), text=last["mmsi"].astype(str),
                          customdata=last[["speed"]].values, name="Vessels",
                          hovertemplate="MMSI %{text}<br>%{customdata[0]:.1f} m/s<extra></extra>"),
            go.Scattermap(lat=an["lat"], lon=an["lon"], mode="markers",
                          marker=dict(size=13, color="red"), text=an["mmsi"].astype(str),
                          customdata=an[["speed", "reason"]].values, name="Anomalies",
                          hovertemplate="MMSI %{text}<br>%{customdata[1]}<br>%{customdata[0]:.1f} m/s<extra></extra>"),
        ]

    frames, names = [], []
    for t in times:
        t64 = np.datetime64(t)
        lo = np.searchsorted(ts, t64 - win, side="right")
        hi = np.searchsorted(ts, t64, side="right")
        sub = df.iloc[lo:hi]
        last = sub.groupby("mmsi").tail(1)
        an = sub[sub["flag"]].tail(1500)
        name = t.strftime("%Y-%m-%d %H:%M")
        title = f"{name}   |   Vessels: {last['mmsi'].nunique()}   |   Anomalies: {len(an)}"
        frames.append(go.Frame(data=traces(last, an), name=name, layout=go.Layout(title_text=title)))
        names.append(name)

    lat_span = df["lat"].max() - df["lat"].min()
    lon_span = df["lon"].max() - df["lon"].min()
    zoom = float(np.clip(math.log2(632 / max(lon_span, lat_span * 1.7, 0.5)) - 0.3, 3, 8))

    fig = go.Figure(data=frames[0].data, frames=frames)
    fig.update_layout(
        title=dict(text=frames[0].layout.title.text, x=0.01),
        map=dict(style="open-street-map", zoom=zoom,
                 center=dict(lat=float(df["lat"].mean()), lon=float(df["lon"].mean()))),
        height=680, margin=dict(l=0, r=0, t=45, b=95), showlegend=False,
        updatemenus=[dict(
            type="buttons", direction="left", x=0.0, xanchor="left", y=0.0, yanchor="top",
            pad=dict(t=30), showactive=False,
            buttons=[
                dict(label="Play", method="animate",
                     args=[None, dict(frame=dict(duration=speed_ms, redraw=True),
                                      transition=dict(duration=0), fromcurrent=True, mode="immediate")]),
                dict(label="Pause", method="animate",
                     args=[[None], dict(frame=dict(duration=0, redraw=False),
                                        transition=dict(duration=0), mode="immediate")]),
            ])],
        sliders=[dict(
            x=0.15, len=0.85, y=0.0, yanchor="top", pad=dict(t=20),
            currentvalue=dict(prefix="Time: "),
            font=dict(color="rgba(0,0,0,0)"),               # hide the crowded tick labels
            steps=[dict(method="animate", label=n,
                        args=[[n], dict(mode="immediate", frame=dict(duration=0, redraw=True),
                                        transition=dict(duration=0))]) for n in names])],
    )
    return fig


# ---------- sidebar ----------
options = ["winter", "summer"] + (["live"] if os.path.exists("scored_live.csv") else [])
season = st.sidebar.selectbox("Dataset", options)
unit = "min" if season == "live" else "h"
pct = st.sidebar.slider("Sensitivity: % of points flagged", 0.1, 5.0, 1.0, 0.1)
if unit == "h":
    window_h = st.sidebar.slider("Replay window (hours)", 1, 72, 12)
    step_h = st.sidebar.slider("Replay step (hours)", 1, 24, 3)
else:
    window_h = st.sidebar.slider("Replay window (minutes)", 10, 240, 30)
    step_h = st.sidebar.slider("Replay step (minutes)", 1, 30, 5)
speed_ms = st.sidebar.slider("Replay speed (ms per step)", 100, 1000, 400, 50)
vessels = sorted(load(season)["mmsi"].unique())
sel = tuple(st.sidebar.multiselect("Vessels (empty = all)", vessels))

df = prepare(season, pct, sel)
if df.empty:
    st.warning("No data for this selection.")
    st.stop()

# ---------- summary ----------
anomalies = df[df["flag"]]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Records", f"{len(df):,}")
c2.metric("Vessels", df["mmsi"].nunique())
c3.metric("Anomalies", f"{len(anomalies):,}")
c4.metric("Anomaly rate", f"{len(anomalies) / len(df) * 100:.2f}%")

# ---------- replay map ----------
st.subheader("Replay")
st.caption("Press Play under the map. Blue dots are the latest vessel positions, red dots are anomalies "
           "inside the replay window. Drag the slider to jump to a time.")
st.plotly_chart(make_fig(season, pct, sel, window_h, step_h, speed_ms, unit),
                width="stretch", key="replay_map",
                config={"scrollZoom": True, "displaylogo": False})

# ---------- alerts ----------
st.subheader("Top alerts")
st.dataframe(
    anomalies.sort_values("anomaly_score", ascending=False).head(20)
             [["timestamp", "mmsi", "speed", "anomaly_score", "reason"]],
    width="stretch")

# ---------- vessel detail ----------
st.divider()
st.subheader("Vessel track")
with_alerts = anomalies["mmsi"].value_counts().index.tolist() or sorted(df["mmsi"].unique())
mmsi = st.selectbox("Vessel (sorted by number of alerts)", with_alerts)
v = df[df["mmsi"] == mmsi]
span = max(v["lon"].max() - v["lon"].min(), (v["lat"].max() - v["lat"].min()) * 1.7, 0.05)
zoom_v = float(np.clip(math.log2(632 / span) - 0.3, 3, 12))
fig = px.scatter_map(v, lat="lat", lon="lon", color="flag",
                     color_discrete_map={False: "#1f77b4", True: "red"},
                     hover_data=["timestamp", "speed", "reason"], height=450)
fig.update_layout(
    map=dict(style="open-street-map", zoom=zoom_v,
             center=dict(lat=float((v["lat"].max() + v["lat"].min()) / 2),
                         lon=float((v["lon"].max() + v["lon"].min()) / 2))),
    margin=dict(l=0, r=0, t=0, b=0))
st.plotly_chart(fig, width="stretch", key="track")

st.download_button("Download all alerts (CSV)",
                   anomalies.to_csv(index=False).encode(), "alerts.csv", "text/csv")
