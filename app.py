from datetime import timedelta

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Maritime Anomaly Dashboard", layout="wide")
st.title("AI-Driven Maritime Vessel Anomaly Detection Dashboard")
st.caption("Baltic Sea AIS data | Isolation Forest | replay of vessel positions over time")


@st.cache_data
def load(season):
    d = pd.read_csv(f"scored_{season}.csv", parse_dates=["timestamp"])
    return d.sort_values("timestamp").reset_index(drop=True)


# ---------- sidebar ----------
season = st.sidebar.selectbox("Dataset", ["winter", "summer"])
pct = st.sidebar.slider("Sensitivity: % of points flagged", 0.1, 5.0, 1.0, 0.1)
window_h = st.sidebar.slider("Replay window (hours)", 1, 72, 12)
step_h = st.sidebar.slider("Replay step (hours)", 1, 24, 3)

df = load(season).copy()
thr = df["anomaly_score"].quantile(1 - pct / 100)
df["flag"] = df["anomaly_score"] >= thr

vessels = sorted(df["mmsi"].unique())
sel = st.sidebar.multiselect("Vessels (empty = all)", vessels)
if sel:
    df = df[df["mmsi"].isin(sel)]
if df.empty:
    st.warning("No data for this selection.")
    st.stop()

df["reason"] = np.select(
    [df["speed_mismatch"] > 10, df["d_speed"] > 5, df["d_bearing"] > 90, df["dt_min"] > 60],
    ["Position jump / speed mismatch", "Sudden speed change", "Sharp course change", "Signal gap"],
    default="Unusual pattern",
)

tmin, tmax = df["timestamp"].min().to_pydatetime(), df["timestamp"].max().to_pydatetime()
center = dict(lat=float(df["lat"].mean()), lon=float(df["lon"].mean()))

if "playing" not in st.session_state:
    st.session_state.playing = False
if "t" not in st.session_state:
    st.session_state.t = tmin
st.session_state.t = min(max(st.session_state.t, tmin), tmax)


def start_play():
    if st.session_state.t >= tmax - timedelta(hours=1):
        st.session_state.t = tmin
    st.session_state.playing = True


def pause_play():
    st.session_state.playing = False


b1, b2, _ = st.columns([1, 1, 6])
b1.button("Play", on_click=start_play, disabled=st.session_state.playing)
b2.button("Pause", on_click=pause_play, disabled=not st.session_state.playing)


@st.fragment(run_every=1.0 if st.session_state.playing else None)
def replay():
    # advance the time before the slider is drawn, so the slider moves too
    if st.session_state.playing:
        nxt = st.session_state.t + timedelta(hours=step_h)
        if nxt >= tmax:
            st.session_state.t = tmax
            st.session_state.playing = False
            st.rerun()
        else:
            st.session_state.t = nxt

    t_now = st.slider("Replay time", min_value=tmin, max_value=tmax, step=timedelta(hours=1),
                      format="YYYY-MM-DD HH:mm", key="t")
    win = df[(df["timestamp"] <= t_now) & (df["timestamp"] > t_now - timedelta(hours=window_h))]
    last = win.groupby("mmsi").tail(1)
    an = win[win["flag"]].tail(2000)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Points in window", f"{len(win):,}")
    c2.metric("Active vessels", last["mmsi"].nunique())
    c3.metric("Anomalies", len(an))
    c4.metric("Anomaly rate", f"{(len(an) / len(win) * 100) if len(win) else 0:.2f}%")

    fig = px.scatter_map(last, lat="lat", lon="lon", hover_name="mmsi",
                         hover_data=["speed"], color_discrete_sequence=["#1f77b4"],
                         zoom=5, center=center, height=520)
    if len(an):
        f2 = px.scatter_map(an, lat="lat", lon="lon", hover_name="mmsi",
                            hover_data=["speed", "reason"], color_discrete_sequence=["red"])
        f2.update_traces(marker=dict(size=11))
        fig.add_traces(f2.data)
    fig.update_layout(map_style="open-street-map", margin=dict(l=0, r=0, t=0, b=0),
                      showlegend=False, uirevision="keep")   # keep zoom/position between frames
    st.plotly_chart(fig, width="stretch", key="replay_map")

    st.markdown("**Latest alerts**")
    st.dataframe(
        an.sort_values("anomaly_score", ascending=False).head(15)
          [["timestamp", "mmsi", "speed", "anomaly_score", "reason"]],
        width="stretch", key="replay_table")


replay()

# ---------- vessel detail ----------
st.divider()
st.subheader("Vessel track")
with_alerts = df[df["flag"]]["mmsi"].value_counts().index.tolist() or vessels
mmsi = st.selectbox("Vessel (sorted by number of alerts)", with_alerts)
v = df[df["mmsi"] == mmsi]
fig = px.scatter_map(v, lat="lat", lon="lon", color="flag",
                        color_discrete_map={False: "#1f77b4", True: "red"},
                        hover_data=["timestamp", "speed", "reason"], zoom=5, height=450)
fig.update_layout(map_style="open-street-map", margin=dict(l=0, r=0, t=0, b=0))
st.plotly_chart(fig, width='stretch', key="track")

st.download_button("Download all alerts (CSV)",
                   df[df["flag"]].to_csv(index=False).encode(), "alerts.csv", "text/csv")
