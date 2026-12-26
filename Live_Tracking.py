import json
import math
import threading
import time
from collections import deque

import pandas as pd
import pydeck as pdk
import streamlit as st
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import RobustScaler

FEATURES = ["speed", "d_speed", "d_bearing", "dt_min", "implied_kn", "speed_mismatch"]
URL = "wss://stream.aisstream.io/v0/stream"
BOX = [[[53.0, 9.0], [66.0, 31.0]]]          # Baltic Sea bounding box [lat, lon] corners

st.set_page_config(page_title="Live Tracking", layout="wide")
st.title("Live Vessel Tracking (experimental)")

# Stop Streamlit from fading/dimming the map while the live fragment refreshes
st.markdown("""
<style>
.stale-element, [data-stale="true"], [data-stale="true"] * {
    opacity: 1 !important;
    transition: none !important;
}
[data-testid="stStatusWidget"] { display: none !important; }
</style>
""", unsafe_allow_html=True)

st.caption("Real-time AIS from AISStream.io, scored with the same features and Isolation Forest as the main dashboard.")

try:
    API_KEY = str(st.secrets["AISSTREAM_API_KEY"]).strip().strip('"').strip("'")
except Exception:
    API_KEY = None
if not API_KEY:
    st.error("No API key found. Add AISSTREAM_API_KEY under App settings > Secrets, then reboot the app.")
    st.stop()


# ---------- model (refitted from a sample of the training features) ----------
@st.cache_resource
def get_model():
    X = pd.read_csv("train_features_sample.csv")[FEATURES]
    m = make_pipeline(RobustScaler(),
                      IsolationForest(n_estimators=200, contamination=0.01, random_state=42, n_jobs=-1))
    m.fit(X)
    m.set_params(isolationforest__n_jobs=1)       # single-threaded scoring inside the listener thread
    return m


# ---------- feature helpers (same formulas as the notebook) ----------
def haversine(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(a))


def bearing(lat1, lon1, lat2, lon2):
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    x = math.sin(dl) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def reason(f):
    if f["speed_mismatch"] > 10:
        return "Position jump / speed mismatch"
    if f["d_speed"] > 5:
        return "Sudden speed change"
    if f["d_bearing"] > 90:
        return "Sharp course change"
    if f["dt_min"] > 60:
        return "Signal gap"
    return "Unusual pattern"


def handle(store, model, p, now):
    """Process one AIS position report."""
    mmsi, lat, lon, sog = p["UserID"], p["Latitude"], p["Longitude"], p["Sog"]
    if not (-90 <= lat <= 90 and -180 <= lon <= 180 and 0 <= sog <= 50):
        return                                        # AIS 'not available' values
    with store["lock"]:
        store["msgs"] += 1
        store["latest"][mmsi] = dict(mmsi=mmsi, lat=lat, lon=lon, speed=sog, time=now)
        ref = store["ref"].get(mmsi)
        if ref is None:
            store["ref"][mmsi] = dict(t=now, lat=lat, lon=lon, speed=sog, bearing=None)
            return
        dt_min = (now - ref["t"]) / 60
        if dt_min < store["min_gap"]:
            return                                    # match the 5-10 minute sampling of the training data
        dist = haversine(ref["lat"], ref["lon"], lat, lon)
        b = bearing(ref["lat"], ref["lon"], lat, lon)
        prev_b = ref["bearing"]
        store["ref"][mmsi] = dict(t=now, lat=lat, lon=lon, speed=sog, bearing=b)
        if prev_b is None:
            return                                    # need two intervals to get a bearing change
        implied = dist / (dt_min / 60) / 1.852
        d_bearing = abs((b - prev_b + 180) % 360 - 180)
        if dist < 0.05:
            d_bearing = 0.0
        f = dict(speed=sog / 1.943844, d_speed=abs(sog - ref["speed"]) / 1.943844, d_bearing=d_bearing, dt_min=dt_min,
                 implied_kn=implied, speed_mismatch=abs(implied - sog))
        X = pd.DataFrame([[f[c] for c in FEATURES]], columns=FEATURES)
        flag = int(model.predict(X)[0] == -1)
        score = float(-model.decision_function(X)[0])
        store["scored"].append(dict(mmsi=mmsi, lat=lat, lon=lon, time=now, score=score, flag=flag,
                                    speed=f["speed"], reason=reason(f) if flag else "",
                                    d_speed=f["d_speed"], d_bearing=f["d_bearing"], dt_min=f["dt_min"],
                                    implied_kn=f["implied_kn"], speed_mismatch=f["speed_mismatch"]))


def run_collector(store, model, api_key):
    import websocket                                  # websocket-client
    wait = 5
    while True:
        try:
            store["attempts"] += 1
            store["status"] = "Connecting"
            ws = websocket.create_connection(URL, timeout=15)
            ws.send(json.dumps({"APIKey": api_key, "BoundingBoxes": BOX,
                                "FilterMessageTypes": ["PositionReport"]}))
            ws.settimeout(60)
            store["status"] = "Connected, Waiting for Data"
            while True:
                msg = json.loads(ws.recv())
                if "error" in msg:
                    store["last_error"] = f"server said: {msg['error']}"
                    break
                if msg.get("MessageType") == "PositionReport":
                    store["status"] = "Connected"
                    wait = 5                          # healthy again, reset the back-off
                    handle(store, model, msg["Message"]["PositionReport"], time.time())
                else:
                    store["last_error"] = f"other message: {str(msg)[:150]}"
        except Exception as e:
            store["last_error"] = f"{type(e).__name__}: {str(e)[:150]}"
        store["status"] = f"Disconnected, Retrying in {wait}s"
        time.sleep(wait)
        wait = min(wait * 2, 60)                      # back off so we do not hammer the server


def recording_csv(scored):
    """Scored live points in the same format as scored_winter.csv / scored_summer.csv."""
    out = pd.DataFrame({
        "timestamp": pd.to_datetime(scored["time"], unit="s").dt.strftime("%Y-%m-%d %H:%M:%S"),
        "mmsi": scored["mmsi"], "lat": scored["lat"], "lon": scored["lon"], "speed": scored["speed"],
        "dt_min": scored["dt_min"], "d_speed": scored["d_speed"], "d_bearing": scored["d_bearing"],
        "implied_kn": scored["implied_kn"], "speed_mismatch": scored["speed_mismatch"],
        "anomaly_score": scored["score"], "is_anomaly": scored["flag"],
    })
    return out.sort_values("timestamp").to_csv(index=False).encode()


@st.cache_resource
def get_collector(api_key):
    store = dict(lock=threading.Lock(), latest={}, ref={}, scored=deque(maxlen=120000),
                 msgs=0, status="starting", min_gap=5.0, attempts=0, last_error="none")
    threading.Thread(target=run_collector, args=(store, get_model(), api_key), daemon=True).start()
    return store


# ---------- page ----------
try:
    store = get_collector(API_KEY)
except FileNotFoundError:
    st.error("train_features_sample.csv is missing from the repository.")
    st.stop()

gap = st.sidebar.slider("Minutes between scored points per vessel", 1.0, 10.0, 5.0, 0.5,
                        help="The training data has a position every 5 to 12 minutes, so live messages "
                             "are sampled at a similar interval before scoring.")
alert_min = st.sidebar.slider("Show alerts from the last (minutes)", 5, 240, 60, 5)
refresh = st.sidebar.slider("Map refresh (seconds)", 2, 30, 5)
dot = st.sidebar.slider("Dot size", 1, 10, 2)
auto = st.sidebar.toggle("Auto refresh", value=True,
                         help="Turn off for a completely still map. Use Refresh now to update it.")
store["min_gap"] = gap
st.sidebar.caption("The first scores for a vessel appear after about two intervals.")


@st.fragment(run_every=refresh if auto else None)
def live_view():
    if not auto:
        st.button("Refresh now")
    with store["lock"]:
        latest = pd.DataFrame(list(store["latest"].values()))
        scored = pd.DataFrame(list(store["scored"]))
        msgs, status = store["msgs"], store["status"]
        attempts, last_error = store["attempts"], store["last_error"]
    now = time.time()
    if not latest.empty:
        latest = latest[latest["time"] > now - 1800]
    alerts = pd.DataFrame()
    if not scored.empty:
        alerts = scored[(scored["flag"] == 1) & (scored["time"] > now - alert_min * 60)]

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Stream", "Connected" if status == "Connected" else "Not Connected")
    c2.metric("Messages received", f"{msgs:,}")
    c3.metric("Vessels tracked", len(latest))
    c4.metric("Points scored", len(scored))
    c5.metric(f"Alerts (last {alert_min} min)", len(alerts))

    with st.expander("", expanded=(status != "Connected")):
        st.write(f"Status: {status}")
        st.write(f"Connection attempts: {attempts}")
        st.write(f"Last message or error: {last_error}")

    lat_cols = ["lon", "lat", "mmsi"]
    ves = latest[lat_cols].copy() if not latest.empty else pd.DataFrame(columns=lat_cols)
    ves["reason"] = ""
    alr = alerts[["lon", "lat", "mmsi", "reason"]].copy() if not alerts.empty else pd.DataFrame(
        columns=["lon", "lat", "mmsi", "reason"])
    deck = pdk.Deck(
        layers=[
            pdk.Layer("ScatterplotLayer", data=ves, get_position=["lon", "lat"],
                      get_fill_color=[31, 119, 180, 200], get_radius=1,
                      radius_min_pixels=dot, radius_max_pixels=dot,
                      pickable=True),
            pdk.Layer("ScatterplotLayer", data=alr, get_position=["lon", "lat"],
                      get_fill_color=[255, 0, 0, 230], get_radius=1,
                      radius_min_pixels=dot * 2, radius_max_pixels=dot * 2,
                      pickable=True),
        ],
        initial_view_state=pdk.ViewState(latitude=59.5, longitude=20.0, zoom=4.3, pitch=0),
        tooltip={"text": "MMSI {mmsi}\n{reason}"},
    )
    st.pydeck_chart(deck, height=620, width="stretch", key="live_deck")

    if not scored.empty:
        span_min = (scored["time"].max() - scored["time"].min()) / 60
        st.download_button(f"Download recording as CSV ({len(scored):,} points, {span_min:.0f} min)",
                           recording_csv(scored), "scored_live.csv", "text/csv",
                           key="dl_live", on_click="ignore")

    st.markdown("**Latest alerts**")
    if alerts.empty:
        st.info("No alerts yet. Alerts appear once vessels have been scored over at least two intervals.")
    else:
        t = alerts.sort_values("time", ascending=False).head(20).copy()
        t["time (UTC)"] = pd.to_datetime(t["time"], unit="s").dt.strftime("%H:%M:%S")
        st.dataframe(t[["time (UTC)", "mmsi", "speed", "score", "reason"]], width="stretch")


live_view()
st.caption("Alerts mean 'unusual compared with normal Baltic traffic', not 'illegal'. AISStream's free feed is best-effort "
           "and can lag. Positions older than 30 minutes are hidden.")
