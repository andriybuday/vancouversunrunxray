import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import gpxpy

st.set_page_config(page_title="Vancouver Sun Run 2026", layout="centered")

DATA_URL = (
    "https://raw.githubusercontent.com/jaclynliujia/"
    "2026VancouverSunRunResultsAnalysis/main/data/clean/sunrun2026_clean.csv"
)

COLS = [
    "final_place", "name", "bib", "city", "province", "country",
    "sex", "category", "age_group",
    "chip_time_min", "gun_time_min", "km_pace_min",
    "start_delay_sec", "sex_place", "cat_place", "cat_total",
]

# ── 2026 Sun Run course — derived from official GPX (every 10th point, 298 pts)
COURSE = np.array([
    (49.284876, -123.121939), (49.285208, -123.122086), (49.285257, -123.122264),
    (49.285328, -123.122494), (49.2855, -123.122696), (49.285719, -123.123256),
    (49.285897, -123.123734), (49.28616, -123.124288), (49.286483, -123.12478),
    (49.286659, -123.1251), (49.286915, -123.125333), (49.287152, -123.125673),
    (49.287387, -123.126049), (49.287664, -123.126261), (49.287885, -123.126697),
    (49.288117, -123.127121), (49.288304, -123.127447), (49.288588, -123.127747),
    (49.288848, -123.128116), (49.289076, -123.128459), (49.289253, -123.128739),
    (49.289436, -123.129116), (49.289708, -123.129399), (49.289996, -123.129799),
    (49.290232, -123.130145), (49.290483, -123.130625), (49.290716, -123.131063),
    (49.290918, -123.131363), (49.291149, -123.131735), (49.291386, -123.13211),
    (49.291689, -123.132479), (49.291999, -123.132938), (49.292266, -123.133269),
    (49.29249, -123.133636), (49.292443, -123.133907), (49.292179, -123.134209),
    (49.291935, -123.134544), (49.29169, -123.13489), (49.291487, -123.135236),
    (49.291333, -123.135596), (49.291135, -123.135915), (49.290919, -123.136247),
    (49.290689, -123.136581), (49.290466, -123.136904), (49.290224, -123.137263),
    (49.290028, -123.137623), (49.289781, -123.137963), (49.289538, -123.138312),
    (49.289323, -123.138654), (49.289095, -123.138998), (49.288854, -123.139358),
    (49.288623, -123.139724), (49.288406, -123.140054), (49.28815, -123.140409),
    (49.287922, -123.140741), (49.287703, -123.141071), (49.287472, -123.141437),
    (49.28723, -123.141775), (49.28698, -123.142125), (49.286668, -123.142354),
    (49.286363, -123.142434), (49.286056, -123.142492), (49.285741, -123.142556),
    (49.285428, -123.142625), (49.285134, -123.142674), (49.284791, -123.142737),
    (49.284463, -123.142719), (49.284167, -123.142566), (49.283854, -123.142371),
    (49.283599, -123.14219), (49.283304, -123.141976), (49.283042, -123.141689),
    (49.282809, -123.141356), (49.282594, -123.141023), (49.282373, -123.140685),
    (49.282147, -123.140348), (49.281919, -123.139997), (49.281685, -123.139654),
    (49.281501, -123.139342), (49.281291, -123.138992), (49.281056, -123.138692),
    (49.280865, -123.138364), (49.280653, -123.138019), (49.280434, -123.137714),
    (49.28021, -123.137436), (49.280034, -123.137164), (49.279843, -123.136802),
    (49.279644, -123.136465), (49.27945, -123.136144), (49.279253, -123.135843),
    (49.27905, -123.135534), (49.278853, -123.135227), (49.278649, -123.134928),
    (49.278451, -123.13461), (49.278219, -123.134309), (49.278021, -123.134018),
    (49.277838, -123.133674), (49.277612, -123.133364), (49.277403, -123.133069),
    (49.277166, -123.132767), (49.276882, -123.132767), (49.276695, -123.133176),
    (49.276541, -123.133544), (49.276427, -123.13393), (49.276282, -123.134304),
    (49.276167, -123.134707), (49.276039, -123.135113), (49.275914, -123.135516),
    (49.275806, -123.135879), (49.275681, -123.136261), (49.275578, -123.136611),
    (49.275429, -123.137044), (49.275296, -123.13747), (49.275152, -123.137919),
    (49.275021, -123.138329), (49.274887, -123.138747), (49.274743, -123.139187),
    (49.2746, -123.139612), (49.274466, -123.140012), (49.274323, -123.140439),
    (49.274206, -123.140852), (49.274078, -123.141263), (49.273937, -123.141681),
    (49.273797, -123.142104), (49.273657, -123.142536), (49.273534, -123.142943),
    (49.27339, -123.143381), (49.273212, -123.143814), (49.273058, -123.144231),
    (49.272839, -123.144597), (49.27258, -123.144906), (49.272285, -123.14514),
    (49.27197, -123.145295), (49.27167, -123.14536), (49.271358, -123.145404),
    (49.271069, -123.145411), (49.270764, -123.145436), (49.270466, -123.145458),
    (49.270147, -123.145465), (49.269811, -123.14545), (49.269524, -123.145442),
    (49.269233, -123.145453), (49.268966, -123.145461), (49.268917, -123.145042),
    (49.268898, -123.1446), (49.268879, -123.144134), (49.268866, -123.143673),
    (49.268873, -123.143206), (49.268874, -123.142755), (49.268875, -123.142303),
    (49.268886, -123.141845), (49.268858, -123.141415), (49.268785, -123.140997),
    (49.268526, -123.140837), (49.26825, -123.14076), (49.26796, -123.140642),
    (49.267906, -123.140202), (49.267915, -123.139743), (49.267897, -123.139316),
    (49.267912, -123.138895), (49.267962, -123.138463), (49.267933, -123.137995),
    (49.267925, -123.137563), (49.267833, -123.137137), (49.267664, -123.136771),
    (49.267469, -123.13645), (49.267271, -123.136151), (49.267074, -123.135861),
    (49.266878, -123.13554), (49.266691, -123.13522), (49.266499, -123.134889),
    (49.266332, -123.134517), (49.266213, -123.134067), (49.266193, -123.133563),
    (49.266197, -123.133097), (49.266187, -123.132584), (49.266166, -123.132101),
    (49.266126, -123.131612), (49.266089, -123.131136), (49.266084, -123.130666),
    (49.266071, -123.130183), (49.266076, -123.129721), (49.266067, -123.129241),
    (49.266058, -123.128759), (49.26604, -123.128281), (49.266033, -123.127796),
    (49.266019, -123.127316), (49.266021, -123.126835), (49.266014, -123.126371),
    (49.266013, -123.125885), (49.265998, -123.12546), (49.266005, -123.125007),
    (49.266008, -123.124582), (49.265991, -123.124157), (49.26598, -123.123707),
    (49.265963, -123.123274), (49.265946, -123.122849), (49.265934, -123.122426),
    (49.265927, -123.121997), (49.265921, -123.121589), (49.265922, -123.12116),
    (49.265918, -123.120733), (49.265904, -123.120315), (49.265878, -123.119884),
    (49.265872, -123.119454), (49.265872, -123.119003), (49.265874, -123.118572),
    (49.265865, -123.11813), (49.265866, -123.117682), (49.26588, -123.117251),
    (49.265883, -123.116813), (49.265959, -123.116365), (49.266094, -123.115949),
    (49.266251, -123.11559), (49.266427, -123.115209), (49.266603, -123.114825),
    (49.266742, -123.114484), (49.266934, -123.114117), (49.267145, -123.113762),
    (49.267326, -123.113374), (49.267513, -123.112988), (49.267697, -123.112601),
    (49.267873, -123.112225), (49.268061, -123.111859), (49.268241, -123.111496),
    (49.268383, -123.111095), (49.268386, -123.110657), (49.268368, -123.110239),
    (49.268351, -123.109807), (49.268226, -123.109484), (49.26795, -123.109446),
    (49.267665, -123.109426), (49.267389, -123.109415), (49.267095, -123.109416),
    (49.266809, -123.109416), (49.266535, -123.109395), (49.26626, -123.109398),
    (49.265983, -123.109417), (49.265721, -123.109414), (49.265671, -123.109018),
    (49.26568, -123.108603), (49.265672, -123.108203), (49.265668, -123.107801),
    (49.26565, -123.107393), (49.26566, -123.10698), (49.265638, -123.106589),
    (49.265649, -123.10618), (49.265645, -123.105781), (49.265628, -123.105362),
    (49.265613, -123.104942), (49.265596, -123.104523), (49.265585, -123.10412),
    (49.265593, -123.103723), (49.265597, -123.103328), (49.265613, -123.10297),
    (49.265869, -123.102944), (49.266143, -123.102926), (49.266453, -123.102895),
    (49.266725, -123.10291), (49.266973, -123.102867), (49.267309, -123.102847),
    (49.267608, -123.102835), (49.267905, -123.102804), (49.268201, -123.10281),
    (49.268499, -123.102772), (49.268816, -123.102744), (49.269106, -123.1027),
    (49.269368, -123.102658), (49.269699, -123.102703), (49.270021, -123.102682),
    (49.270343, -123.102623), (49.27064, -123.10258), (49.270897, -123.102494),
    (49.271215, -123.102388), (49.271502, -123.102268), (49.271766, -123.10212),
    (49.272067, -123.102042), (49.27233, -123.101952), (49.272624, -123.101869),
    (49.27294, -123.101874), (49.273247, -123.101849), (49.273549, -123.101862),
    (49.273842, -123.101834), (49.274151, -123.101881), (49.274465, -123.101954),
    (49.274758, -123.102033), (49.275055, -123.102093), (49.275352, -123.102152),
    (49.275649, -123.102271), (49.275921, -123.102429), (49.276179, -123.102665),
    (49.27642, -123.102912), (49.276674, -123.103189), (49.276875, -123.103498),
    (49.276982, -123.103869), (49.277024, -123.104315), (49.277034, -123.104777),
    (49.27705, -123.105226),
])


# ── Course geometry helpers ───────────────────────────────────────────────────

def _haversine_km(p1: np.ndarray, p2: np.ndarray) -> float:
    R = 6371.0
    lat1, lon1 = np.radians(p1)
    lat2, lon2 = np.radians(p2)
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return R * 2 * np.arcsin(np.sqrt(a))


@st.cache_data
def build_course_index():
    dists = [0.0]
    for i in range(1, len(COURSE)):
        dists.append(dists[-1] + _haversine_km(COURSE[i - 1], COURSE[i]))
    return np.array(dists), dists[-1]


def positions_at_time(sampled: pd.DataFrame, t_min: float,
                      cum_dists: np.ndarray, total_km: float) -> pd.DataFrame:
    """Vectorised: return fraction/lat/lon for every sampled runner at clock time t_min."""
    delays_min = sampled["start_delay_sec"].values / 60.0
    chip_times = sampled["chip_time_min"].values

    elapsed = t_min - delays_min
    fraction = np.where(elapsed <= 0, -1.0, np.minimum(1.0, elapsed / chip_times))

    active = fraction > 0
    frac_a = fraction[active]
    targets = frac_a * total_km

    idx = np.searchsorted(cum_dists, targets, side="right") - 1
    idx = np.clip(idx, 0, len(COURSE) - 2)

    seg_len = cum_dists[idx + 1] - cum_dists[idx]
    t_seg = np.where(seg_len > 0, (targets - cum_dists[idx]) / seg_len, 0.0)

    lats = COURSE[idx, 0] + t_seg * (COURSE[idx + 1, 0] - COURSE[idx, 0])
    lons = COURSE[idx, 1] + t_seg * (COURSE[idx + 1, 1] - COURSE[idx, 1])

    out = sampled[active].copy()
    out["lat"] = lats
    out["lon"] = lons
    out["fraction"] = frac_a
    out["finished"] = frac_a >= 1.0
    return out


def density_bins(pos_df: pd.DataFrame, cum_dists: np.ndarray,
                 total_km: float, n_bins: int = 70) -> pd.DataFrame:
    """Bin runners along course into n_bins segments; return center coords + count."""
    on_course = pos_df[~pos_df["finished"]]
    if on_course.empty:
        return pd.DataFrame(columns=["lat", "lon", "count"])

    fractions = on_course["fraction"].values
    bin_edges = np.linspace(0, 1, n_bins + 1)
    bin_idx = np.clip(np.digitize(fractions, bin_edges) - 1, 0, n_bins - 1)
    counts = np.bincount(bin_idx, minlength=n_bins)

    centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    targets = centers * total_km
    idx = np.clip(np.searchsorted(cum_dists, targets, side="right") - 1, 0, len(COURSE) - 2)
    seg_len = cum_dists[idx + 1] - cum_dists[idx]
    t_seg = np.where(seg_len > 0, (targets - cum_dists[idx]) / seg_len, 0.0)
    lats = COURSE[idx, 0] + t_seg * (COURSE[idx + 1, 0] - COURSE[idx, 0])
    lons = COURSE[idx, 1] + t_seg * (COURSE[idx + 1, 1] - COURSE[idx, 1])

    return pd.DataFrame({"lat": lats, "lon": lons, "count": counts})


def gpx_position_at_time(gpx_track: pd.DataFrame, user_elapsed_min: float):
    """Interpolate user's (lat, lon) from their GPX track."""
    if user_elapsed_min < 0 or gpx_track is None:
        return None
    idx = np.searchsorted(gpx_track["elapsed_min"].values, user_elapsed_min)
    idx = min(idx, len(gpx_track) - 1)
    row = gpx_track.iloc[idx]
    return row["lat"], row["lon"]


# ── Data loaders ──────────────────────────────────────────────────────────────

@st.cache_data(show_spinner="Loading race data…")
def load_data() -> pd.DataFrame:
    df = pd.read_csv(DATA_URL, usecols=COLS)
    df["gun_rank"] = df["gun_time_min"].rank(method="min", na_option="bottom").astype("Int64")
    df["chip_rank"] = df["chip_time_min"].rank(method="min", na_option="bottom").astype("Int64")
    df["positions_gained"] = df["gun_rank"] - df["chip_rank"]
    df["chip_time_fmt"] = df["chip_time_min"].apply(_fmt_min)
    df["gun_time_fmt"] = df["gun_time_min"].apply(_fmt_min)
    df["pace_fmt"] = df["km_pace_min"].apply(_fmt_min) + "/km"
    return df


@st.cache_data(show_spinner=False)
def all_runners() -> pd.DataFrame:
    return (
        load_data()
        .dropna(subset=["chip_time_min", "start_delay_sec"])
        .reset_index(drop=True)
    )


def parse_gpx_file(uploaded_file):
    """Parse a GPX file-like object. Returns (gdf, error_str) — error_str is None on success."""
    try:
        gpx = gpxpy.parse(uploaded_file)
    except Exception as e:
        return None, str(e)
    if not gpx.tracks or not gpx.tracks[0].segments:
        return None, "No track segments found in this GPX file."
    points = gpx.tracks[0].segments[0].points
    if len(points) < 2:
        return None, "Not enough track points to analyse."

    rows, cum_dist_km, prev = [], 0.0, None
    first_time = points[0].time
    for pt in points:
        elapsed_min = (
            (pt.time - first_time).total_seconds() / 60.0
            if pt.time and first_time else None
        )
        if prev is not None:
            delta_km = prev.distance_2d(pt) / 1000
            delta_hr = (
                (pt.time - prev.time).total_seconds() / 3600
                if pt.time and prev.time else None
            )
            speed = delta_km / delta_hr if delta_hr and delta_hr > 0 else None
            cum_dist_km += delta_km
        else:
            speed = None
        rows.append({
            "lat": pt.latitude, "lon": pt.longitude,
            "dist_km": cum_dist_km, "elevation_m": pt.elevation,
            "speed_kmh": speed, "elapsed_min": elapsed_min,
        })
        prev = pt

    gdf = pd.DataFrame(rows)
    gdf["speed_smooth"] = gdf["speed_kmh"].rolling(window=7, center=True, min_periods=1).mean()
    return gdf, None


def _fmt_min(minutes: float) -> str:
    if pd.isna(minutes):
        return "—"
    total_sec = int(round(minutes * 60))
    h, rem = divmod(total_sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


# ── Session state init ────────────────────────────────────────────────────────
if "gpx_track" not in st.session_state:
    st.session_state.gpx_track = None   # DataFrame: lat, lon, elapsed_min
if "gpx_gdf" not in st.session_state:
    st.session_state.gpx_gdf = None     # Full parsed GPX DataFrame


# ═══════════════════════════════════════════════════════════════════════════════
# TABS
# ═══════════════════════════════════════════════════════════════════════════════

tab_map, tab_results = st.tabs(["Race Map", "Public Results"])


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Race Map
# ═══════════════════════════════════════════════════════════════════════════════

with tab_map:
    st.title("Race Map")
    st.caption("Simulated runner density along the official 2026 Sun Run course.")

    cum_dists, total_km = build_course_index()
    runners = all_runners()

    # ── GPX Upload (above map) ────────────────────────────────────────────────
    gpx_file = st.file_uploader("Upload your .gpx file", type=["gpx"], label_visibility="collapsed")
    if gpx_file is not None:
        gdf_new, err = parse_gpx_file(gpx_file)
        if err:
            st.error(err)
        else:
            if gdf_new["elapsed_min"].notna().any():
                st.session_state.gpx_track = gdf_new[["lat", "lon", "elapsed_min"]].dropna()
            else:
                track = gdf_new[["lat", "lon"]].copy()
                track["elapsed_min"] = np.arange(len(gdf_new)) * (
                    gdf_new["dist_km"].iloc[-1] / gdf_new["speed_smooth"].mean() * 60 / len(gdf_new)
                )
                st.session_state.gpx_track = track
            st.session_state.gpx_gdf = gdf_new

    col_slider, col_delay = st.columns([3, 1])
    with col_slider:
        t_min = st.slider(
            "Time since gun (min)", min_value=0, max_value=180,
            value=30, step=3,
            help="Drag to move through the 3-hour race window",
        )
    with col_delay:
        user_delay = st.number_input(
            "Your start delay (min)",
            min_value=0, max_value=60, value=0, step=1,
            help="Minutes after the gun when you crossed the start mat.",
            disabled=st.session_state.gpx_track is None,
        )

    pos_df = positions_at_time(runners, t_min, cum_dists, total_km)
    on_course = pos_df[~pos_df["finished"]]
    n_running = len(on_course)
    n_finished = int(pos_df["finished"].sum())
    n_waiting = len(runners) - len(pos_df)

    st.caption(
        f"t = {t_min} min · {n_running:,} running · {n_finished:,} finished · {n_waiting:,} not yet started"
    )

    fig = go.Figure()

    # Course line
    fig.add_trace(go.Scattermapbox(
        lat=COURSE[:, 0].tolist(), lon=COURSE[:, 1].tolist(),
        mode="lines",
        line=dict(color="rgba(150,150,150,0.6)", width=3),
        name="Course", hoverinfo="skip",
    ))

    # Start / finish markers
    fig.add_trace(go.Scattermapbox(
        lat=[COURSE[0, 0], COURSE[-1, 0]],
        lon=[COURSE[0, 1], COURSE[-1, 1]],
        mode="markers+text",
        marker=dict(size=12, color=["#2ca02c", "#d62728"]),
        text=["Start", "Finish"], textposition="top right",
        name="", hoverinfo="skip",
    ))

    # Density blobs — bin all runners into course segments, size by count
    bins = density_bins(pos_df, cum_dists, total_km)
    active_bins = bins[bins["count"] > 0]
    if not active_bins.empty:
        max_count = active_bins["count"].max()
        sizes = (6 + 28 * (active_bins["count"] / max_count)).tolist()
        fig.add_trace(go.Scattermapbox(
            lat=active_bins["lat"].tolist(),
            lon=active_bins["lon"].tolist(),
            mode="markers",
            marker=dict(
                size=sizes,
                color=active_bins["count"].tolist(),
                colorscale="Blues",
                cmin=0, cmax=int(max_count),
                opacity=0.75,
                colorbar=dict(title="Runners", thickness=10, len=0.5),
            ),
            text=[f"{c} runners" for c in active_bins["count"]],
            hovertemplate="%{text}<extra></extra>",
            name="Runner density",
        ))

    # User dot — white halo behind bright orange dot for contrast
    if st.session_state.gpx_track is not None:
        user_elapsed = t_min - user_delay
        user_pos = gpx_position_at_time(st.session_state.gpx_track, user_elapsed)
        if user_pos is not None:
            fig.add_trace(go.Scattermapbox(
                lat=[user_pos[0]], lon=[user_pos[1]],
                mode="markers",
                marker=dict(size=24, color="white", opacity=0.9),
                hoverinfo="skip", showlegend=False,
            ))
            fig.add_trace(go.Scattermapbox(
                lat=[user_pos[0]], lon=[user_pos[1]],
                mode="markers",
                marker=dict(size=16, color="#FF4500"),
                name="You",
                hovertemplate="You<extra></extra>",
            ))

    center_lat = COURSE[:, 0].mean()
    center_lon = COURSE[:, 1].mean()

    fig.update_layout(
        mapbox=dict(
            style="open-street-map",
            center=dict(lat=center_lat, lon=center_lon),
            zoom=12.5,
        ),
        margin=dict(l=0, r=0, t=0, b=0),
        height=560,
        legend=dict(
            orientation="h", yanchor="bottom", y=1.01,
            xanchor="left", x=0, bgcolor="rgba(0,0,0,0)",
        ),
    )

    st.plotly_chart(fig, use_container_width=True)

    # ── Speed & elevation profile (below map) ────────────────────────────────
    gdf = st.session_state.gpx_gdf
    if gdf is not None:
        total_dist = gdf["dist_km"].iloc[-1]
        avg_speed = gdf["speed_smooth"].dropna().mean()
        elev_gain = (
            gdf["elevation_m"].diff().clip(lower=0).sum()
            if gdf["elevation_m"].notna().any() else None
        )

        m1, m2, m3 = st.columns(3)
        m1.metric("Distance", f"{total_dist:.2f} km")
        m2.metric("Avg speed", f"{avg_speed:.1f} km/h" if not np.isnan(avg_speed) else "—")
        m3.metric("Elevation gain", f"{elev_gain:.0f} m" if elev_gain is not None else "—")

        st.subheader("Speed & elevation profile")
        fig_gpx = go.Figure()
        fig_gpx.add_trace(go.Scatter(
            x=gdf["dist_km"], y=gdf["speed_smooth"],
            name="Speed (km/h)", line=dict(color="#1f77b4", width=2), yaxis="y1",
            hovertemplate="Distance: %{x:.2f} km<br>Speed: %{y:.1f} km/h<extra></extra>",
        ))
        if gdf["elevation_m"].notna().any():
            fig_gpx.add_trace(go.Scatter(
                x=gdf["dist_km"], y=gdf["elevation_m"],
                name="Elevation (m)", line=dict(color="#d62728", width=1.5, dash="dot"),
                fill="tozeroy", fillcolor="rgba(214,39,40,0.07)", yaxis="y2",
                hovertemplate="Distance: %{x:.2f} km<br>Elevation: %{y:.0f} m<extra></extra>",
            ))
        fig_gpx.update_layout(
            xaxis=dict(title="Distance (km)"),
            yaxis=dict(title="Speed (km/h)", side="left"),
            yaxis2=dict(title="Elevation (m)", side="right", overlaying="y", showgrid=False),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            hovermode="x unified",
            margin=dict(l=60, r=60, t=40, b=40),
        )
        st.plotly_chart(fig_gpx, use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# TAB 2 — Public Results
# ═══════════════════════════════════════════════════════════════════════════════

with tab_results:
    st.title("2026 Vancouver Sun Run")
    st.caption("45,013 finishers · April 19, 2026 · Data via github.com/jaclynliujia")

    df = load_data()

    with st.expander("Filters", expanded=False):
        col_sex, col_age, col_city = st.columns(3)
        with col_sex:
            sex_opts = ["All"] + sorted(df["sex"].dropna().unique().tolist())
            sex_sel = st.selectbox("Sex", sex_opts)
        with col_age:
            age_opts = ["All"] + sorted(df["age_group"].dropna().unique().tolist())
            age_sel = st.selectbox("Age group", age_opts)
        with col_city:
            top_cities = df["city"].value_counts().head(30).index.tolist()
            city_sel = st.selectbox("City (top 30)", ["All"] + top_cities)

    filtered = df.copy()
    if sex_sel != "All":
        filtered = filtered[filtered["sex"] == sex_sel]
    if age_sel != "All":
        filtered = filtered[filtered["age_group"] == age_sel]
    if city_sel != "All":
        filtered = filtered[filtered["city"] == city_sel]

    st.caption(f"{len(filtered):,} runners shown")

    # Corral effect
    st.subheader("Corral effect: gun rank → chip rank")
    st.caption(
        "Runners start in waves. A large positive number means they passed "
        "many people after the gun; negative means they were passed."
    )

    corral_df = filtered.dropna(subset=["gun_time_min", "start_delay_sec"])
    display = corral_df.nlargest(500, "positions_gained")[
        ["final_place", "name", "city", "category",
         "chip_time_fmt", "gun_time_fmt", "start_delay_sec", "positions_gained"]
    ].rename(columns={
        "final_place": "Chip Place", "name": "Name", "city": "City",
        "category": "Category", "chip_time_fmt": "Chip Time",
        "gun_time_fmt": "Gun Time", "start_delay_sec": "Start Delay (s)",
        "positions_gained": "Positions Gained",
    })

    st.dataframe(
        display,
        column_config={
            "Positions Gained": st.column_config.NumberColumn(format="%+d"),
            "Start Delay (s)": st.column_config.NumberColumn(format="%.0f s"),
        },
        use_container_width=True,
        hide_index=True,
    )

    # Finish time distribution
    st.subheader("Finish time distribution")
    fig_hist = go.Figure(go.Histogram(
        x=filtered["chip_time_min"].dropna(),
        nbinsx=80, marker_color="#1f77b4", opacity=0.85,
    ))
    fig_hist.update_layout(
        xaxis_title="Chip time (min)", yaxis_title="Finishers",
        bargap=0.05, margin=dict(l=40, r=20, t=20, b=40), showlegend=False,
    )
    st.plotly_chart(fig_hist, use_container_width=True)

    # Median time by age group
    st.subheader("Median finish time by age group")
    age_stats = (
        filtered.groupby(["age_group", "sex"])["chip_time_min"]
        .median().reset_index()
        .rename(columns={"chip_time_min": "median_min", "age_group": "Age Group", "sex": "Sex"})
        .sort_values("Age Group")
    )
    fig_age = go.Figure()
    colors = {"M": "#1f77b4", "F": "#e377c2", "X": "#2ca02c"}
    for sex_val, grp in age_stats.groupby("Sex"):
        fig_age.add_trace(go.Bar(
            x=grp["Age Group"], y=grp["median_min"],
            name=sex_val, marker_color=colors.get(sex_val, "#aaa"),
        ))
    fig_age.update_layout(
        barmode="group", xaxis_title="Age group", yaxis_title="Median chip time (min)",
        margin=dict(l=40, r=20, t=20, b=60), legend_title="Sex",
    )
    st.plotly_chart(fig_age, use_container_width=True)

    # Top cities
    st.subheader("Top cities by finisher count")
    city_counts = filtered["city"].value_counts().head(15).reset_index()
    city_counts.columns = ["City", "Finishers"]
    fig_city = go.Figure(go.Bar(
        x=city_counts["Finishers"], y=city_counts["City"],
        orientation="h", marker_color="#1f77b4",
    ))
    fig_city.update_layout(
        yaxis=dict(autorange="reversed"),
        xaxis_title="Finishers",
        margin=dict(l=120, r=20, t=20, b=40),
    )
    st.plotly_chart(fig_city, use_container_width=True)

    # Start delay vs finish time
    st.subheader("Start delay vs finish time")
    st.caption("Does starting further back in the pack cost you time?")
    sample = filtered.sample(min(3000, len(filtered)), random_state=42)
    fig_scatter = go.Figure(go.Scatter(
        x=sample["start_delay_sec"], y=sample["chip_time_min"],
        mode="markers",
        marker=dict(size=4, color="#1f77b4", opacity=0.4),
        text=sample["name"],
        hovertemplate="%{text}<br>Delay: %{x:.0f}s<br>Time: %{y:.1f} min<extra></extra>",
    ))
    fig_scatter.update_layout(
        xaxis_title="Start delay (seconds)", yaxis_title="Chip time (min)",
        margin=dict(l=40, r=20, t=20, b=40),
    )
    st.plotly_chart(fig_scatter, use_container_width=True)
