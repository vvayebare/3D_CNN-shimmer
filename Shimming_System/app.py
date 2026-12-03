from __future__ import annotations

from pathlib import Path
import html

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from shimmer.config import GridConfig, HalbachConfig, ShimConfig
from shimmer.data import FieldMap, parse_field_map_csv, parse_magnet_geometry_csv
from shimmer.metrics import calculate_metrics
from shimmer.physics import (
    calculate_geometry_field,
    generate_demo_field_map,
    magpylib_available,
    make_observation_grid,
)
from shimmer.reporting import build_comparison_table, build_validation_notes
from shimmer.shimming import optimise_shimming


# -----------------------------------------------------------------------------
# Page setup and design system
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Magnetic Shimming Workbench",
    page_icon="M",
    layout="wide",
    initial_sidebar_state="expanded",
)

APP_VERSION = "0.4.1"
NAVY = "#0B1424"
PANEL = "#111F33"
PANEL_SOFT = "#15263D"
BLUE = "#5BA8FF"
ORANGE = "#F0783C"
TEXT = "#EDF3FB"
MUTED = "#9AAEC5"
GRID = "rgba(153, 177, 204, 0.14)"

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=DM+Sans:wght@400;500;600;700&display=swap');

    :root {
      --msw-bg: #0B1424;
      --msw-panel: #111F33;
      --msw-panel-soft: #15263D;
      --msw-blue: #5BA8FF;
      --msw-orange: #F0783C;
      --msw-text: #EDF3FB;
      --msw-muted: #9AAEC5;
      --msw-line: rgba(153,177,204,.16);
    }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp { background: var(--msw-bg); color: var(--msw-text); }
    [data-testid="stAppViewContainer"] { background:
      radial-gradient(ellipse at 72% -10%, rgba(40,105,177,.18), transparent 36%),
      var(--msw-bg); }
    [data-testid="stHeader"] { background: rgba(11,20,36,.86); }
    [data-testid="stSidebar"] { background: #0D192A; border-right: 1px solid var(--msw-line); }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.1rem; }
    .block-container { max-width: 1580px; padding-top: 1.35rem; padding-bottom: 3rem; }
    h1, h2, h3, h4 { color: var(--msw-text); letter-spacing: -.025em; }
    h1 { font-weight: 700; }
    p, label, .stMarkdown { color: var(--msw-text); }
    small, .muted, [data-testid="stCaptionContainer"] { color: var(--msw-muted) !important; }

    [data-testid="stMetric"] {
      background: linear-gradient(145deg, rgba(22,40,63,.98), rgba(16,31,50,.98));
      border: 1px solid var(--msw-line); border-radius: 13px;
      padding: 15px 17px 14px; min-height: 108px;
    }
    [data-testid="stMetricLabel"] p { color: var(--msw-muted) !important; font-size: .78rem; letter-spacing: .035em; }
    [data-testid="stMetricValue"] { color: var(--msw-text); font-size: 1.65rem; font-weight: 650; }
    [data-testid="stMetricDelta"] { font-size: .78rem; }

    [data-testid="stTabs"] [role="tablist"] {
      gap: 5px; border-bottom: 1px solid var(--msw-line); padding-bottom: 5px;
    }
    [data-testid="stTabs"] button[role="tab"] {
      background: transparent; border-radius: 9px 9px 0 0;
      color: var(--msw-muted); padding: .65rem 1rem; font-weight: 600;
    }
    [data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
      color: var(--msw-text); border-bottom: 2px solid var(--msw-blue);
      background: rgba(91,168,255,.08);
    }
    .stButton > button, .stDownloadButton > button {
      border-radius: 9px; border: 1px solid rgba(91,168,255,.55);
      background: linear-gradient(135deg, #2878C8, #1F65AB);
      color: white; font-weight: 650; min-height: 2.65rem;
      transition: transform .14s ease, border-color .14s ease, filter .14s ease;
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
      border-color: #8BC3FF; filter: brightness(1.08); transform: translateY(-1px); color: white;
    }
    .stButton > button:focus, .stDownloadButton > button:focus { box-shadow: 0 0 0 2px rgba(91,168,255,.28); }
    [data-testid="stBaseButton-secondary"] { background: rgba(255,255,255,.035) !important; border-color: var(--msw-line) !important; }
    [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
    [data-testid="stFileUploader"] section {
      background: #122239; border-color: var(--msw-line); border-radius: 9px; color: var(--msw-text);
    }
    [data-testid="stExpander"] { background: rgba(17,31,51,.55); border: 1px solid var(--msw-line); border-radius: 11px; }
    [data-testid="stDataFrame"] { border: 1px solid var(--msw-line); border-radius: 10px; overflow: hidden; }
    [data-testid="stAlert"] { border-radius: 10px; }
    hr { border-color: var(--msw-line); }

    .msw-brand { display:flex; align-items:center; gap:11px; margin: 0 0 1.2rem 0; }
    .msw-mark { width:38px; height:38px; border-radius:10px; display:flex; align-items:center; justify-content:center;
      background:linear-gradient(145deg,#2A81D3,#15518E); color:white; font-weight:800; font-size:1.05rem;
      box-shadow:0 7px 20px rgba(31,113,190,.22); }
    .msw-brand-title { font-size:.91rem; line-height:1.2; font-weight:700; color:var(--msw-text); letter-spacing:.01em; }
    .msw-brand-sub { color:var(--msw-muted); font-family:'DM Mono',monospace; font-size:.62rem; letter-spacing:.12em; margin-top:3px; }
    .msw-header { display:flex; align-items:flex-start; justify-content:space-between; gap:20px; padding: 4px 0 21px; }
    .msw-eyebrow { color:var(--msw-blue); font-family:'DM Mono',monospace; font-size:.68rem; letter-spacing:.15em; text-transform:uppercase; margin-bottom:8px; }
    .msw-title { color:var(--msw-text); font-size:2rem; line-height:1.08; font-weight:700; letter-spacing:-.045em; }
    .msw-subtitle { color:var(--msw-muted); font-size:.93rem; margin-top:8px; max-width:760px; line-height:1.5; }
    .msw-version { white-space:nowrap; border:1px solid var(--msw-line); background:rgba(255,255,255,.035); border-radius:8px; padding:7px 10px;
      color:var(--msw-muted); font-family:'DM Mono',monospace; font-size:.68rem; }
    .msw-status { display:inline-flex; align-items:center; gap:8px; border:1px solid var(--msw-line); border-radius:999px; padding:6px 10px;
      background:rgba(255,255,255,.035); color:var(--msw-muted); font-family:'DM Mono',monospace; font-size:.64rem; letter-spacing:.07em; text-transform:uppercase; }
    .msw-dot { width:7px; height:7px; border-radius:50%; background:#53C58A; box-shadow:0 0 0 4px rgba(83,197,138,.12); }
    .msw-dot.warn { background:var(--msw-orange); box-shadow:0 0 0 4px rgba(240,120,60,.12); }
    .msw-section { display:flex; align-items:center; gap:10px; margin: 2px 0 14px; }
    .msw-section-index { color:var(--msw-blue); font-family:'DM Mono',monospace; font-size:.69rem; }
    .msw-section-title { color:var(--msw-text); font-size:1.08rem; font-weight:700; letter-spacing:-.02em; }
    .msw-section-note { color:var(--msw-muted); font-size:.77rem; margin-left:auto; }
    .msw-card { background:linear-gradient(145deg,rgba(21,38,61,.96),rgba(16,30,49,.96)); border:1px solid var(--msw-line);
      border-radius:13px; padding:17px 18px; height:100%; }
    .msw-card-kicker { color:var(--msw-muted); text-transform:uppercase; font-family:'DM Mono',monospace; font-size:.63rem; letter-spacing:.12em; }
    .msw-card-title { color:var(--msw-text); font-size:1rem; font-weight:650; margin-top:7px; }
    .msw-card-copy { color:var(--msw-muted); font-size:.83rem; line-height:1.5; margin-top:7px; }
    .msw-big-number { color:var(--msw-text); font-size:1.7rem; font-weight:700; letter-spacing:-.04em; margin-top:7px; }
    .msw-callout { border:1px solid rgba(91,168,255,.28); border-left:3px solid var(--msw-blue); background:rgba(40,105,177,.09);
      padding:12px 14px; border-radius:9px; color:#C8DCF2; font-size:.84rem; line-height:1.5; }
    .msw-warning { border:1px solid rgba(240,120,60,.28); border-left:3px solid var(--msw-orange); background:rgba(240,120,60,.075);
      padding:12px 14px; border-radius:9px; color:#F2D3C3; font-size:.82rem; line-height:1.5; }
    .msw-empty { padding:34px 24px; text-align:center; border:1px dashed rgba(153,177,204,.28); border-radius:15px;
      background:rgba(17,31,51,.38); }
    .msw-empty-title { font-size:1.15rem; font-weight:700; color:var(--msw-text); margin-bottom:7px; }
    .msw-empty-copy { color:var(--msw-muted); font-size:.86rem; line-height:1.55; max-width:620px; margin:0 auto; }
    .msw-foot { border-top:1px solid var(--msw-line); margin-top:28px; padding-top:14px; color:#71869F; font-size:.69rem; display:flex; justify-content:space-between; gap:10px; }
    code, .stCode { font-family:'DM Mono',monospace !important; }
    @media (max-width: 900px) {
      .msw-title { font-size:1.55rem; }
      .msw-header { display:block; }
      .msw-version { display:inline-block; margin-top:14px; }
      .msw-section-note { display:none; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def section(index: str, title: str, note: str = "") -> None:
    st.markdown(
        f'<div class="msw-section"><span class="msw-section-index">{html.escape(index)}</span>'
        f'<span class="msw-section-title">{html.escape(title)}</span>'
        f'<span class="msw-section-note">{html.escape(note)}</span></div>',
        unsafe_allow_html=True,
    )


def status_chip(label: str, warning: bool = False) -> str:
    dot_class = "msw-dot warn" if warning else "msw-dot"
    return f'<span class="msw-status"><span class="{dot_class}"></span>{html.escape(label)}</span>'


def style_plotly(fig: go.Figure, height: int = 430) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="DM Sans, sans-serif", color=TEXT, size=12),
        title=dict(font=dict(size=14, color=TEXT), x=0.02, xanchor="left"),
        margin=dict(l=12, r=12, t=48, b=12),
        height=height,
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=MUTED)),
        coloraxis_colorbar=dict(tickfont=dict(color=MUTED), outlinewidth=0),
    )
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickfont=dict(color=MUTED))
    return fig


def field_deviation_frame(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    magnitudes = out["Bmag_T"].to_numpy(float)
    mean_mag = float(np.mean(magnitudes))
    out["B0_deviation_ppm"] = (magnitudes / mean_mag - 1.0) * 1e6
    return out


def make_xy_slice_figure(frame: pd.DataFrame) -> go.Figure | None:
    if not {"x_m", "y_m", "z_m", "B0_deviation_ppm"}.issubset(frame.columns):
        return None
    z_values = np.sort(frame["z_m"].unique())
    if len(z_values) < 2:
        return None
    z0 = float(z_values[np.argmin(np.abs(z_values))])
    slice_df = frame[np.isclose(frame["z_m"], z0)]
    if len(slice_df) < 4:
        return None
    pivot = slice_df.pivot_table(index="y_m", columns="x_m", values="B0_deviation_ppm", aggfunc="mean")
    if pivot.shape[0] < 2 or pivot.shape[1] < 2:
        return None
    fig = go.Figure(go.Heatmap(
        x=pivot.columns.to_numpy() * 1000,
        y=pivot.index.to_numpy() * 1000,
        z=pivot.to_numpy(),
        colorscale="RdBu",
        zmid=0,
        colorbar=dict(title=dict(text="ppm", font=dict(color=MUTED)), tickfont=dict(color=MUTED)),
        hovertemplate="x: %{x:.1f} mm<br>y: %{y:.1f} mm<br>deviation: %{z:.1f} ppm<extra></extra>",
    ))
    fig.update_layout(title=f"Transverse slice at z = {z0 * 1000:.1f} mm", xaxis_title="X (mm)", yaxis_title="Y (mm)")
    return style_plotly(fig, 380)


def make_z_profile(frame: pd.DataFrame, after_field: np.ndarray | None = None) -> go.Figure:
    work = frame[["z_m", "Bmag_T"]].copy()
    work["Before"] = (work["Bmag_T"] / work["Bmag_T"].mean() - 1.0) * 1e6
    profile = work.groupby("z_m", as_index=False)["Before"].mean()
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=profile["z_m"] * 1000, y=profile["Before"], mode="lines+markers",
        name="Before", line=dict(color=BLUE, width=2.4), marker=dict(size=5),
    ))
    if after_field is not None:
        after_mag = np.linalg.norm(after_field, axis=1)
        after_df = pd.DataFrame({"z_m": frame["z_m"].to_numpy(), "magnitude": after_mag})
        after_df["After"] = (after_df["magnitude"] / after_df["magnitude"].mean() - 1.0) * 1e6
        after_profile = after_df.groupby("z_m", as_index=False)["After"].mean()
        fig.add_trace(go.Scatter(
            x=after_profile["z_m"] * 1000, y=after_profile["After"], mode="lines+markers",
            name="Predicted after", line=dict(color=ORANGE, width=2.4), marker=dict(size=5),
        ))
    fig.update_layout(title="Longitudinal field profile", xaxis_title="Scanner axis Z (mm)", yaxis_title="Mean deviation (ppm)")
    return style_plotly(fig, 360)


def metric_delta(before: float, after: float) -> float:
    if abs(before) < 1e-12:
        return 0.0
    return (before - after) / abs(before) * 100.0


# -----------------------------------------------------------------------------
# Session state
# -----------------------------------------------------------------------------
for key, default in {
    "field_map": None,
    "result": None,
    "solver_name": "",
    "geometry_frame": None,
    "optimizer_message": "",
    "active_source": "",
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


# -----------------------------------------------------------------------------
# Sidebar: inputs and design constraints
# -----------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div class="msw-brand"><div class="msw-mark">M</div><div>'
        '<div class="msw-brand-title">MAGNETIC SHIMMING</div>'
        '<div class="msw-brand-sub">RESEARCH WORKBENCH</div></div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("<div class='msw-eyebrow'>01 / Input source</div>", unsafe_allow_html=True)
    source_choice = st.selectbox(
        "Field data",
        ["Generate demo scanner", "Upload measured field map", "Simulate magnet geometry"],
        label_visibility="collapsed",
    )

    field_map: FieldMap | None = None
    geometry_frame = None
    solver_name = ""

    if source_choice == "Generate demo scanner":
        with st.expander("Demo scanner parameters", expanded=True):
            with st.form("demo_form"):
                magnets_around = st.number_input("Magnets around circumference", 8, 32, 16, step=2)
                axial_rows = st.number_input("Axial magnet rows", 2, 24, 12)
                radius = st.number_input("Magnet centre radius (m)", 0.12, 0.45, 0.230, step=0.005, format="%.3f")
                polarization = st.number_input("Magnet polarisation (T)", 0.1, 1.5, 0.50, step=0.05)
                magnet_width = st.number_input("Tangential block width (m)", 0.01, 0.15, 0.080, step=0.005, format="%.3f")
                magnet_depth = st.number_input("Radial block depth (m)", 0.005, 0.10, 0.040, step=0.005, format="%.3f")
                generate_demo = st.form_submit_button("Generate field map", use_container_width=True)
            if generate_demo:
                hcfg = HalbachConfig(
                    magnets_around=int(magnets_around), axial_rows=int(axial_rows), radius_m=float(radius),
                    tangential_width_m=float(magnet_width), radial_depth_m=float(magnet_depth),
                    polarization_T=float(polarization),
                )
                try:
                    with st.spinner("Calculating the 3D magnetic field…"):
                        geometry_frame, points, field, frame, solver_name = generate_demo_field_map(hcfg, GridConfig())
                    st.session_state.field_map = FieldMap(points, field, frame, "simulated Halbach geometry", [])
                    st.session_state.geometry_frame = geometry_frame
                    st.session_state.solver_name = solver_name
                    st.session_state.result = None
                    st.session_state.active_source = "demo"
                    st.success(f"Field map generated: {len(points):,} points")
                except Exception as exc:
                    st.error(f"Simulation failed: {exc}")

    elif source_choice == "Upload measured field map":
        with st.expander("Upload settings", expanded=True):
            uploaded = st.file_uploader("Field-map CSV", type=["csv"], key="field_map_upload")
            col_u1, col_u2 = st.columns(2)
            with col_u1:
                coordinate_unit = st.selectbox("Coordinates", ["mm", "m", "cm"], index=0)
            with col_u2:
                field_unit = st.selectbox("Field", ["mT", "T", "uT"], index=0)
            scalar_axis = st.selectbox("Scalar B0 direction assumption", ["x", "-x", "y", "-y", "z", "-z"], index=0)
            load_map = st.button("Load field map", use_container_width=True, disabled=uploaded is None)
            if load_map and uploaded is not None:
                try:
                    loaded = parse_field_map_csv(uploaded, coordinate_unit, field_unit, scalar_axis)
                    st.session_state.field_map = loaded
                    st.session_state.result = None
                    st.session_state.geometry_frame = None
                    st.session_state.solver_name = "Measured field map, no forward solver applied"
                    st.session_state.active_source = "measurement"
                    st.success(f"Loaded {len(loaded.points_m):,} measurement points")
                except Exception as exc:
                    st.error(f"CSV could not be loaded: {exc}")
            st.caption("Vector Bx, By and Bz data are preferred. Scalar B0 has no direction information.")

    else:
        with st.expander("Geometry and observation grid", expanded=True):
            geometry_upload = st.file_uploader("Magnet geometry CSV", type=["csv"], key="geometry_upload")
            gx, gy = st.columns(2)
            with gx:
                grid_nx = st.number_input("Grid X", 3, 15, 5)
            with gy:
                grid_ny = st.number_input("Grid Y", 3, 15, 5)
            gz, gr = st.columns(2)
            with gz:
                grid_nz = st.number_input("Grid Z", 5, 61, 37)
            with gr:
                roi_half = st.number_input("ROI half-width (m)", 0.010, 0.100, 0.045, step=0.005)
            simulate_geometry = st.button("Simulate scanner geometry", use_container_width=True, disabled=geometry_upload is None)
            if simulate_geometry and geometry_upload is not None:
                try:
                    geometry_frame = parse_magnet_geometry_csv(geometry_upload)
                    points = make_observation_grid(GridConfig(int(grid_nx), int(grid_ny), int(grid_nz), float(roi_half), float(roi_half), 0.150))
                    with st.spinner(f"Solving field from {len(geometry_frame)} cuboid magnets…"):
                        field, solver_name = calculate_geometry_field(geometry_frame, points)
                    frame = pd.DataFrame({
                        "x_m": points[:, 0], "y_m": points[:, 1], "z_m": points[:, 2],
                        "Bx_T": field[:, 0], "By_T": field[:, 1], "Bz_T": field[:, 2],
                        "Bmag_T": np.linalg.norm(field, axis=1),
                    })
                    st.session_state.field_map = FieldMap(points, field, frame, "uploaded scanner magnet geometry", [])
                    st.session_state.geometry_frame = geometry_frame
                    st.session_state.solver_name = solver_name
                    st.session_state.result = None
                    st.session_state.active_source = "geometry"
                    st.success(f"Simulated {len(points):,} points from {len(geometry_frame):,} magnets")
                except Exception as exc:
                    st.error(f"Geometry simulation failed: {exc}")

    st.divider()
    st.markdown("<div class='msw-eyebrow'>02 / Shim constraints</div>", unsafe_allow_html=True)
    with st.expander("Candidate shim layout", expanded=True):
        shim_radius = st.number_input("Shim centre radius (m)", 0.070, 0.500, 0.130, step=0.005, format="%.3f")
        shim_size = st.number_input("Shim cube side (m)", 0.003, 0.050, 0.020, step=0.001, format="%.3f")
        angular_positions = st.select_slider("Angular candidate positions", options=[8, 10, 12, 16, 20], value=12)
        axial_positions = st.select_slider("Axial candidate levels", options=[1, 2, 3, 4, 5, 7], value=5)
        candidate_orientation = st.selectbox("Candidate orientation", ["radial", "tangential", "axial"])
        shim_axial_half_length = st.number_input("Shim axial half-span (m)", 0.050, 0.500, 0.180, step=0.010, format="%.3f")
        max_polarization = st.number_input("Maximum shim polarisation (T)", 0.05, 1.50, 1.20, step=0.05)
        reg = st.select_slider("Regularisation", options=[1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3], value=1e-6, format_func=lambda x: f"{x:.0e}")

    st.markdown(
        '<div class="msw-card" style="padding:13px;margin-top:12px">'
        '<div class="msw-card-kicker">Research integrity</div>'
        '<div class="msw-card-copy">Demo geometry and approximate solver outputs are labelled. A predicted design is not an installation instruction.</div></div>',
        unsafe_allow_html=True,
    )


# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
solver_available = magpylib_available()
header_left, header_right = st.columns([5, 1.35])
with header_left:
    st.markdown(
        '<div class="msw-header"><div><div class="msw-eyebrow">Magnetic field engineering / research prototype</div>'
        '<div class="msw-title">Magnetic Shimming Workbench</div>'
        '<div class="msw-subtitle">Explore field homogeneity, test physics-based shim corrections and prepare direct-design CNN research.</div></div></div>',
        unsafe_allow_html=True,
    )
with header_right:
    st.markdown(f'<div style="text-align:right"><span class="msw-version">VERSION {APP_VERSION}</span></div>', unsafe_allow_html=True)

status_label = "Magpylib solver available" if solver_available else "Dipole fallback only"
st.markdown(status_chip(status_label, warning=not solver_available), unsafe_allow_html=True)

field_map = st.session_state.field_map
geometry_frame = st.session_state.geometry_frame
solver_name = st.session_state.solver_name
result = st.session_state.result

if field_map is None:
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown(
        '<div class="msw-empty"><div class="msw-eyebrow">Workspace ready</div>'
        '<div class="msw-empty-title">Connect a field map to begin</div>'
        '<div class="msw-empty-copy">Generate an illustrative Halbach array, upload a measured field-map CSV, or load the scanner magnet geometry. Your results will appear across the analysis workspaces.</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="msw-card"><div class="msw-card-kicker">01 / Inspect</div><div class="msw-card-title">Field analysis</div><div class="msw-card-copy">Review B0 deviation, spatial distribution, transverse slices and axial profiles.</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="msw-card"><div class="msw-card-kicker">02 / Optimise</div><div class="msw-card-title">Physics baseline</div><div class="msw-card-copy">Estimate corrections for a predefined candidate shim arrangement.</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="msw-card"><div class="msw-card-kicker">03 / Develop</div><div class="msw-card-title">Direct-design CNN</div><div class="msw-card-copy">Prepare the simulation dataset and evaluation workflow for full tray-and-magnet prediction.</div></div>', unsafe_allow_html=True)
    st.markdown('<div class="msw-foot"><span>MAGNETIC SHIMMING WORKBENCH</span><span>Research prototype · Not for clinical use</span></div>', unsafe_allow_html=True)
    st.stop()

base_metrics = calculate_metrics(field_map.field_T)
vis = field_deviation_frame(field_map.frame)

# Global metric strip
kpis = st.columns(5)
kpi_data = [
    ("MEAN B0", f"{base_metrics['mean_B0_mT']:.4f}", "mT"),
    ("1H LARMOR", f"{base_metrics['larmor_MHz']:.5f}", "MHz"),
    ("RMS HOMOGENEITY", f"{base_metrics['rms_ppm']:,.1f}", "ppm"),
    ("PEAK-TO-PEAK", f"{base_metrics['peak_to_peak_ppm']:,.1f}", "ppm"),
    ("SAMPLE POINTS", f"{base_metrics['point_count']:,}", "points"),
]
for col, (label, value, unit) in zip(kpis, kpi_data):
    with col:
        st.metric(label, value, unit)

if "fallback" in (solver_name or "").lower():
    st.markdown('<div class="msw-warning">The current field map was calculated with the dipole fallback. This approximation is useful for software testing, but it is not suitable for final scanner design or validation. Install the project dependencies and confirm Magpylib is active.</div>', unsafe_allow_html=True)
elif field_map.notes:
    for note in field_map.notes:
        st.markdown(f'<div class="msw-warning">{html.escape(note)}</div>', unsafe_allow_html=True)
elif st.session_state.active_source == "measurement":
    st.markdown('<div class="msw-callout">Measured field map loaded. No scanner forward simulation has been applied to this dataset.</div>', unsafe_allow_html=True)

# Workspace tabs
overview_tab, field_tab, geometry_tab, shim_tab, data_tab, research_tab = st.tabs([
    "Overview", "Field explorer", "Scanner geometry", "Shim design", "Data & reports", "CNN research",
])

with overview_tab:
    section("A1", "Field overview", "Current field map")
    col_left, col_right = st.columns([1.45, 1])
    with col_left:
        fig = px.scatter_3d(
            vis, x="x_m", y="y_m", z="z_m", color="B0_deviation_ppm",
            color_continuous_scale="RdBu", color_continuous_midpoint=0,
            labels={"x_m": "X (m)", "y_m": "Y (m)", "z_m": "Z (m)", "B0_deviation_ppm": "Deviation (ppm)"},
        )
        fig.update_traces(marker=dict(size=3.2, opacity=0.88))
        fig.update_layout(title="B0 deviation across the ROI", scene=dict(
            xaxis_title="X (m)", yaxis_title="Y (m)", zaxis_title="Z (m)",
            bgcolor="rgba(0,0,0,0)", aspectmode="data",
            xaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor=GRID, color=MUTED),
            yaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor=GRID, color=MUTED),
            zaxis=dict(backgroundcolor="rgba(0,0,0,0)", gridcolor=GRID, color=MUTED),
        ))
        style_plotly(fig, 465)
        st.plotly_chart(fig, use_container_width=True, config={"displaylogo": False}, key="overview_field_3d")
    with col_right:
        hist = px.histogram(vis, x="B0_deviation_ppm", nbins=42, color_discrete_sequence=[BLUE])
        hist.update_layout(title="Distribution of B0 deviation", xaxis_title="Deviation from mean (ppm)", yaxis_title="Point count", bargap=0.08)
        style_plotly(hist, 225)
        st.plotly_chart(hist, use_container_width=True, config={"displaylogo": False}, key="overview_deviation_histogram")
        zfig = make_z_profile(field_map.frame)
        st.plotly_chart(zfig, use_container_width=True, config={"displaylogo": False}, key="overview_z_profile")

    section("A2", "Run context", "Input provenance")
    r1, r2, r3 = st.columns(3)
    r1.markdown(f'<div class="msw-card"><div class="msw-card-kicker">Field source</div><div class="msw-card-title">{html.escape(field_map.field_source)}</div><div class="msw-card-copy">Data currently loaded in this session.</div></div>', unsafe_allow_html=True)
    r2.markdown(f'<div class="msw-card"><div class="msw-card-kicker">Forward solver</div><div class="msw-card-title">{html.escape(solver_name or "Not applicable")}</div><div class="msw-card-copy">Solver status should be recorded with every simulation.</div></div>', unsafe_allow_html=True)
    r3.markdown(f'<div class="msw-card"><div class="msw-card-kicker">Scanner geometry</div><div class="msw-card-title">{len(geometry_frame):,} magnets</div><div class="msw-card-copy">{ "Geometry is available for inspection." if geometry_frame is not None else "No geometry file is currently loaded." }</div></div>', unsafe_allow_html=True)

with field_tab:
    section("B1", "Field distribution", "Spatial inspection")
    left, right = st.columns([1, 1])
    with left:
        slice_fig = make_xy_slice_figure(vis)
        if slice_fig is not None:
            st.plotly_chart(slice_fig, use_container_width=True, config={"displaylogo": False}, key="field_xy_slice")
        else:
            st.info("A transverse heatmap requires a structured grid with at least two X and Y positions at a shared Z plane.")
    with right:
        hist2 = px.histogram(vis, x="B0_deviation_ppm", nbins=50, color_discrete_sequence=[BLUE])
        hist2.update_layout(title="Pointwise deviation histogram", xaxis_title="B0 deviation (ppm)", yaxis_title="Number of points")
        style_plotly(hist2, 380)
        st.plotly_chart(hist2, use_container_width=True, config={"displaylogo": False}, key="field_deviation_histogram")
    st.plotly_chart(make_z_profile(field_map.frame, result.predicted_field_T if result is not None else None), use_container_width=True, config={"displaylogo": False}, key="field_z_profile")
    section("B2", "Field statistics", "Magnitude distribution")
    stats = pd.DataFrame([
        {"Statistic": "Minimum B0", "Value": base_metrics["min_B0_mT"], "Unit": "mT"},
        {"Statistic": "Maximum B0", "Value": base_metrics["max_B0_mT"], "Unit": "mT"},
        {"Statistic": "Standard deviation", "Value": base_metrics["std_mT"], "Unit": "mT"},
        {"Statistic": "RMS homogeneity", "Value": base_metrics["rms_ppm"], "Unit": "ppm"},
        {"Statistic": "Peak-to-peak homogeneity", "Value": base_metrics["peak_to_peak_ppm"], "Unit": "ppm"},
    ])
    st.dataframe(stats, use_container_width=True, hide_index=True)

with geometry_tab:
    section("C1", "Scanner magnet assembly", "Geometry inspection")
    if geometry_frame is None:
        st.markdown('<div class="msw-empty"><div class="msw-empty-title">No magnet geometry loaded</div><div class="msw-empty-copy">Generate the illustrative Halbach geometry or upload the laboratory magnet-geometry CSV from the sidebar to inspect individual blocks.</div></div>', unsafe_allow_html=True)
    else:
        geo = geometry_frame.copy()
        geo["polarisation_T"] = np.linalg.norm(geo[["Jx_local_T", "Jy_local_T", "Jz_local_T"]].to_numpy(float), axis=1)
        fig_geo = px.scatter_3d(
            geo, x="x_m", y="y_m", z="z_m", color="polarisation_T", hover_name="magnet_id" if "magnet_id" in geo.columns else None,
            color_continuous_scale="Blues", labels={"x_m": "X (m)", "y_m": "Y (m)", "z_m": "Z (m)", "polarisation_T": "Polarisation (T)"},
        )
        fig_geo.update_traces(marker=dict(size=4, opacity=.9))
        fig_geo.update_layout(title="Cuboid magnet centre positions", scene=dict(aspectmode="data", bgcolor="rgba(0,0,0,0)"))
        style_plotly(fig_geo, 560)
        st.plotly_chart(fig_geo, use_container_width=True, config={"displaylogo": False}, key="geometry_magnet_positions")
        gc1, gc2, gc3 = st.columns(3)
        gc1.metric("Magnet count", f"{len(geo):,}")
        gc2.metric("Mean polarisation", f"{geo['polarisation_T'].mean():.4f} T")
        gc3.metric("Maximum polarisation", f"{geo['polarisation_T'].max():.4f} T")
        with st.expander("Inspect magnet geometry table"):
            st.dataframe(geo, use_container_width=True, hide_index=True)
        st.download_button("Export scanner geometry CSV", geo.to_csv(index=False).encode("utf-8"), "scanner_geometry_si.csv", "text/csv")

with shim_tab:
    section("D1", "Physics-based shim optimisation", "Teacher / baseline")
    st.markdown('<div class="msw-callout">This is a bounded physics-based optimiser for a predefined candidate layout. It is the reference baseline and potential teacher for the direct-design CNN. It does not yet generate a fully parameterised tray design.</div>', unsafe_allow_html=True)
    col_a, col_b, col_c = st.columns(3)
    with col_a:
        target_mean_b0_mT = st.number_input("Target mean B0 (mT)", min_value=0.001, value=float(base_metrics["mean_B0_mT"]), step=0.01, format="%.5f")
    with col_b:
        mean_weight = st.slider("Mean B0 preservation weight", 0.0, 5.0, 1.0, 0.25)
    with col_c:
        st.metric("Candidate positions", f"{int(angular_positions) * int(axial_positions)}")

    run_optimisation = st.button("Run physics optimiser", type="primary", use_container_width=False)
    if run_optimisation:
        scfg = ShimConfig(
            shim_radius_m=float(shim_radius), shim_size_m=float(shim_size),
            angular_positions=int(angular_positions), axial_positions=int(axial_positions),
            candidate_orientation=str(candidate_orientation), axial_half_length_m=float(shim_axial_half_length),
            max_polarization_T=float(max_polarization), regularization=float(reg),
            target_mean_B0_T=float(target_mean_b0_mT) * 1e-3,
            mean_preservation_weight=float(mean_weight),
        )
        try:
            with st.spinner("Building shim-field basis and solving constrained optimisation…"):
                st.session_state.result = optimise_shimming(field_map.points_m, field_map.field_T, scfg)
                st.session_state.optimizer_message = st.session_state.result.optimizer_message
            st.success("Optimisation completed. Review the predicted metrics and engineering constraints below.")
        except Exception as exc:
            st.error(f"Optimisation failed: {exc}")

    result = st.session_state.result
    if result is None:
        st.markdown('<div class="msw-empty"><div class="msw-empty-title">No optimisation run in this session</div><div class="msw-empty-copy">Set the candidate layout in the sidebar, then run the optimiser to generate a predicted field and shim recommendation table.</div></div>', unsafe_allow_html=True)
    else:
        after_metrics = calculate_metrics(result.predicted_field_T)
        rms_improvement = metric_delta(base_metrics["rms_ppm"], after_metrics["rms_ppm"])
        pp_improvement = metric_delta(base_metrics["peak_to_peak_ppm"], after_metrics["peak_to_peak_ppm"])
        st.divider()
        section("D2", "Predicted homogeneity change", "Simulation result, not physical validation")
        om1, om2, om3, om4 = st.columns(4)
        om1.metric("RMS after", f"{after_metrics['rms_ppm']:,.1f} ppm", f"{rms_improvement:+.1f}% improvement" if rms_improvement >= 0 else f"{rms_improvement:.1f}% change", delta_color="normal")
        om2.metric("Peak-to-peak after", f"{after_metrics['peak_to_peak_ppm']:,.1f} ppm", f"{pp_improvement:+.1f}% improvement" if pp_improvement >= 0 else f"{pp_improvement:.1f}% change", delta_color="normal")
        om3.metric("Mean B0 after", f"{after_metrics['mean_B0_mT']:.4f} mT")
        active = result.recommendations[result.recommendations["use_shim"]].copy()
        om4.metric("Active shim magnets", f"{len(active)} / {len(result.recommendations)}")

        if rms_improvement > 0 and pp_improvement > 0:
            st.markdown('<div class="msw-callout">Both homogeneity metrics improved in this simulation. The result still requires solver verification, mechanical review and measurement on the physical scanner.</div>', unsafe_allow_html=True)
        else:
            st.markdown('<div class="msw-warning">The optimiser did not improve both required homogeneity metrics. Do not treat this candidate as a successful shim design.</div>', unsafe_allow_html=True)

        before_after = build_comparison_table(result.before_field_T, result.predicted_field_T)
        st.dataframe(before_after, use_container_width=True, hide_index=True)
        st.plotly_chart(make_z_profile(field_map.frame, result.predicted_field_T), use_container_width=True, config={"displaylogo": False}, key="shim_predicted_z_profile")
        section("D3", "Active shim recommendations", "Candidate positions and strengths")
        display_cols = [c for c in ["shim_id", "x_m", "y_m", "z_m", "orientation", "polarization_mT", "polarity"] if c in active.columns]
        st.dataframe(active[display_cols], use_container_width=True, hide_index=True)
        st.download_button("Download shim recommendations", active[display_cols].to_csv(index=False).encode("utf-8"), "shim_recommendations.csv", "text/csv")
        field_after_frame = field_map.frame[["x_m", "y_m", "z_m"]].copy()
        field_after_frame["Bx_T"] = result.predicted_field_T[:, 0]
        field_after_frame["By_T"] = result.predicted_field_T[:, 1]
        field_after_frame["Bz_T"] = result.predicted_field_T[:, 2]
        field_after_frame["Bmag_T"] = np.linalg.norm(result.predicted_field_T, axis=1)
        st.download_button("Download predicted field map", field_after_frame.to_csv(index=False).encode("utf-8"), "predicted_field_map.csv", "text/csv")
        notes = build_validation_notes(solver_name or "field map supplied by user", field_map.field_source, st.session_state.optimizer_message)
        st.download_button("Download engineering review notes", notes.encode("utf-8"), "engineering_review_notes.txt", "text/plain")
        st.markdown('<div class="msw-warning">Do not install magnets directly from this output. A qualified design review must verify magnet material, polarity, mechanical retention, clearances, forces, patient safety and measured repeatability.</div>', unsafe_allow_html=True)

with data_tab:
    section("E1", "Field-map data", "Raw values and exports")
    st.markdown(f'<div class="msw-card"><div class="msw-card-kicker">Loaded dataset</div><div class="msw-card-title">{html.escape(field_map.field_source)}</div><div class="msw-card-copy">{len(field_map.frame):,} points · Coordinates stored in metres · Fields stored in tesla</div></div>', unsafe_allow_html=True)
    d1, d2 = st.columns(2)
    with d1:
        st.download_button("Download current field map CSV", field_map.frame.to_csv(index=False).encode("utf-8"), "field_map_si.csv", "text/csv", use_container_width=True)
    with d2:
        if geometry_frame is not None:
            st.download_button("Download scanner geometry CSV", geometry_frame.to_csv(index=False).encode("utf-8"), "scanner_geometry_si.csv", "text/csv", use_container_width=True)
        else:
            st.button("Scanner geometry not loaded", disabled=True, use_container_width=True)
    with st.expander("Preview field-map table", expanded=True):
        st.dataframe(field_map.frame, use_container_width=True, hide_index=True, height=380)
    if result is not None:
        with st.expander("Preview predicted field map"):
            st.dataframe(field_after_frame, use_container_width=True, hide_index=True, height=300)

with research_tab:
    section("F1", "Direct-design CNN", "Research development status")
    direct_checkpoint = Path(__file__).parent / "cnn" / "direct_design_artifacts" / "direct_shim_design_cnn.pt"
    old_checkpoint = Path(__file__).parent / "cnn" / "artifacts" / "shim_cnn3d_best.pt"
    if direct_checkpoint.exists():
        st.markdown('<div class="msw-warning">A direct-design checkpoint is present. It must pass the independent evaluation pipeline and physical-design constraints before its outputs are considered.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="msw-callout">Direct-design architecture and training scripts are present, but a validated direct-design checkpoint has not yet been trained. The older fixed-slot CNN checkpoint is a different experiment and does not meet the direct tray-and-magnet prediction requirement.</div>', unsafe_allow_html=True)
    r1, r2, r3 = st.columns(3)
    r1.markdown('<div class="msw-card"><div class="msw-card-kicker">Input</div><div class="msw-card-title">3D field representation</div><div class="msw-card-copy">Vector field components, B-magnitude deviation, spatial coordinates and scanner/design context.</div></div>', unsafe_allow_html=True)
    r2.markdown('<div class="msw-card"><div class="msw-card-kicker">Prediction</div><div class="msw-card-title">Tray and magnet design</div><div class="msw-card-copy">Tray parameters, pocket occupancy, magnet positions, dimensions, orientation and signed polarisation.</div></div>', unsafe_allow_html=True)
    r3.markdown('<div class="msw-card"><div class="msw-card-kicker">Acceptance</div><div class="msw-card-title">RMS and peak-to-peak</div><div class="msw-card-copy">Both homogeneity metrics must improve, with feasible geometry and repeatable measured results.</div></div>', unsafe_allow_html=True)
    section("F2", "Development commands", "Run from the project root")
    st.code(
        ".\\.venv\\Scripts\\python.exe scripts\\generate_direct_design_dataset.py --samples 120\n"
        ".\\.venv\\Scripts\\python.exe scripts\\train_direct_design_cnn.py --epochs 100\n"
        ".\\.venv\\Scripts\\python.exe scripts\\evaluate_direct_design_cnn.py",
        language="powershell",
    )
    st.markdown('<div class="msw-warning">Synthetic data are scientifically useful only when their forward model, geometry, material properties and uncertainty ranges are representative of the scanner. Dataset size alone does not establish validity.</div>', unsafe_allow_html=True)
    with st.expander("Research validation gates"):
        st.markdown(
            "1. Reconstruct the actual scanner geometry from laboratory records.\n"
            "2. Compare Magpylib finite-cuboid field predictions against measured Bx, By and Bz at matched coordinates.\n"
            "3. Quantify model discrepancy and calibrate only supported unknown parameters.\n"
            "4. Generate synthetic cases using documented manufacturing and measurement tolerances.\n"
            "5. Split train, validation and test sets by geometry and disturbance family, not by randomly neighbouring points.\n"
            "6. Verify predicted tray containment, magnet overlap, orientation and material limits.\n"
            "7. Compare CNN predictions against the physics optimiser on an untouched test set.\n"
            "8. Validate on the physical scanner using the same ROI and acquisition protocol before and after shimming."
        )
    if old_checkpoint.exists():
        st.caption("Legacy fixed-slot CNN checkpoint detected. It predicts predefined shim-slot coefficients, not a complete tray-and-magnet design.")


st.markdown(
    '<div class="msw-foot"><span>MAGNETIC SHIMMING WORKBENCH · RESEARCH PROTOTYPE</span>'
    '<span>Simulation outputs require engineering review · Not a medical device</span></div>',
    unsafe_allow_html=True,
)
