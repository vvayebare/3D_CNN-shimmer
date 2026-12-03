from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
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

st.set_page_config(page_title="Magnetic Shimming Workbench", page_icon="🧲", layout="wide")

st.title("Magnetic Shimming Workbench")
st.caption("Physics-based field simulation, field-map analysis and direct shim-tray design research")
with st.expander("Direct-design 3D-CNN — research status", expanded=False):
    st.write("The current research target is a CNN that predicts the shim tray and individual magnets directly: tray dimensions and pocket counts, magnet occupancy, XYZ position, cuboid dimensions, orientation and signed polarisation.")
    direct_checkpoint = Path(__file__).parent / "cnn" / "direct_design_artifacts" / "direct_shim_design_cnn.pt"
    if direct_checkpoint.exists():
        st.success("A direct-design CNN checkpoint is present. Run scripts/evaluate_direct_design_cnn.py before considering its designs.")
    else:
        st.info("The direct-design architecture and training pipeline are included, but no direct-design checkpoint has been trained yet.")
    st.code("python scripts/generate_direct_design_dataset.py --samples 120\npython scripts/train_direct_design_cnn.py --epochs 100\npython scripts/evaluate_direct_design_cnn.py", language="bash")
    st.caption("The dashboard's interactive optimiser remains the physics-based teacher/baseline; direct-CNN dashboard inference is not yet integrated.")
if not magpylib_available():
    st.warning("Magpylib is not installed in this Python environment. The app can analyse uploaded maps, but simulated fields will use an approximate dipole fallback. Install requirements.txt for the finite-cuboid solver.")

if "field_map" not in st.session_state:
    st.session_state.field_map = None
if "result" not in st.session_state:
    st.session_state.result = None
if "solver_name" not in st.session_state:
    st.session_state.solver_name = ""
if "geometry_frame" not in st.session_state:
    st.session_state.geometry_frame = None

with st.sidebar:
    st.header("1 · Field data")
    source_choice = st.radio(
        "Choose your input",
        ["Generate a demo Halbach scanner", "Upload a measured field-map CSV", "Simulate from magnet-geometry CSV"],
    )
    st.divider()
    st.header("2 · Shim configuration")
    shim_radius = st.number_input("Shim centre radius (m)", min_value=0.070, max_value=0.500, value=0.130, step=0.005, format="%.3f")
    shim_size = st.number_input("Shim cube side (m)", min_value=0.003, max_value=0.050, value=0.020, step=0.001, format="%.3f")
    angular_positions = st.select_slider("Angular candidate locations", options=[8, 10, 12, 16, 20], value=12)
    axial_positions = st.select_slider("Axial candidate levels", options=[1, 2, 3, 4, 5, 7], value=5)
    candidate_orientation = st.selectbox("Orientation of shim magnets", ["radial", "tangential", "axial"], index=0)
    shim_axial_half_length = st.number_input("Shim axial half-span (m)", min_value=0.050, max_value=0.500, value=0.180, step=0.010, format="%.3f")
    max_polarization = st.number_input("Maximum shim polarization (T)", min_value=0.05, max_value=1.50, value=1.20, step=0.05)
    reg = st.select_slider("Regularisation", options=[1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3], value=1e-6, format_func=lambda x: f"{x:.0e}")

field_map: FieldMap | None = None
solver_name = ""
geometry_frame = None

if source_choice == "Generate a demo Halbach scanner":
    st.subheader("Demo scanner geometry")
    st.write("A configurable 16 × 12 = 192 block cylindrical Halbach array is used as the default teaching/test geometry. The default demo settings produce a field in the same approximate B0 range as the previous 71.7 mT benchmark, but they are not a reconstruction of your scanner.")
    c1, c2, c3 = st.columns(3)
    with c1:
        magnets_around = st.number_input("Magnets around circumference", 8, 32, 16, step=2)
        radius = st.number_input("Magnet centre radius (m)", 0.12, 0.45, 0.230, step=0.005, format="%.3f")
    with c2:
        axial_rows = st.number_input("Axial magnet rows", 2, 24, 12)
        polarization = st.number_input("Magnet polarization (T)", 0.1, 1.5, 0.50, step=0.05)
    with c3:
        magnet_width = st.number_input("Tangential block width (m)", 0.01, 0.15, 0.080, step=0.005, format="%.3f")
        magnet_depth = st.number_input("Radial block depth (m)", 0.005, 0.10, 0.040, step=0.005, format="%.3f")
    st.caption("The demo includes small seeded magnet-strength and placement variations to create a non-ideal field. Change the seed in the source configuration for a different repeatable case.")
    generate = st.button("Generate field map", type="primary")
    if generate:
        hcfg = HalbachConfig(
            magnets_around=int(magnets_around), axial_rows=int(axial_rows), radius_m=float(radius),
            tangential_width_m=float(magnet_width), radial_depth_m=float(magnet_depth),
            polarization_T=float(polarization),
        )
        with st.spinner("Calculating the field from the 3D magnet array…"):
            geometry_frame, points, field, frame, solver_name = generate_demo_field_map(hcfg, GridConfig())
        field_map = FieldMap(points, field, frame, "simulated Halbach magnet geometry", [])
        st.session_state.field_map = field_map
        st.session_state.geometry_frame = geometry_frame
        st.session_state.solver_name = solver_name
        st.session_state.result = None

elif source_choice == "Upload a measured field-map CSV":
    st.subheader("Measured field-map CSV")
    uploaded = st.file_uploader("Upload field map", type=["csv"], help="Coordinates plus Bx/By/Bz, or coordinates plus Bmag/B0.")
    c1, c2, c3 = st.columns(3)
    with c1:
        coordinate_unit = st.selectbox("Coordinate unit in uploaded file", ["mm", "m", "cm"], index=0)
    with c2:
        field_unit = st.selectbox("Field unit in uploaded file", ["mT", "T", "uT"], index=0)
    with c3:
        scalar_axis = st.selectbox("Assumed direction for scalar B0", ["x", "-x", "y", "-y", "z", "-z"], index=0)
    if uploaded is not None:
        try:
            field_map = parse_field_map_csv(uploaded, coordinate_unit, field_unit, scalar_axis)
            st.session_state.field_map = field_map
            st.session_state.result = None
        except Exception as exc:
            st.error(f"Could not read this field map: {exc}")
    st.info("For best results, upload vector data (Bx, By and Bz). A scalar-only B0 map uses the selected constant field direction as an approximation.")

else:
    st.subheader("Simulate from your magnet-geometry CSV")
    st.write("Use this route when you have the actual scanner magnet list. Each row represents one cuboid magnet in SI units.")
    geometry_upload = st.file_uploader("Upload magnet geometry CSV", type=["csv"], key="geometry_csv")
    c1, c2 = st.columns(2)
    with c1:
        grid_nx = st.number_input("Grid points in X", min_value=3, max_value=15, value=5)
        grid_ny = st.number_input("Grid points in Y", min_value=3, max_value=15, value=5)
    with c2:
        grid_nz = st.number_input("Grid points in Z", min_value=5, max_value=61, value=37)
        roi_half = st.number_input("X/Y half-width (m)", min_value=0.010, max_value=0.100, value=0.045, step=0.005)
    if st.button("Simulate uploaded magnet geometry", type="primary", disabled=geometry_upload is None):
        try:
            geometry_frame = parse_magnet_geometry_csv(geometry_upload)
            points = make_observation_grid(GridConfig(int(grid_nx), int(grid_ny), int(grid_nz), float(roi_half), float(roi_half), 0.150))
            with st.spinner(f"Calculating the field from {len(geometry_frame)} magnets…"):
                field, solver_name = calculate_geometry_field(geometry_frame, points)
            frame = pd.DataFrame({"x_m": points[:, 0], "y_m": points[:, 1], "z_m": points[:, 2],
                                  "Bx_T": field[:, 0], "By_T": field[:, 1], "Bz_T": field[:, 2],
                                  "Bmag_T": np.linalg.norm(field, axis=1)})
            field_map = FieldMap(points, field, frame, "uploaded scanner magnet geometry", [])
            st.session_state.field_map = field_map
            st.session_state.geometry_frame = geometry_frame
            st.session_state.solver_name = solver_name
            st.session_state.result = None
        except Exception as exc:
            st.error(f"Could not simulate this geometry: {exc}")

# Use the latest successfully loaded map even when the user changes tabs/input mode.
if field_map is None:
    field_map = st.session_state.field_map
    solver_name = st.session_state.solver_name
    geometry_frame = st.session_state.geometry_frame

if field_map is None:
    st.info("Start by generating the demo field map or uploading your measured field-map CSV.")
    st.markdown("**CSV templates** are included in the project `data` folder. The README explains the required columns and units.")
    st.stop()

st.divider()
st.subheader("Field-map inspection")
base_metrics = calculate_metrics(field_map.field_T)
metric_cols = st.columns(5)
metric_cols[0].metric("Mean B0", f"{base_metrics['mean_B0_mT']:.4f} mT")
metric_cols[1].metric("1H Larmor", f"{base_metrics['larmor_MHz']:.5f} MHz")
metric_cols[2].metric("Peak-to-peak", f"{base_metrics['peak_to_peak_ppm']:.1f} ppm")
metric_cols[3].metric("RMS", f"{base_metrics['rms_ppm']:.1f} ppm")
metric_cols[4].metric("Points", f"{base_metrics['point_count']}")

if solver_name:
    if "fallback" in solver_name.lower():
        st.warning(solver_name + ". Install the requirements to use Magpylib's finite-cuboid solution.")
    else:
        st.caption(f"Forward solver: {solver_name}")
for note in field_map.notes:
    st.warning(note)

vis = field_map.frame.copy()
vis["B0_ppm_from_mean"] = (vis["Bmag_T"] / vis["Bmag_T"].mean() - 1) * 1e6
left, right = st.columns([1.2, 1])
with left:
    fig = px.scatter_3d(vis, x="x_m", y="y_m", z="z_m", color="B0_ppm_from_mean",
                        color_continuous_midpoint=0, title="Measured/simulated B0 deviation across the ROI",
                        labels={"x_m": "X (m)", "y_m": "Y (m)", "z_m": "Z (m)", "B0_ppm_from_mean": "Deviation (ppm)"})
    fig.update_traces(marker={"size": 3})
    fig.update_layout(height=460, margin=dict(l=0, r=0, t=45, b=0))
    st.plotly_chart(fig, use_container_width=True)
with right:
    hist = px.histogram(vis, x="B0_ppm_from_mean", nbins=35, title="B0 deviation distribution", labels={"B0_ppm_from_mean": "Deviation from mean (ppm)"})
    hist.update_layout(height=460, margin=dict(l=0, r=0, t=45, b=0))
    st.plotly_chart(hist, use_container_width=True)

st.subheader("Physics-based shim optimisation (teacher / baseline)")
st.write("This optimiser estimates corrections for a predefined candidate layout. It supplies a baseline and can generate teacher labels; it is not the direct-output CNN requested for the research target.")
c1, c2 = st.columns(2)
with c1:
    target_mean_b0_mT = st.number_input("Target mean B0 (mT)", min_value=0.001, value=float(base_metrics["mean_B0_mT"]), step=0.01, format="%.5f")
with c2:
    mean_weight = st.slider("Mean B0 preservation weight", min_value=0.0, max_value=5.0, value=1.0, step=0.25, help="Set to zero to optimise homogeneity without constraining mean B0.")
st.caption("Choose shim radius, size and axial span from the actual bore / slot drawing. The solver checks ROI and candidate-to-candidate overlap, but it cannot infer the scanner’s mechanical clearances from a field map.")
run = st.button("Optimise shim configuration", type="primary")
if run:
    scfg = ShimConfig(
        shim_radius_m=float(shim_radius), shim_size_m=float(shim_size),
        angular_positions=int(angular_positions), axial_positions=int(axial_positions),
        candidate_orientation=str(candidate_orientation), axial_half_length_m=float(shim_axial_half_length),
        max_polarization_T=float(max_polarization), regularization=float(reg),
        target_mean_B0_T=float(target_mean_b0_mT) * 1e-3, mean_preservation_weight=float(mean_weight),
    )
    with st.spinner("Building the shim-field basis and solving the bounded optimisation…"):
        try:
            result = optimise_shimming(field_map.points_m, field_map.field_T, scfg)
            st.session_state.result = result
            st.session_state.optimizer_message = result.optimizer_message
        except Exception as exc:
            st.error(f"Optimisation failed: {exc}")

result = st.session_state.result
if result is not None:
    st.divider()
    st.subheader("Predicted improvement")
    after_metrics = calculate_metrics(result.predicted_field_T)
    before_after = build_comparison_table(result.before_field_T, result.predicted_field_T)
    improvement = 100 * (base_metrics["rms_ppm"] - after_metrics["rms_ppm"]) / max(base_metrics["rms_ppm"], 1e-12)
    c1, c2, c3 = st.columns(3)
    c1.metric("RMS homogeneity", f"{after_metrics['rms_ppm']:.1f} ppm", f"{improvement:+.1f}% vs before")
    c2.metric("Peak-to-peak", f"{after_metrics['peak_to_peak_ppm']:.1f} ppm", f"{after_metrics['peak_to_peak_ppm'] - base_metrics['peak_to_peak_ppm']:+.1f} ppm")
    c3.metric("Shim magnets used", f"{int(result.recommendations['use_shim'].sum())} / {len(result.recommendations)}")
    st.dataframe(before_after, use_container_width=True, hide_index=True)
    st.caption(st.session_state.get("optimizer_message", ""))

    after_vis = field_map.frame[["x_m", "y_m", "z_m"]].copy()
    after_vis["Before (ppm)"] = (np.linalg.norm(result.before_field_T, axis=1) / np.mean(np.linalg.norm(result.before_field_T, axis=1)) - 1) * 1e6
    after_vis["Predicted after (ppm)"] = (np.linalg.norm(result.predicted_field_T, axis=1) / np.mean(np.linalg.norm(result.predicted_field_T, axis=1)) - 1) * 1e6
    profile = after_vis.groupby("z_m", as_index=False)[["Before (ppm)", "Predicted after (ppm)" ]].mean()
    profile_long = profile.melt(id_vars="z_m", var_name="Condition", value_name="Mean deviation (ppm)")
    profile_fig = px.line(profile_long, x="z_m", y="Mean deviation (ppm)", color="Condition", markers=True, title="Mean B0 deviation along scanner Z")
    st.plotly_chart(profile_fig, use_container_width=True)

    st.markdown("**Non-zero shim recommendations**")
    active = result.recommendations[result.recommendations["use_shim"]].copy()
    display_cols = ["shim_id", "x_m", "y_m", "z_m", "orientation", "polarization_mT", "polarity"]
    st.dataframe(active[display_cols], use_container_width=True, hide_index=True)
    st.download_button("Download shim recommendations CSV", active[display_cols].to_csv(index=False).encode("utf-8"), "shim_recommendations.csv", "text/csv")
    st.download_button("Download predicted field map CSV", after_vis.to_csv(index=False).encode("utf-8"), "predicted_field_map.csv", "text/csv")
    notes = build_validation_notes(solver_name or "field map supplied by user", field_map.field_source, st.session_state.get("optimizer_message", ""))
    st.download_button("Download engineering validation notes", notes.encode("utf-8"), "validation_notes.txt", "text/plain")
    st.warning("These are simulation-based recommendations. Do not install magnets directly from this table. A design review must check magnet material, polarity, mechanical retention, clearances, forces, access, patient safety and measured repeatability.")

with st.expander("Inspect field-map data"):
    st.dataframe(field_map.frame, use_container_width=True, hide_index=True)
    st.download_button("Download current field map CSV", field_map.frame.to_csv(index=False).encode("utf-8"), "field_map_si.csv", "text/csv")
    if geometry_frame is not None:
        st.download_button("Download scanner magnet geometry CSV", geometry_frame.to_csv(index=False).encode("utf-8"), "scanner_magnet_geometry.csv", "text/csv")

st.divider()
st.caption("Version 0.3.0 · Research and engineering prototype · Not a medical device or clinical validation tool")
