import numpy as np
import pandas as pd

from shimmer.data import parse_field_map_csv
from shimmer.metrics import calculate_metrics
from shimmer.physics import build_halbach_geometry, make_observation_grid
from shimmer.config import HalbachConfig, GridConfig


def test_demo_geometry_has_192_magnets():
    geometry = build_halbach_geometry(HalbachConfig())
    assert len(geometry) == 192


def test_default_grid_has_925_points():
    points = make_observation_grid(GridConfig())
    assert points.shape == (925, 3)


def test_metrics_larmor_and_uniformity():
    field = np.tile([0.0, 0.0, 0.071], (12, 1))
    metrics = calculate_metrics(field)
    assert abs(metrics["mean_B0_mT"] - 71.0) < 1e-9
    assert metrics["peak_to_peak_ppm"] == 0
    assert metrics["rms_ppm"] < 1e-6
    assert abs(metrics["larmor_MHz"] - 3.022) < 0.01


def test_scalar_field_map_parses_to_si():
    df = pd.DataFrame({"x_mm": [0, 1, 0, 1, 0, 1, 0, 1], "y_mm": [0] * 8,
                       "z_mm": list(range(8)), "B0_mT": [71] * 8})
    result = parse_field_map_csv(df, coordinate_unit="mm", field_unit="mT", scalar_b0_axis="x")
    assert result.points_m[1, 0] == 0.001
    assert np.allclose(result.magnitude_T, 0.071)
    assert result.field_source.startswith("scalar")


def test_shim_optimizer_reduces_demo_rms():
    from shimmer.config import ShimConfig
    from shimmer.metrics import calculate_metrics
    from shimmer.physics import generate_demo_field_map
    from shimmer.shimming import optimise_shimming

    _, points, field, _, _ = generate_demo_field_map(
        HalbachConfig(), GridConfig()
    )
    cfg = ShimConfig(
        shim_radius_m=0.130,
        shim_size_m=0.020,
        angular_positions=8,
        axial_positions=3,
        max_polarization_T=1.20,
        regularization=1e-6,
        target_mean_B0_T=float(np.mean(np.linalg.norm(field, axis=1))),
        mean_preservation_weight=1.0,
    )
    result = optimise_shimming(points, field, cfg, prefer_magpylib=False)
    before_metrics = calculate_metrics(field)
    after_metrics = calculate_metrics(result.predicted_field_T)
    assert after_metrics["rms_ppm"] < before_metrics["rms_ppm"]
    assert abs(after_metrics["mean_B0_mT"] - before_metrics["mean_B0_mT"]) < 0.2
    assert len(result.recommendations) == 8 * 3
