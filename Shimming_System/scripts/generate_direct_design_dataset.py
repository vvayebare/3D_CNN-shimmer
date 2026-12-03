"""Generate field maps paired with complete shim-tray / magnet-design labels.

The teacher searches an explicitly bounded design library. For every synthetic
scanner field, each tray template is evaluated by the physics optimiser; the
selected complete magnet layout becomes the supervised target for the direct CNN.
All ranges are provisional until confirmed against the actual scanner and the
available magnet / manufacturing catalogue.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shimmer.config import GridConfig, HalbachConfig, ShimConfig
from shimmer.design import DesignBounds, magnet_targets, tray_target_normalised, tray_discrete_targets
from shimmer.metrics import calculate_metrics
from shimmer.physics import (build_halbach_geometry, calculate_geometry_field,
                              make_observation_grid, magpylib_available)
from shimmer.shimming import create_shim_candidates, optimise_shimming


# Candidate designs are a small, explainable discrete design-of-experiments set.
# The supervisor / lab should replace these with feasible, measured CAD bounds.
TRAY_TEMPLATES = [
    {"shim_radius_m": 0.128, "shim_size_m": 0.012, "axial_half_length_m": 0.155, "angular_positions": 8, "axial_positions": 4},
    {"shim_radius_m": 0.131, "shim_size_m": 0.016, "axial_half_length_m": 0.170, "angular_positions": 12, "axial_positions": 5},
    {"shim_radius_m": 0.134, "shim_size_m": 0.020, "axial_half_length_m": 0.185, "angular_positions": 16, "axial_positions": 6},
    {"shim_radius_m": 0.128, "shim_size_m": 0.020, "axial_half_length_m": 0.185, "angular_positions": 8, "axial_positions": 6},
    {"shim_radius_m": 0.134, "shim_size_m": 0.012, "axial_half_length_m": 0.170, "angular_positions": 12, "axial_positions": 4},
]


def build_input_volume(field: np.ndarray, points: np.ndarray, grid_shape: tuple[int, int, int]) -> np.ndarray:
    vectors = np.asarray(field, dtype=float)
    magnitude = np.linalg.norm(vectors, axis=1)
    mean_mag = float(magnitude.mean())
    f4 = np.column_stack((vectors / mean_mag, (magnitude - mean_mag) / mean_mag))
    x = points[:, 0] / max(float(np.max(np.abs(points[:, 0]))), 1e-9)
    y = points[:, 1] / max(float(np.max(np.abs(points[:, 1]))), 1e-9)
    z = points[:, 2] / max(float(np.max(np.abs(points[:, 2]))), 1e-9)
    f7 = np.column_stack((f4, x, y, z))
    return f7.reshape(*grid_shape, 7).transpose(3, 0, 1, 2).astype(np.float32)


def score_candidate(before: dict[str, float], after: dict[str, float], active_count: int) -> float:
    """Equal-weight RMS and peak-to-peak ratios plus a small sparsity cost."""
    rms_ratio = after["rms_ppm"] / max(before["rms_ppm"], 1e-9)
    pp_ratio = after["peak_to_peak_ppm"] / max(before["peak_to_peak_ppm"], 1e-9)
    sparsity = active_count / 96.0
    regression_penalty = 1.0 if (rms_ratio >= 1.0 or pp_ratio >= 1.0) else 0.0
    return 0.5 * rms_ratio + 0.5 * pp_ratio + 0.01 * sparsity + regression_penalty


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=120)
    parser.add_argument("--seed", type=int, default=20261204)
    parser.add_argument("--output", type=Path, default=ROOT / "cnn" / "direct_design_dataset.npz")
    parser.add_argument("--grid-nx", type=int, default=5)
    parser.add_argument("--grid-ny", type=int, default=5)
    parser.add_argument("--grid-nz", type=int, default=37)
    args = parser.parse_args()
    if args.samples < 20:
        parser.error("Use at least 20 independent field-map cases.")

    rng = np.random.default_rng(args.seed)
    grid_cfg = GridConfig(nx=args.grid_nx, ny=args.grid_ny, nz=args.grid_nz)
    grid_shape = (grid_cfg.nx, grid_cfg.ny, grid_cfg.nz)
    points = make_observation_grid(grid_cfg)
    bounds = DesignBounds(
        tray_inner_radius_m=(0.112, 0.130),
        tray_wall_thickness_m=(0.018, 0.026),
        tray_z_half_length_m=(0.160, 0.215),
        position_limit_m=0.23,
        magnet_dimension_m=(0.006, 0.020),
        max_polarisation_T=1.20,
        angular_positions=16,
        axial_positions=6,
    )
    conditions = bounds.condition_vector()
    prefer_magpylib = magpylib_available()

    X = np.empty((args.samples, 7, *grid_shape), dtype=np.float32)
    C = np.repeat(conditions[None, :], args.samples, axis=0).astype(np.float32)
    tray_y = np.empty((args.samples, 3), dtype=np.float32)
    magnets_y = np.empty((args.samples, bounds.n_slots, 13), dtype=np.float32)
    tray_discrete_y = np.empty((args.samples, 2), dtype=np.int64)
    before_metrics = np.empty((args.samples, 2), dtype=np.float32)
    teacher_metrics = np.empty((args.samples, 2), dtype=np.float32)
    teacher_both_improved = np.zeros(args.samples, dtype=bool)
    selected_template = np.empty(args.samples, dtype=np.int32)
    base_fields = np.empty((args.samples, len(points), 3), dtype=np.float32)
    groups = np.empty(args.samples, dtype=np.int32)
    solver_names: set[str] = set()
    started = time.time()

    for i in range(args.samples):
        # Three error families support group-aware holdout: nominal tolerances,
        # wider assembly errors, and field-axis / strength disturbances.
        family = i % 3
        if family == 0:
            strength_sigma, position_sigma, phase_range = 0.008, 0.00025, 1.0
        elif family == 1:
            strength_sigma, position_sigma, phase_range = 0.018, 0.00065, 2.0
        else:
            strength_sigma, position_sigma, phase_range = 0.030, 0.00100, 3.0
        hcfg = HalbachConfig(
            seed=int(rng.integers(1, 2**31 - 1)),
            polarization_T=float(rng.uniform(0.485, 0.515)),
            phase_deg=float(rng.uniform(-phase_range, phase_range)),
            strength_sigma=strength_sigma,
            position_sigma_m=position_sigma,
        )
        geometry = build_halbach_geometry(hcfg)
        field, solver_name = calculate_geometry_field(geometry, points, prefer_magpylib=prefer_magpylib)
        solver_names.add(solver_name)
        before = calculate_metrics(field)
        best = None

        for template_idx, template in enumerate(TRAY_TEMPLATES):
            cfg = ShimConfig(
                shim_radius_m=template["shim_radius_m"],
                shim_size_m=template["shim_size_m"],
                angular_positions=template["angular_positions"],
                axial_positions=template["axial_positions"],
                candidate_orientation="radial",
                axial_half_length_m=template["axial_half_length_m"],
                max_polarization_T=bounds.max_polarisation_T,
                regularization=1e-6,
                target_mean_B0_T=before["mean_B0_T"],
                mean_preservation_weight=1.0,
            )
            candidates = create_shim_candidates(cfg)
            result = optimise_shimming(points, field, cfg, candidates, prefer_magpylib=prefer_magpylib)
            after = calculate_metrics(result.predicted_field_T)
            active_count = int(np.count_nonzero(np.abs(result.coefficients_T) >= 0.02))
            score = score_candidate(before, after, active_count)
            if best is None or score < best["score"]:
                wall = template["shim_size_m"] + 0.006
                tray_inner = template["shim_radius_m"] - wall / 2
                tray_z_half = template["axial_half_length_m"] + template["shim_size_m"] / 2 + 0.003
                best = {
                    "score": score, "template_idx": template_idx, "cfg": cfg,
                    "candidates": candidates, "result": result, "after": after,
                    "tray_inner": tray_inner, "wall": wall, "z_half": tray_z_half,
                }

        assert best is not None
        X[i] = build_input_volume(field, points, grid_shape)
        tray_y[i] = tray_target_normalised(best["tray_inner"], best["wall"], best["z_half"], bounds)
        magnets_y[i] = magnet_targets(best["candidates"], best["result"].coefficients_T, bounds)
        tray_discrete_y[i] = tray_discrete_targets(best["cfg"].angular_positions, best["cfg"].axial_positions, bounds)
        before_metrics[i] = [before["rms_ppm"], before["peak_to_peak_ppm"]]
        teacher_metrics[i] = [best["after"]["rms_ppm"], best["after"]["peak_to_peak_ppm"]]
        teacher_both_improved[i] = (best["after"]["rms_ppm"] < before["rms_ppm"] and best["after"]["peak_to_peak_ppm"] < before["peak_to_peak_ppm"])
        selected_template[i] = best["template_idx"]
        base_fields[i] = field.astype(np.float32)
        groups[i] = family

        if (i + 1) % 10 == 0 or i + 1 == args.samples:
            print(f"Generated {i + 1}/{args.samples} cases in {time.time() - started:.1f} s")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output, X=X, conditions=C, tray_y=tray_y, tray_discrete_y=tray_discrete_y, magnets_y=magnets_y,
        before_metrics=before_metrics, teacher_metrics=teacher_metrics,
        selected_template=selected_template, base_fields_T=base_fields, teacher_both_improved=teacher_both_improved,
        grid_points_m=points.astype(np.float32), grid_shape=np.asarray(grid_shape, dtype=np.int32),
        group_id=groups, solver_names=np.asarray(sorted(solver_names)),
        teacher=np.asarray("best-performing candidate from bounded physics-optimiser tray design search"),
        target_is_ground_truth=np.asarray(False), seed=np.asarray(args.seed),
    )
    report = {
        "samples": args.samples, "grid_shape": grid_shape, "maximum_slots_per_tray": bounds.n_slots, "angular_count_options": bounds.angular_count_options, "axial_count_options": bounds.axial_count_options,
        "input_channels": ["Bx/mean_B", "By/mean_B", "Bz/mean_B", "Bmag_deviation/mean_B", "x", "y", "z"],
        "output": "tray inner radius / wall thickness / axial half-length / angular pocket count / axial row count; per-slot occupancy, XYZ position, cuboid dimensions, quaternion orientation, signed polarisation",
        "teacher": "best candidate among five provisional tray templates, evaluated by bounded least-squares physics optimiser",
        "solver": sorted(solver_names), "group_families": {"0": "nominal", "1": "wider assembly errors", "2": "field-axis / strength disturbances"},
        "mean_before_rms_ppm": float(before_metrics[:, 0].mean()),
        "mean_before_peak_to_peak_ppm": float(before_metrics[:, 1].mean()),
        "mean_teacher_rms_ppm": float(teacher_metrics[:, 0].mean()),
        "mean_teacher_peak_to_peak_ppm": float(teacher_metrics[:, 1].mean()),
        "teacher_cases_improving_both_metrics": int(teacher_both_improved.sum()),
        "limitations": [
            "Provisional tray templates and tolerance ranges, not verified scanner CAD limits.",
            "Teacher labels are numerical optimiser outputs, not experimentally proven optimal designs.",
            "If Magpylib is unavailable, the dipole fallback is used and is not valid for final design approval.",
        ],
        "elapsed_seconds": round(time.time() - started, 2),
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"Saved direct-design dataset: {args.output}")


if __name__ == "__main__":
    main()
