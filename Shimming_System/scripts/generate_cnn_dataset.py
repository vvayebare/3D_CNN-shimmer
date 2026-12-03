"""Generate synthetic supervised field-map / shim-label pairs.

Labels are produced by the current physics-based optimiser. This is teacher-
student training: the CNN learns to approximate that optimiser, not a measured
or independently proven physical ground truth.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from shimmer.cnn_model import field_map_to_volume
from shimmer.config import GridConfig, HalbachConfig, ShimConfig
from shimmer.metrics import calculate_metrics
from shimmer.physics import build_halbach_geometry, calculate_geometry_field, make_observation_grid, magpylib_available
from shimmer.shimming import create_shim_candidates, optimise_shimming


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=320, help="Number of synthetic scanner cases (default: 320).")
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--output", type=Path, default=ROOT / "cnn" / "synthetic_shimming_dataset.npz")
    parser.add_argument("--grid-nx", type=int, default=5)
    parser.add_argument("--grid-ny", type=int, default=5)
    parser.add_argument("--grid-nz", type=int, default=37)
    args = parser.parse_args()
    if args.samples < 20:
        parser.error("Use at least 20 samples to create a train/validation dataset.")

    rng = np.random.default_rng(args.seed)
    grid_cfg = GridConfig(nx=args.grid_nx, ny=args.grid_ny, nz=args.grid_nz)
    grid_shape = (grid_cfg.nx, grid_cfg.ny, grid_cfg.nz)
    points = make_observation_grid(grid_cfg)
    shim_cfg = ShimConfig()
    candidates = create_shim_candidates(shim_cfg)
    prefer_magpylib = magpylib_available()

    X = np.empty((args.samples, 4, *grid_shape), dtype=np.float32)
    y = np.empty((args.samples, len(candidates)), dtype=np.float32)
    fields = np.empty((args.samples, len(points), 3), dtype=np.float32)
    before_rms = np.empty(args.samples, dtype=np.float32)
    teacher_rms = np.empty(args.samples, dtype=np.float32)

    started = time.time()
    solver_name = None
    for i in range(args.samples):
        # Vary plausible *simulation perturbations*. These ranges are provisional
        # and should be replaced by measured manufacturing/tolerance distributions.
        hcfg = HalbachConfig(
            seed=int(rng.integers(1, 2**31 - 1)),
            polarization_T=float(rng.uniform(0.48, 0.52)),
            phase_deg=float(rng.uniform(-2.0, 2.0)),
            strength_sigma=float(rng.uniform(0.005, 0.025)),
            position_sigma_m=float(rng.uniform(0.0002, 0.0009)),
        )
        geometry = build_halbach_geometry(hcfg)
        field, solver_name = calculate_geometry_field(geometry, points, prefer_magpylib=prefer_magpylib)
        target = optimise_shimming(points, field, shim_cfg, candidates, prefer_magpylib=prefer_magpylib)

        X[i] = field_map_to_volume(field, grid_shape)
        y[i] = np.clip(target.coefficients_T / shim_cfg.max_polarization_T, -1.0, 1.0)
        fields[i] = field.astype(np.float32)
        before_rms[i] = calculate_metrics(field)["rms_ppm"]
        teacher_rms[i] = calculate_metrics(target.predicted_field_T)["rms_ppm"]

        if (i + 1) % 25 == 0 or i + 1 == args.samples:
            elapsed = time.time() - started
            print(f"Generated {i + 1}/{args.samples} cases ({elapsed:.1f} s)")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        X=X,
        y=y,
        fields_T=fields,
        grid_points_m=points.astype(np.float32),
        grid_shape=np.asarray(grid_shape, dtype=np.int32),
        max_polarization_T=np.asarray(shim_cfg.max_polarization_T, dtype=np.float32),
        before_rms_ppm=before_rms,
        teacher_rms_ppm=teacher_rms,
        solver_name=np.asarray(solver_name or "unknown"),
        teacher=np.asarray("current bounded least-squares shimming optimiser"),
        generation_seed=np.asarray(args.seed),
    )
    metadata = {
        "samples": args.samples,
        "grid_shape": grid_shape,
        "input_channels": ["Bx/mean_Bmag", "By/mean_Bmag", "Bz/mean_Bmag", "Bmag_deviation/mean_Bmag"],
        "output": f"{len(candidates)} shim-slot coefficients, normalised to [-1, 1]",
        "solver": solver_name,
        "teacher": "current bounded least-squares shimming optimiser",
        "target_is_ground_truth": False,
        "note": "Synthetic teacher labels only. Not validated against physical scanner measurements.",
        "mean_before_rms_ppm": float(before_rms.mean()),
        "mean_teacher_rms_ppm": float(teacher_rms.mean()),
        "elapsed_seconds": round(time.time() - started, 2),
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    print(f"Saved dataset: {args.output}")


if __name__ == "__main__":
    main()
