"""Bounded linearised permanent-magnet shimming with exact-field evaluation."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import pandas as pd
from scipy.optimize import lsq_linear

from .config import ShimConfig
from .physics import MU0, magpy


@dataclass
class ShimResult:
    recommendations: pd.DataFrame
    before_field_T: np.ndarray
    predicted_field_T: np.ndarray
    before_basis_T_per_T: np.ndarray
    coefficients_T: np.ndarray
    optimizer_message: str


def create_shim_candidates(config: ShimConfig = ShimConfig()) -> pd.DataFrame:
    """Create one physically distinct shim cuboid at each shell location.

    Exactly one orientation is assigned to each slot (radial, tangential or
    scanner-axial). Alternative orientations must be tested in separate runs;
    they are not stacked at the same coordinates.
    """
    mode = config.candidate_orientation.lower()
    if mode not in {"radial", "tangential", "axial"}:
        raise ValueError("candidate_orientation must be radial, tangential or axial.")
    rows = []
    z_values = (np.array([0.0]) if config.axial_positions == 1 else
                np.linspace(-config.axial_half_length_m, config.axial_half_length_m, config.axial_positions))
    for iz, z in enumerate(z_values):
        for ia in range(config.angular_positions):
            phi = 2 * np.pi * ia / config.angular_positions
            x = config.shim_radius_m * np.cos(phi)
            y = config.shim_radius_m * np.sin(phi)
            radial = np.array([np.cos(phi), np.sin(phi), 0.0])
            tangential = np.array([-np.sin(phi), np.cos(phi), 0.0])
            axial = np.array([0.0, 0.0, 1.0])
            direction = {"radial": radial, "tangential": tangential, "axial": axial}[mode]
            rows.append({
                "shim_id": f"S{iz + 1:02d}_{ia + 1:02d}_{mode[0].upper()}",
                "axial_index": int(iz), "angular_index": int(ia),
                "x_m": x, "y_m": y, "z_m": float(z),
                "rot_z_deg": float(np.rad2deg(phi)),
                "dx_m": config.shim_size_m, "dy_m": config.shim_size_m, "dz_m": config.shim_size_m,
                "orientation": mode,
                "ux": float(direction[0]), "uy": float(direction[1]), "uz": float(direction[2]),
            })
    return pd.DataFrame(rows)


def _dipole_basis(points_m: np.ndarray, candidates: pd.DataFrame) -> np.ndarray:
    """Basis output shape (n_candidates, n_points, 3), per 1 tesla polarization."""
    points = np.asarray(points_m, dtype=float)
    positions = candidates[["x_m", "y_m", "z_m"]].to_numpy(float)
    directions = candidates[["ux", "uy", "uz"]].to_numpy(float)
    volumes = (candidates["dx_m"] * candidates["dy_m"] * candidates["dz_m"]).to_numpy(float)
    moments = directions * (volumes / MU0)[:, None]
    all_fields = []
    for pos, moment in zip(positions, moments):
        r = points - pos
        r2 = np.sum(r * r, axis=1)
        if np.any(r2 < 1e-18):
            raise ValueError("A field-map point coincides with a candidate shim magnet.")
        rn = np.sqrt(r2)
        mdotr = np.sum(r * moment[None, :], axis=1)
        field = (MU0 / (4 * np.pi)) * (3 * r * mdotr[:, None] / rn[:, None] ** 5 - moment[None, :] / rn[:, None] ** 3)
        all_fields.append(field)
    return np.asarray(all_fields)


def calculate_shim_basis(points_m: np.ndarray, candidates: pd.DataFrame, prefer_magpylib: bool = True) -> tuple[np.ndarray, str]:
    if prefer_magpylib and magpy is not None:
        sources = []
        for row in candidates.itertuples(index=False):
            source = magpy.magnet.Cuboid(
                position=(float(row.x_m), float(row.y_m), float(row.z_m)),
                dimension=(float(row.dx_m), float(row.dy_m), float(row.dz_m)),
                polarization=(float(row.ux), float(row.uy), float(row.uz)),
            )
            sources.append(source)
        # Use one source at a time so the result shape is stable across Magpylib 5.x releases.
        fields = [np.asarray(magpy.getB(src, points_m), dtype=float).reshape(-1, 3) for src in sources]
        return np.asarray(fields), "Magpylib exact cuboid shim basis"
    return _dipole_basis(points_m, candidates), "Dipole fallback shim basis (approximate)"


def optimise_shimming(
    points_m: np.ndarray,
    base_field_T: np.ndarray,
    config: ShimConfig = ShimConfig(),
    candidates: pd.DataFrame | None = None,
    prefer_magpylib: bool = True,
) -> ShimResult:
    """Optimise bounded shim polarisation coefficients to reduce B0 variation.

    The optimisation uses a first-order approximation to |B + dB|, solving a
    bounded linear least-squares problem. It then evaluates the complete vector
    field and backtracks the correction scale if the exact predicted RMS is worse.
    """
    points = np.asarray(points_m, dtype=float)
    base = np.asarray(base_field_T, dtype=float)
    if points.shape != base.shape or points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_m and base_field_T must both have shape (n, 3).")
    if not np.isfinite(points).all() or not np.isfinite(base).all():
        raise ValueError("Field-map coordinates and values must be finite.")
    if candidates is None:
        candidates = create_shim_candidates(config)
    if len(candidates) == 0:
        raise ValueError("No candidate shim locations were generated.")
    # Reject candidate cubes that physically overlap any measurement point.
    # The bounding-sphere check is conservative and prevents evaluating a shim
    # field inside an actual source magnet.
    point_delta = points[None, :, :] - candidates[["x_m", "y_m", "z_m"]].to_numpy(float)[:, None, :]
    min_distance = np.sqrt(np.min(np.sum(point_delta * point_delta, axis=2), axis=1))
    half_diagonal = 0.5 * np.sqrt(
        candidates["dx_m"].to_numpy(float) ** 2
        + candidates["dy_m"].to_numpy(float) ** 2
        + candidates["dz_m"].to_numpy(float) ** 2
    )
    if np.any(min_distance <= half_diagonal):
        bad = candidates.loc[min_distance <= half_diagonal, "shim_id"].tolist()
        raise ValueError("Some candidate shim cubes overlap the field-map ROI. Increase shim_radius_m or reduce shim_size_m. First affected IDs: " + ", ".join(bad[:5]))
    # Candidate cubes must not overlap one another either. Use bounding spheres
    # as a conservative clearance test before solving the field problem.
    centres = candidates[["x_m", "y_m", "z_m"]].to_numpy(float)
    pair_delta = centres[:, None, :] - centres[None, :, :]
    pair_distance = np.sqrt(np.sum(pair_delta * pair_delta, axis=2))
    required_distance = half_diagonal[:, None] + half_diagonal[None, :]
    np.fill_diagonal(pair_distance, np.inf)
    if np.any(pair_distance <= required_distance):
        i, j = np.argwhere(pair_distance <= required_distance)[0]
        raise ValueError(
            f"Candidate shim cubes {candidates.iloc[i]['shim_id']} and {candidates.iloc[j]['shim_id']} overlap. "
            "Reduce shim size or angular/axial density, or change the candidate layout."
        )

    basis, basis_solver = calculate_shim_basis(points, candidates, prefer_magpylib=prefer_magpylib)
    magnitude = np.linalg.norm(base, axis=1)
    if np.any(magnitude <= 0):
        raise ValueError("Base magnetic field must be non-zero at all points.")
    bhat = base / magnitude[:, None]
    # First-order change in magnitude: d|B| ~= B_hat dot dB.
    raw_design = np.einsum("nmk,nk->nm", basis.transpose(1, 0, 2), bhat)
    mean_sensitivity = np.mean(raw_design, axis=0)
    design = raw_design - mean_sensitivity[None, :]
    current_mean = float(np.mean(magnitude))
    residual = magnitude - current_mean

    design_blocks = [design]
    target_blocks = [-residual]
    if config.target_mean_B0_T is not None and config.mean_preservation_weight > 0:
        # Scale the mean constraint by sqrt(N) so it has a comparable weight
        # to the N pointwise residuals in the least-squares objective.
        mean_scale = np.sqrt(len(magnitude)) * float(config.mean_preservation_weight)
        design_blocks.append((mean_sensitivity * mean_scale)[None, :])
        target_blocks.append(np.array([(float(config.target_mean_B0_T) - current_mean) * mean_scale]))

    reg = max(float(config.regularization), 0.0)
    if reg > 0:
        design_blocks.append(reg * np.eye(design.shape[1]))
        target_blocks.append(np.zeros(design.shape[1]))
    design_aug = np.vstack(design_blocks)
    target_aug = np.concatenate(target_blocks)
    lower = np.full(design.shape[1], -config.max_polarization_T)
    upper = np.full(design.shape[1], config.max_polarization_T)
    fit = lsq_linear(design_aug, target_aug, bounds=(lower, upper), method="trf", max_iter=config.max_nfev, lsmr_tol="auto")
    raw = fit.x

    before_rms = float(np.sqrt(np.mean((magnitude - magnitude.mean()) ** 2)))
    target_mean = current_mean if config.target_mean_B0_T is None else float(config.target_mean_B0_T)
    mean_weight = float(config.mean_preservation_weight) if config.target_mean_B0_T is not None else 0.0
    best_coeff = np.zeros_like(raw)
    best_field = base.copy()
    best_rms = before_rms
    best_objective = before_rms ** 2 + (mean_weight * (current_mean - target_mean)) ** 2
    # Full-vector re-evaluation protects against errors from the linearisation.
    for scale in (1.0, 0.75, 0.5, 0.25, 0.1):
        coeff = raw * scale
        predicted = base + np.einsum("m,mnk->nk", coeff, basis)
        pred_mag = np.linalg.norm(predicted, axis=1)
        pred_mean = float(np.mean(pred_mag))
        pred_rms = float(np.sqrt(np.mean((pred_mag - pred_mean) ** 2)))
        objective = pred_rms ** 2 + (mean_weight * (pred_mean - target_mean)) ** 2
        if objective < best_objective:
            best_objective, best_rms, best_coeff, best_field = objective, pred_rms, coeff, predicted

    recommendations = candidates.copy()
    recommendations["polarization_T"] = best_coeff
    recommendations["polarization_mT"] = np.abs(best_coeff) * 1e3
    recommendations["polarity"] = np.where(best_coeff < -1e-9, "REVERSE", np.where(best_coeff > 1e-9, "FORWARD", "NONE"))
    recommendations["use_shim"] = np.abs(best_coeff) > 1e-5
    recommendations = recommendations.sort_values("polarization_mT", ascending=False).reset_index(drop=True)
    msg = f"{fit.message}; basis: {basis_solver}; exact-field RMS {before_rms * 1e6:.3f} µT -> {best_rms * 1e6:.3f} µT; target mean B0 {target_mean * 1e3:.5f} mT."
    return ShimResult(recommendations, base, best_field, basis, best_coeff, msg)
