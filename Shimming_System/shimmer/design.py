"""Physical representation, decoding and checks for CNN-generated shim designs."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class DesignBounds:
    tray_inner_radius_m: tuple[float, float] = (0.115, 0.145)
    tray_wall_thickness_m: tuple[float, float] = (0.012, 0.028)
    tray_z_half_length_m: tuple[float, float] = (0.145, 0.205)
    position_limit_m: float = 0.22
    magnet_dimension_m: tuple[float, float] = (0.006, 0.025)
    max_polarisation_T: float = 1.20
    occupancy_threshold: float = 0.50
    minimum_clearance_m: float = 0.001
    angular_positions: int = 16  # maximum supported pocket lattice
    axial_positions: int = 6
    angular_count_options: tuple[int, ...] = (8, 10, 12, 16)
    axial_count_options: tuple[int, ...] = (3, 4, 5, 6)

    @property
    def n_slots(self) -> int:
        return self.angular_positions * self.axial_positions

    def condition_vector(self, roi_half_widths_m=(0.045, 0.045, 0.100), bore_radius_m=0.190) -> np.ndarray:
        """Return fixed-order, dimensionless scanner/design-conditioning inputs."""
        vals = np.array([
            roi_half_widths_m[0] / 0.10,
            roi_half_widths_m[1] / 0.10,
            roi_half_widths_m[2] / 0.22,
            bore_radius_m / 0.25,
            self.tray_inner_radius_m[0] / 0.20,
            self.tray_inner_radius_m[1] / 0.20,
            self.tray_wall_thickness_m[0] / 0.05,
            self.tray_wall_thickness_m[1] / 0.05,
            self.tray_z_half_length_m[0] / 0.25,
            self.tray_z_half_length_m[1] / 0.25,
            self.magnet_dimension_m[1] / 0.05,
            self.max_polarisation_T / 2.0,
        ], dtype=np.float32)
        return vals


def tray_target_normalised(inner_radius_m: float, wall_thickness_m: float,
                           z_half_length_m: float, bounds: DesignBounds) -> np.ndarray:
    def norm(value: float, limits: tuple[float, float]) -> float:
        return float(np.clip((value - limits[0]) / (limits[1] - limits[0]), 0.0, 1.0))
    return np.array([
        norm(inner_radius_m, bounds.tray_inner_radius_m),
        norm(wall_thickness_m, bounds.tray_wall_thickness_m),
        norm(z_half_length_m, bounds.tray_z_half_length_m),
    ], dtype=np.float32)


def tray_discrete_targets(angular_positions: int, axial_positions: int, bounds: DesignBounds) -> np.ndarray:
    return np.array([bounds.angular_count_options.index(int(angular_positions)),
                     bounds.axial_count_options.index(int(axial_positions))], dtype=np.int64)


def magnet_targets(candidates: pd.DataFrame, coefficients_T: np.ndarray, bounds: DesignBounds,
                   active_threshold_T: float = 0.02) -> np.ndarray:
    """Pack variable tray layouts into a maximum-capacity slot lattice.

    Target columns: valid-slot mask, occupancy, xyz, dimensions, quaternion,
    signed polarisation. Padded slots are masked from the regression losses.
    """
    coeff = np.asarray(coefficients_T, dtype=float)
    if len(candidates) != len(coeff) or len(candidates) > bounds.n_slots:
        raise ValueError("Candidate and coefficient counts are inconsistent with the maximum slot capacity.")
    out = np.zeros((bounds.n_slots, 13), dtype=np.float32)
    for i, row in enumerate(candidates.itertuples(index=False)):
        slot = int(row.axial_index) * bounds.angular_positions + int(row.angular_index)
        phi = np.deg2rad(float(row.rot_z_deg))
        radial = np.array([np.cos(phi), np.sin(phi), 0.0])
        quat = Rotation.align_vectors([radial], [[0.0, 0.0, 1.0]])[0].as_quat()
        out[slot, 0] = 1.0  # valid slot in this tray template
        out[slot, 1] = float(abs(coeff[i]) >= active_threshold_T)
        out[slot, 2:5] = np.array([row.x_m, row.y_m, row.z_m], dtype=float) / bounds.position_limit_m
        dims = np.array([row.dx_m, row.dy_m, row.dz_m], dtype=float)
        dmin, dmax = bounds.magnet_dimension_m
        out[slot, 5:8] = np.clip((dims - dmin) / (dmax - dmin), 0.0, 1.0)
        out[slot, 8:12] = quat.astype(np.float32)
        out[slot, 12] = np.clip(coeff[i] / bounds.max_polarisation_T, -1.0, 1.0)
    return out


def decode_design(tray_norm: Iterable[float], magnet_norm: np.ndarray, bounds: DesignBounds,
                  angular_positions: int | None = None, axial_positions: int | None = None,
                  occupancy_threshold: float | None = None) -> tuple[dict, pd.DataFrame]:
    """Convert network outputs to tray and magnet geometry in SI units."""
    tray_values = np.asarray(tray_norm, dtype=float).reshape(-1)
    mag = np.asarray(magnet_norm, dtype=float)
    if tray_values.shape != (3,) or mag.shape != (bounds.n_slots, 12):
        raise ValueError("Unexpected tray or magnet output shape.")
    if not np.isfinite(tray_values).all() or not np.isfinite(mag).all():
        raise ValueError("Predicted design contains non-finite values.")
    threshold = bounds.occupancy_threshold if occupancy_threshold is None else occupancy_threshold
    def unnorm(value: float, limits: tuple[float, float]) -> float:
        return float(limits[0] + np.clip(value, 0.0, 1.0) * (limits[1] - limits[0]))

    n_ang = bounds.angular_positions if angular_positions is None else int(angular_positions)
    n_ax = bounds.axial_positions if axial_positions is None else int(axial_positions)
    if n_ang not in bounds.angular_count_options or n_ax not in bounds.axial_count_options:
        raise ValueError("Predicted tray pocket counts are outside the supported design library.")
    tray = {
        "inner_radius_m": unnorm(tray_values[0], bounds.tray_inner_radius_m),
        "wall_thickness_m": unnorm(tray_values[1], bounds.tray_wall_thickness_m),
        "outer_radius_m": unnorm(tray_values[0], bounds.tray_inner_radius_m) + unnorm(tray_values[1], bounds.tray_wall_thickness_m),
        "z_half_length_m": unnorm(tray_values[2], bounds.tray_z_half_length_m),
        "angular_positions": n_ang,
        "axial_positions": n_ax,
    }
    rows = []
    for i, item in enumerate(mag):
        q = item[7:11]
        qnorm = float(np.linalg.norm(q))
        if qnorm < 1e-8:
            q = np.array([0.0, 0.0, 0.0, 1.0])
        else:
            q = q / qnorm
        dmin, dmax = bounds.magnet_dimension_m
        dims = dmin + np.clip(item[4:7], 0.0, 1.0) * (dmax - dmin)
        strength = float(np.clip(item[11], -1.0, 1.0) * bounds.max_polarisation_T)
        active_prob = float(1.0 / (1.0 + np.exp(-np.clip(item[0], -40, 40))))
        axial_index, angular_index = divmod(i, bounds.angular_positions)
        slot_exists = axial_index < n_ax and angular_index < n_ang
        rows.append({
            "slot_id": f"S{i + 1:03d}", "active_probability": active_prob,
            "slot_exists": bool(slot_exists),
            "active": bool(slot_exists and active_prob >= threshold and abs(strength) >= 0.02),
            "x_m": float(np.clip(item[1], -1, 1) * bounds.position_limit_m),
            "y_m": float(np.clip(item[2], -1, 1) * bounds.position_limit_m),
            "z_m": float(np.clip(item[3], -1, 1) * bounds.position_limit_m),
            "dx_m": float(dims[0]), "dy_m": float(dims[1]), "dz_m": float(dims[2]),
            "qx": float(q[0]), "qy": float(q[1]), "qz": float(q[2]), "qw": float(q[3]),
            "polarisation_local_z_T": strength,
            "polarisation_magnitude_T": abs(strength),
            "polarity": "REVERSE" if strength < 0 else ("FORWARD" if strength > 0 else "NONE"),
        })
    return tray, pd.DataFrame(rows)


def validate_design(tray: dict, magnets: pd.DataFrame, bounds: DesignBounds,
                    roi_half_widths_m=(0.045, 0.045, 0.100)) -> list[str]:
    """Return physical/manufacturing checks. Any message means do not fabricate."""
    issues: list[str] = []
    inner, outer = float(tray["inner_radius_m"]), float(tray["outer_radius_m"])
    if inner <= 0 or outer <= inner:
        issues.append("Tray radii are invalid: outer radius must exceed positive inner radius.")
    if float(tray["z_half_length_m"]) <= 0:
        issues.append("Tray axial half-length must be positive.")
    active = magnets[magnets["active"]].copy().reset_index(drop=True)
    if active.empty:
        issues.append("The design contains no active shim magnets.")
        return issues
    pos = active[["x_m", "y_m", "z_m"]].to_numpy(float)
    radii = np.linalg.norm(pos[:, :2], axis=1)
    dims = active[["dx_m", "dy_m", "dz_m"]].to_numpy(float)
    # Check the full oriented cuboid envelope, not only its centre point.
    radial_or_axial_overrun = False
    for row, centre, size, radius in zip(active.itertuples(index=False), pos, dims, radii):
        rotation = Rotation.from_quat([row.qx, row.qy, row.qz, row.qw]).as_matrix()
        radial_direction = np.array([centre[0], centre[1], 0.0]) / max(radius, 1e-12)
        radial_extent = float(np.sum(np.abs(rotation.T @ radial_direction) * size / 2.0))
        axial_extent = float(np.sum(np.abs(rotation.T @ np.array([0.0, 0.0, 1.0])) * size / 2.0))
        if radius - radial_extent < inner - 1e-9 or radius + radial_extent > outer + 1e-9:
            radial_or_axial_overrun = True
        if abs(centre[2]) + axial_extent > float(tray["z_half_length_m"]) + 1e-9:
            radial_or_axial_overrun = True
    if radial_or_axial_overrun:
        issues.append("At least one complete magnet cuboid does not fit inside the tray wall/axial envelope.")
    if np.any(dims <= 0) or np.any(dims > bounds.magnet_dimension_m[1] + 1e-9):
        issues.append("One or more magnet dimensions are outside the allowed catalogue bounds.")
    if np.any(np.abs(active["polarisation_local_z_T"].to_numpy(float)) > bounds.max_polarisation_T + 1e-9):
        issues.append("A magnet polarisation exceeds the allowed material limit.")
    # Conservative bounding-sphere non-overlap test.
    half_diag = 0.5 * np.linalg.norm(dims, axis=1)
    delta = pos[:, None, :] - pos[None, :, :]
    distances = np.linalg.norm(delta, axis=2)
    np.fill_diagonal(distances, np.inf)
    clearance = half_diag[:, None] + half_diag[None, :] + bounds.minimum_clearance_m
    if np.any(distances < clearance):
        issues.append("Active shim magnets overlap or violate the minimum clearance (bounding-sphere test).")
    # Conservative ROI exclusion: bounding sphere must be clear of the ROI box.
    roi = np.asarray(roi_half_widths_m, dtype=float)
    for row, radius in zip(pos, half_diag):
        closest = np.maximum(np.abs(row) - roi, 0.0)
        if np.linalg.norm(closest) <= radius:
            issues.append("At least one active shim magnet intersects the imaging/measurement ROI clearance envelope.")
            break
    return issues


def calculate_design_shim_field(magnets: pd.DataFrame, points_m: np.ndarray,
                                allow_dipole_fallback: bool = False) -> tuple[np.ndarray, str]:
    """Evaluate active predicted cuboids; exact Magpylib preferred, dipole is opt-in only."""
    points = np.asarray(points_m, dtype=float)
    try:
        import magpylib as magpy
    except ImportError:
        magpy = None
    active = magnets[magnets["active"]]
    if magpy is not None:
        sources = []
        for row in active.itertuples(index=False):
            orientation = Rotation.from_quat([row.qx, row.qy, row.qz, row.qw])
            sources.append(magpy.magnet.Cuboid(
                position=(row.x_m, row.y_m, row.z_m), orientation=orientation,
                dimension=(row.dx_m, row.dy_m, row.dz_m),
                polarization=(0.0, 0.0, row.polarisation_local_z_T),
            ))
        field = (np.asarray(magpy.getB(sources, points, sumup=True), dtype=float).reshape(-1, 3)
                 if sources else np.zeros((len(points), 3), dtype=float))
        return field, "Magpylib finite cuboid shim field"
    if not allow_dipole_fallback:
        raise RuntimeError("Magpylib is required for final direct-design verification. Pass allow_dipole_fallback=True only for a labelled software smoke test.")
    # Far-field fallback, intentionally explicit and never suitable for final validation.
    from .physics import MU0
    total = np.zeros((len(points), 3), dtype=float)
    for row in active.itertuples(index=False):
        rot = Rotation.from_quat([row.qx, row.qy, row.qz, row.qw])
        local_m = rot.apply([0.0, 0.0, float(row.polarisation_local_z_T)])
        moment = local_m * (float(row.dx_m * row.dy_m * row.dz_m) / MU0)
        r = points - np.array([row.x_m, row.y_m, row.z_m], dtype=float)
        r2 = np.sum(r*r, axis=1)
        if np.any(r2 < 1e-18):
            raise ValueError("An observation point coincides with a predicted shim magnet.")
        rn = np.sqrt(r2)
        mdotr = np.sum(r * moment[None, :], axis=1)
        total += (MU0 / (4*np.pi)) * (3*r*mdotr[:, None]/rn[:, None]**5 - moment[None, :]/rn[:, None]**3)
    return total, "Dipole fallback for predicted shim cuboids (approximate; not for final validation)"
