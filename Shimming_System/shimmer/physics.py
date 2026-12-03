"""Magnetic-field calculation using Magpylib 5.x, with a dipole fallback.

The fallback keeps the project testable before Magpylib is installed. It is a
far-field approximation and must not be used for final scanner validation.
"""

from __future__ import annotations

from dataclasses import asdict
import math

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation

from .config import GridConfig, HalbachConfig

MU0 = 4.0 * math.pi * 1e-7
try:
    import magpylib as magpy
except ImportError:  # pragma: no cover - depends on user's environment
    magpy = None


def magpylib_available() -> bool:
    return magpy is not None


def make_observation_grid(config: GridConfig = GridConfig()) -> np.ndarray:
    x = np.linspace(-config.x_half_width_m, config.x_half_width_m, config.nx)
    y = np.linspace(-config.y_half_width_m, config.y_half_width_m, config.ny)
    z = np.linspace(-config.z_half_length_m, config.z_half_length_m, config.nz)
    xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")
    return np.column_stack((xx.ravel(), yy.ravel(), zz.ravel()))


def build_halbach_geometry(config: HalbachConfig = HalbachConfig()) -> pd.DataFrame:
    """Create a p=1 cylindrical Halbach array: azimuthal and axial block rows.

    Local magnet x is radial, local y tangential, and local z is scanner-axis.
    A p=1 dipole Halbach uses global magnetisation angle 2*phi + phase.
    """
    rng = np.random.default_rng(config.seed)
    phase = np.deg2rad(config.phase_deg)
    z_centres = (np.arange(config.axial_rows) - (config.axial_rows - 1) / 2) * config.axial_length_m
    rows = []
    for iz, z0 in enumerate(z_centres):
        for ia in range(config.magnets_around):
            phi = 2 * np.pi * ia / config.magnets_around
            radius = config.radius_m + rng.normal(0, config.position_sigma_m)
            x = radius * np.cos(phi) + rng.normal(0, config.position_sigma_m)
            y = radius * np.sin(phi) + rng.normal(0, config.position_sigma_m)
            z = z0 + rng.normal(0, config.position_sigma_m)
            strength = config.polarization_T * (1 + rng.normal(0, config.strength_sigma))
            # Global polarisation angle is 2*phi + phase; convert into local coordinates.
            local_angle = phi + phase
            rows.append({
                "magnet_id": f"M{iz + 1:02d}_{ia + 1:02d}",
                "x_m": x, "y_m": y, "z_m": z,
                "dx_m": config.radial_depth_m,
                "dy_m": config.tangential_width_m,
                "dz_m": config.axial_length_m,
                "rot_z_deg": np.rad2deg(phi),
                "Jx_local_T": strength * np.cos(local_angle),
                "Jy_local_T": strength * np.sin(local_angle),
                "Jz_local_T": 0.0,
            })
    return pd.DataFrame(rows)


def _dipole_field(points_m: np.ndarray, positions_m: np.ndarray, moments_Am2: np.ndarray) -> np.ndarray:
    """Vectorised dipole approximation; output shape (n_points, 3)."""
    points = np.asarray(points_m, dtype=float)
    r = points[None, :, :] - positions_m[:, None, :]
    r2 = np.sum(r * r, axis=2)
    if np.any(r2 < 1e-18):
        raise ValueError("An observation point coincides with a dipole source.")
    rnorm = np.sqrt(r2)
    mdotr = np.sum(moments_Am2[:, None, :] * r, axis=2)
    term = 3 * r * mdotr[:, :, None] / (rnorm[:, :, None] ** 5)
    term -= moments_Am2[:, None, :] / (rnorm[:, :, None] ** 3)
    fields = (MU0 / (4 * np.pi)) * term
    return np.sum(fields, axis=0)


def _geometry_to_magpylib_sources(geometry: pd.DataFrame):
    if magpy is None:
        raise RuntimeError("Magpylib is not installed. Install the project requirements first.")
    sources = []
    for row in geometry.itertuples(index=False):
        rot = Rotation.from_euler("z", float(row.rot_z_deg), degrees=True)
        source = magpy.magnet.Cuboid(
            position=(float(row.x_m), float(row.y_m), float(row.z_m)),
            orientation=rot,
            dimension=(float(row.dx_m), float(row.dy_m), float(row.dz_m)),
            polarization=(float(row.Jx_local_T), float(row.Jy_local_T), float(row.Jz_local_T)),
        )
        sources.append(source)
    return sources


def calculate_geometry_field(geometry: pd.DataFrame, points_m: np.ndarray, prefer_magpylib: bool = True) -> tuple[np.ndarray, str]:
    """Calculate field from cuboid geometry. Magpylib is the preferred solver."""
    points = np.asarray(points_m, dtype=float)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_m must have shape (n, 3).")
    if prefer_magpylib and magpy is not None:
        sources = _geometry_to_magpylib_sources(geometry)
        field = np.asarray(magpy.getB(sources, points, sumup=True), dtype=float).reshape(-1, 3)
        return field, "Magpylib exact cuboid solution"

    positions = geometry[["x_m", "y_m", "z_m"]].to_numpy(float)
    moments = []
    for row in geometry.itertuples(index=False):
        rot = Rotation.from_euler("z", float(row.rot_z_deg), degrees=True)
        local_j = np.array([row.Jx_local_T, row.Jy_local_T, row.Jz_local_T], dtype=float)
        global_j = rot.apply(local_j)
        volume = float(row.dx_m * row.dy_m * row.dz_m)
        moments.append(global_j * volume / MU0)
    field = _dipole_field(points, positions, np.asarray(moments))
    return field, "Dipole fallback approximation (not suitable for final validation)"


def generate_demo_field_map(config: HalbachConfig = HalbachConfig(), grid: GridConfig = GridConfig()):
    geometry = build_halbach_geometry(config)
    points = make_observation_grid(grid)
    field, solver_name = calculate_geometry_field(geometry, points)
    frame = pd.DataFrame({
        "x_m": points[:, 0], "y_m": points[:, 1], "z_m": points[:, 2],
        "Bx_T": field[:, 0], "By_T": field[:, 1], "Bz_T": field[:, 2],
        "Bmag_T": np.linalg.norm(field, axis=1),
    })
    return geometry, points, field, frame, solver_name
