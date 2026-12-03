"""Field-map and magnet-geometry CSV input/output."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd


@dataclass
class FieldMap:
    points_m: np.ndarray
    field_T: np.ndarray
    frame: pd.DataFrame
    field_source: str
    notes: list[str]

    @property
    def magnitude_T(self) -> np.ndarray:
        return np.linalg.norm(self.field_T, axis=1)


def _normalise_columns(columns) -> dict[str, str]:
    out = {}
    for original in columns:
        key = re.sub(r"[^a-z0-9]+", "", str(original).strip().lower())
        out[key] = original
    return out


def _find_col(mapping: dict[str, str], names: list[str]) -> str | None:
    for name in names:
        if name in mapping:
            return mapping[name]
    return None


def parse_field_map_csv(
    source,
    coordinate_unit: str = "m",
    field_unit: str = "T",
    scalar_b0_axis: str = "x",
) -> FieldMap:
    """Parse xyz + Bxyz or xyz + scalar B0 data into SI units.

    Supported coordinates: x/y/z, x_m/y_m/z_m, x_mm/y_mm/z_mm.
    Supported field columns: Bx/By/Bz, Bx_T/By_T/Bz_T, or Bmag/B0/field.
    Units are selected in the dashboard and converted to metres and tesla.
    """
    if isinstance(source, pd.DataFrame):
        df = source.copy()
    else:
        df = pd.read_csv(source)

    if df.empty:
        raise ValueError("The CSV contains no data rows.")

    cols = _normalise_columns(df.columns)
    xcol = _find_col(cols, ["x", "xm", "xmm", "xcoordinate"])
    ycol = _find_col(cols, ["y", "ym", "ymm", "ycoordinate"])
    zcol = _find_col(cols, ["z", "zm", "zmm", "zcoordinate"])
    if not all([xcol, ycol, zcol]):
        raise ValueError("CSV must contain x, y and z coordinate columns (for example x_m, y_m, z_m).")

    coordinate_factors = {"m": 1.0, "mm": 1e-3, "cm": 1e-2}
    field_factors = {"T": 1.0, "mT": 1e-3, "uT": 1e-6, "µT": 1e-6}
    if coordinate_unit not in coordinate_factors:
        raise ValueError("Coordinate unit must be m, cm or mm.")
    if field_unit not in field_factors:
        raise ValueError("Field unit must be T, mT or uT.")

    coords = df[[xcol, ycol, zcol]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
    coords *= coordinate_factors[coordinate_unit]
    if not np.isfinite(coords).all():
        raise ValueError("Coordinate columns contain missing or non-numeric values.")

    bx = _find_col(cols, ["bx", "bxt", "bxmt", "bmut"])
    by = _find_col(cols, ["by", "byt", "bymt", "byut"])
    bz = _find_col(cols, ["bz", "bzt", "bzmt", "bzut"])
    notes: list[str] = []
    if all([bx, by, bz]):
        field = df[[bx, by, bz]].apply(pd.to_numeric, errors="coerce").to_numpy(float)
        field *= field_factors[field_unit]
        source_name = "vector B-field (Bx, By, Bz)"
    else:
        bmag = _find_col(cols, ["bmag", "b0", "field", "magnitude", "bmagmt", "b0mt", "bmagut"])
        if bmag is None:
            raise ValueError("CSV must contain Bx, By, Bz columns or one scalar field column such as Bmag or B0.")
        magnitude = pd.to_numeric(df[bmag], errors="coerce").to_numpy(float) * field_factors[field_unit]
        if not np.isfinite(magnitude).all():
            raise ValueError("Field column contains missing or non-numeric values.")
        axis_vectors = {
            "x": (1, 0, 0), "-x": (-1, 0, 0),
            "y": (0, 1, 0), "-y": (0, -1, 0),
            "z": (0, 0, 1), "-z": (0, 0, -1),
        }
        if scalar_b0_axis not in axis_vectors:
            raise ValueError("Scalar B0 axis must be x, -x, y, -y, z or -z.")
        field = magnitude[:, None] * np.asarray(axis_vectors[scalar_b0_axis], dtype=float)[None, :]
        source_name = f"scalar field magnitude (assumed +{scalar_b0_axis.upper()} direction)"
        notes.append("Scalar B0 data do not contain field direction. A constant direction was assumed for first-order shim optimisation.")

    if not np.isfinite(field).all():
        raise ValueError("Field columns contain missing or non-numeric values.")
    if len(coords) < 8:
        raise ValueError("At least 8 field-map points are required for optimisation.")
    if np.any(np.linalg.norm(field, axis=1) <= 0):
        raise ValueError("Field magnitude must be positive at every point.")

    out = pd.DataFrame({
        "x_m": coords[:, 0], "y_m": coords[:, 1], "z_m": coords[:, 2],
        "Bx_T": field[:, 0], "By_T": field[:, 1], "Bz_T": field[:, 2],
        "Bmag_T": np.linalg.norm(field, axis=1),
    })
    return FieldMap(coords, field, out, source_name, notes)


def parse_magnet_geometry_csv(source) -> pd.DataFrame:
    """Validate a cuboid magnet list expressed in SI units."""
    df = pd.read_csv(source) if not isinstance(source, pd.DataFrame) else source.copy()
    required = ["x_m", "y_m", "z_m", "dx_m", "dy_m", "dz_m", "rot_z_deg", "Jx_local_T", "Jy_local_T", "Jz_local_T"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError("Magnet geometry CSV is missing: " + ", ".join(missing))
    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if not np.isfinite(df[required].to_numpy(float)).all():
        raise ValueError("Magnet geometry contains non-numeric or missing values.")
    if (df[["dx_m", "dy_m", "dz_m"]] <= 0).any().any():
        raise ValueError("All magnet dimensions must be positive.")
    if (np.linalg.norm(df[["Jx_local_T", "Jy_local_T", "Jz_local_T"]].to_numpy(float), axis=1) <= 0).any():
        raise ValueError("Each magnet must have a non-zero local polarization vector.")
    return df


def save_field_map(field_map: FieldMap, path: str | Path) -> None:
    field_map.frame.to_csv(path, index=False)
