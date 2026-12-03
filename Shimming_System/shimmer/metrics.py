"""Magnetic-field homogeneity metrics."""

from __future__ import annotations

import numpy as np

PROTON_GYROMAGNETIC_RATIO_MHZ_PER_T = 42.57747892


def calculate_metrics(field_T: np.ndarray) -> dict[str, float]:
    vectors = np.asarray(field_T, dtype=float)
    if vectors.ndim != 2 or vectors.shape[1] != 3 or not np.isfinite(vectors).all():
        raise ValueError("field_T must be a finite array with shape (number_of_points, 3).")
    magnitude = np.linalg.norm(vectors, axis=1)
    mean_t = float(np.mean(magnitude))
    if mean_t <= 0:
        raise ValueError("Mean B0 must be positive.")
    deviation = magnitude - mean_t
    return {
        "mean_B0_T": mean_t,
        "mean_B0_mT": mean_t * 1e3,
        "larmor_MHz": mean_t * PROTON_GYROMAGNETIC_RATIO_MHZ_PER_T,
        "peak_to_peak_ppm": float((np.max(magnitude) - np.min(magnitude)) / mean_t * 1e6),
        "rms_ppm": float(np.sqrt(np.mean(deviation ** 2)) / mean_t * 1e6),
        "std_mT": float(np.std(magnitude) * 1e3),
        "min_B0_mT": float(np.min(magnitude) * 1e3),
        "max_B0_mT": float(np.max(magnitude) * 1e3),
        "point_count": int(len(magnitude)),
    }
