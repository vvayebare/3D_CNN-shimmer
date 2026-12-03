"""CSV and text report helpers."""

from __future__ import annotations

import pandas as pd

from .metrics import calculate_metrics


def build_comparison_table(before, after) -> pd.DataFrame:
    a, b = calculate_metrics(before), calculate_metrics(after)
    labels = [
        ("Mean B0", "mean_B0_mT", "mT"),
        ("Proton Larmor frequency", "larmor_MHz", "MHz"),
        ("Peak-to-peak homogeneity", "peak_to_peak_ppm", "ppm"),
        ("RMS homogeneity", "rms_ppm", "ppm"),
        ("Standard deviation", "std_mT", "mT"),
    ]
    rows = []
    for label, key, unit in labels:
        rows.append({"Metric": label, "Before": a[key], "Predicted after": b[key], "Unit": unit})
    return pd.DataFrame(rows)


def build_validation_notes(solver_name: str, field_source: str, result_message: str) -> str:
    return "\n".join([
        "SHIMMING RUN — ENGINEERING REVIEW REQUIRED",
        f"Field source: {field_source}",
        f"Forward solver: {solver_name}",
        f"Optimiser: {result_message}",
        "Predicted shim strengths are numerical recommendations, not an installation drawing.",
        "Confirm magnet grade, dimensions, polarity, retention, clearances, forces, patient safety and thermal/mechanical constraints before fabrication.",
        "A scalar-only B0 map assumes a constant field direction; vector Bx/By/Bz measurements are preferred.",
    ])
