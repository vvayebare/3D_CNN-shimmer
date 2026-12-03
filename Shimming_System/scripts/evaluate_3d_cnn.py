"""Evaluate CNN teacher imitation and resulting predicted field uniformity."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shimmer.cnn_model import ShimCNN3D
from shimmer.config import ShimConfig
from shimmer.metrics import calculate_metrics
from shimmer.shimming import calculate_shim_basis


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "cnn" / "synthetic_shimming_dataset.npz")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "cnn" / "artifacts" / "shim_cnn3d_best.pt")
    parser.add_argument("--seed", type=int, default=42, help="Must match the training split seed.")
    args = parser.parse_args()
    if not args.dataset.exists() or not args.checkpoint.exists():
        parser.error("Dataset or checkpoint missing. Generate the dataset and train the CNN first.")

    with np.load(args.dataset, allow_pickle=False) as data:
        X, y = data["X"].astype(np.float32), data["y"].astype(np.float32)
        fields = data["fields_T"].astype(np.float64)
        points = data["grid_points_m"].astype(np.float64)
        solver_name = str(data["solver_name"].item())
    # Reproduce train_3d_cnn.py's random split and evaluate only held-out cases.
    order = np.random.default_rng(args.seed).permutation(len(X))
    n_val = max(1, int(round(0.2 * len(X))))
    val_idx = order[:n_val]
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = ShimCNN3D(n_shims=ckpt["n_shims"], in_channels=ckpt["in_channels"])
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    with torch.no_grad():
        pred_norm = model(torch.from_numpy(X[val_idx])).numpy()

    # Recreate the same fixed candidate basis used by the teacher.
    cfg = ShimConfig(max_polarization_T=float(ckpt["max_polarization_T"]))
    from shimmer.shimming import create_shim_candidates
    candidates = create_shim_candidates(cfg)
    basis, basis_solver = calculate_shim_basis(points, candidates, prefer_magpylib=("Magpylib" in solver_name))
    pred_coeffs = pred_norm * cfg.max_polarization_T
    teacher_coeffs = y * cfg.max_polarization_T

    rows = []
    for local_i, i in enumerate(val_idx):
        base_metric = calculate_metrics(fields[i])
        cnn_field = fields[i] + np.einsum("m,mnk->nk", pred_coeffs[local_i], basis)
        teacher_field = fields[i] + np.einsum("m,mnk->nk", teacher_coeffs[i], basis)
        cnn_metric = calculate_metrics(cnn_field)
        teacher_metric = calculate_metrics(teacher_field)
        rows.append({
            "sample": i,
            "coefficient_MAE_mT": float(np.mean(np.abs(pred_coeffs[local_i] - teacher_coeffs[i])) * 1e3),
            "before_RMS_ppm": base_metric["rms_ppm"],
            "CNN_predicted_RMS_ppm": cnn_metric["rms_ppm"],
            "teacher_RMS_ppm": teacher_metric["rms_ppm"],
            "CNN_improved_RMS": bool(cnn_metric["rms_ppm"] < base_metric["rms_ppm"]),
        })

    import pandas as pd
    out = pd.DataFrame(rows)
    out_path = ROOT / "cnn" / "artifacts" / "cnn_evaluation.csv"
    out.to_csv(out_path, index=False)
    print(f"Held-out validation cases: {len(val_idx)} / {len(X)}")
    print(f"Forward solver: {solver_name}")
    print(f"Shim basis solver: {basis_solver}")
    print(f"Mean coefficient MAE: {out['coefficient_MAE_mT'].mean():.3f} mT")
    print(f"Mean RMS before: {out['before_RMS_ppm'].mean():.1f} ppm")
    print(f"Mean CNN-predicted RMS: {out['CNN_predicted_RMS_ppm'].mean():.1f} ppm")
    print(f"Mean teacher RMS: {out['teacher_RMS_ppm'].mean():.1f} ppm")
    print(f"CNN improved RMS on {out['CNN_improved_RMS'].mean() * 100:.1f}% of generated cases")
    print(f"Saved: {out_path}")
    print("CAUTION: Evaluation uses synthetic cases and the same approximate/selected solver as dataset generation.")


if __name__ == "__main__":
    main()
