"""Train the 3D-CNN surrogate on generated synthetic teacher data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shimmer.cnn_model import ShimCNN3D


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=ROOT / "cnn" / "synthetic_shimming_dataset.npz")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "cnn" / "artifacts")
    args = parser.parse_args()
    if not args.dataset.exists():
        parser.error(f"Dataset not found: {args.dataset}. Run scripts/generate_cnn_dataset.py first.")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))

    with np.load(args.dataset, allow_pickle=False) as data:
        X = data["X"].astype(np.float32)
        y = data["y"].astype(np.float32)
        grid_shape = tuple(int(v) for v in data["grid_shape"])
        max_polarization_T = float(data["max_polarization_T"])
        solver_name = str(data["solver_name"].item())
    if X.ndim != 5 or y.ndim != 2 or len(X) != len(y):
        raise ValueError("Dataset must contain X [N,C,nx,ny,nz] and y [N,n_shims].")
    if len(X) < 20:
        raise ValueError("At least 20 samples are required for a train/validation split.")

    order = np.random.default_rng(args.seed).permutation(len(X))
    n_val = max(1, int(round(0.2 * len(X))))
    val_idx, train_idx = order[:n_val], order[n_val:]
    x_t = torch.from_numpy(X)
    y_t = torch.from_numpy(y)
    train_ds = TensorDataset(x_t[train_idx], y_t[train_idx])
    val_ds = TensorDataset(x_t[val_idx], y_t[val_idx])
    loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ShimCNN3D(n_shims=y.shape[1], in_channels=X.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    best_epoch = 0
    wait = 0
    history: list[dict[str, float]] = []
    best_path = args.output_dir / "shim_cnn3d_best.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(float(loss.detach().cpu()))

        model.eval()
        with torch.no_grad():
            xv = x_t[val_idx].to(device)
            yv = y_t[val_idx].to(device)
            val_pred = model(xv)
            val_loss = float(loss_fn(val_pred, yv).cpu())
            val_mae_norm = float(torch.mean(torch.abs(val_pred - yv)).cpu())
        row = {"epoch": float(epoch), "train_loss": float(np.mean(train_losses)), "val_loss": val_loss, "val_mae_normalised": val_mae_norm}
        history.append(row)
        print(f"Epoch {epoch:03d}/{args.epochs} | train={row['train_loss']:.6f} | val={val_loss:.6f} | val_MAE={val_mae_norm:.6f}")

        if val_loss < best_val:
            best_val, best_epoch, wait = val_loss, epoch, 0
            torch.save({
                "model_state_dict": model.state_dict(),
                "n_shims": int(y.shape[1]),
                "in_channels": int(X.shape[1]),
                "grid_shape": grid_shape,
                "max_polarization_T": max_polarization_T,
                "solver_name": solver_name,
                "validation_loss": best_val,
                "best_epoch": best_epoch,
                "training_samples": int(len(train_idx)),
                "validation_samples": int(len(val_idx)),
                "label_source": "physics optimiser teacher labels",
                "validated_on_physical_scanner": False,
            }, best_path)
        else:
            wait += 1
            if wait >= args.patience:
                print(f"Early stopping after {args.patience} epochs without validation improvement.")
                break

    history_path = args.output_dir / "training_history.csv"
    import pandas as pd
    pd.DataFrame(history).to_csv(history_path, index=False)
    report = {
        "best_epoch": best_epoch,
        "best_validation_loss": best_val,
        "device": str(device),
        "training_samples": int(len(train_idx)),
        "validation_samples": int(len(val_idx)),
        "solver_name": solver_name,
        "checkpoint": str(best_path),
        "warning": "Synthetic teacher-label proof of concept only; not validated on measured scanner data.",
    }
    (args.output_dir / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
