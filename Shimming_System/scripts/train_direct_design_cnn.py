"""Train the direct shim-tray and magnet-geometry 3D-CNN."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from shimmer.direct_cnn import DirectShimDesignCNN3D, direct_design_loss


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset", type=Path, default=ROOT / "cnn" / "direct_design_dataset.npz")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--learning-rate", type=float, default=5e-4)
    ap.add_argument("--output-dir", type=Path, default=ROOT / "cnn" / "direct_design_artifacts")
    ap.add_argument("--seed", type=int, default=20261204)
    args = ap.parse_args()
    if not args.dataset.exists(): ap.error(f"Missing dataset: {args.dataset}. Generate it first.")
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    with np.load(args.dataset, allow_pickle=False) as d:
        X=d["X"].astype(np.float32); C=d["conditions"].astype(np.float32)
        tray=d["tray_y"].astype(np.float32); discrete=d["tray_discrete_y"].astype(np.int64); magnets=d["magnets_y"].astype(np.float32)
        groups=d["group_id"].astype(int)
    if X.ndim != 5 or X.shape[1] != 7 or magnets.ndim != 3 or magnets.shape[2] != 13:
        raise ValueError("Direct design dataset has incompatible tensor shapes.")
    # Strict group holdout: keep the hardest disturbance family entirely out of training.
    val_mask = groups == int(groups.max())
    train_mask = ~val_mask
    if val_mask.sum() < 2 or train_mask.sum() < 10:
        raise ValueError("Need at least 10 training samples and 2 held-out family cases.")
    to_t = lambda a: torch.from_numpy(a)
    train = TensorDataset(to_t(X[train_mask]), to_t(C[train_mask]), to_t(tray[train_mask]), to_t(discrete[train_mask]), to_t(magnets[train_mask]))
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DirectShimDesignCNN3D(n_slots=magnets.shape[1], condition_dim=C.shape[1], in_channels=X.shape[1]).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-4)
    xv, cv, tv, dv, mv = (to_t(a[val_mask]).to(device) for a in (X,C,tray,discrete,magnets))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    best=float("inf"); best_epoch=0; history=[]; patience=15; wait=0
    for epoch in range(1,args.epochs+1):
        model.train(); batch_losses=[]
        for xb,cb,tb,db,mb in loader:
            xb,cb,tb,db,mb=(v.to(device) for v in (xb,cb,tb,db,mb))
            optim.zero_grad(set_to_none=True)
            pred=model(xb,cb); losses=direct_design_loss(pred,tb,db,mb)
            losses["total"].backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); optim.step()
            batch_losses.append(float(losses["total"].detach().cpu()))
        model.eval()
        with torch.no_grad():
            vp=model(xv,cv); vl=direct_design_loss(vp,tv,dv,mv)
            row={"epoch":epoch,"train_loss":float(np.mean(batch_losses)),**{f"val_{k}":float(v.cpu()) for k,v in vl.items()}}
        history.append(row)
        print(f"Epoch {epoch:03d} train={row['train_loss']:.5f} validation={row['val_total']:.5f}")
        if row["val_total"] < best:
            best=row["val_total"]; best_epoch=epoch; wait=0
            torch.save({"model_state_dict":model.state_dict(),"n_slots":magnets.shape[1],
                "condition_dim":C.shape[1],"in_channels":X.shape[1],"best_epoch":epoch,
                "validation_loss":best,"training_samples":int(train_mask.sum()),
                "heldout_samples":int(val_mask.sum()),"heldout_group":int(groups.max()),
                "output_schema":"tray[inner radius, wall thickness, axial half-length, angular count class, axial row class], magnet[valid-mask, occupancy, xyz, dimensions, quaternion, signed polarisation]",
                "physical_validation_complete":False},args.output_dir/"direct_shim_design_cnn.pt")
        else:
            wait+=1
            if wait>=patience: break
    pd.DataFrame(history).to_csv(args.output_dir/"training_history.csv",index=False)
    report={"best_epoch":best_epoch,"best_validation_loss":best,"device":str(device),
        "training_samples":int(train_mask.sum()),"heldout_samples":int(val_mask.sum()),
        "heldout_group":int(groups.max()),"warning":"Synthetic teacher labels only. Evaluate decoded designs with validated physics and measured scanner maps."}
    (args.output_dir/"training_report.json").write_text(json.dumps(report,indent=2),encoding="utf-8")
    print(json.dumps(report,indent=2))

if __name__ == "__main__": main()
