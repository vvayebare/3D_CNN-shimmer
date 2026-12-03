"""Decode, physically screen and evaluate direct CNN shim designs."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from shimmer.direct_cnn import DirectShimDesignCNN3D
from shimmer.design import DesignBounds, decode_design, validate_design, calculate_design_shim_field
from shimmer.metrics import calculate_metrics


def main() -> None:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dataset",type=Path,default=ROOT/"cnn"/"direct_design_dataset.npz")
    ap.add_argument("--checkpoint",type=Path,default=ROOT/"cnn"/"direct_design_artifacts"/"direct_shim_design_cnn.pt")
    ap.add_argument("--output-dir",type=Path,default=ROOT/"cnn"/"direct_design_evaluation")
    ap.add_argument("--allow-dipole-fallback",action="store_true",help="Software smoke-test only; not physical validation.")
    ap.add_argument("--max-cases",type=int,default=0)
    args=ap.parse_args()
    with np.load(args.dataset,allow_pickle=False) as d:
        X=d["X"].astype(np.float32); C=d["conditions"].astype(np.float32)
        fields=d["base_fields_T"].astype(np.float64); points=d["grid_points_m"].astype(float)
        grid_shape=tuple(int(x) for x in d["grid_shape"])
    ckpt=torch.load(args.checkpoint,map_location="cpu",weights_only=False)
    model=DirectShimDesignCNN3D(ckpt["n_slots"],ckpt["condition_dim"],ckpt["in_channels"])
    model.load_state_dict(ckpt["model_state_dict"]); model.eval()
    n=len(X) if args.max_cases<=0 else min(len(X),args.max_cases)
    bounds=DesignBounds(tray_inner_radius_m=(0.112,0.130),tray_wall_thickness_m=(0.018,0.026),
        tray_z_half_length_m=(0.160,0.215),position_limit_m=0.23,
        magnet_dimension_m=(0.006,0.020),max_polarisation_T=1.20,
        angular_positions=16,axial_positions=6)
    records=[]; args.output_dir.mkdir(parents=True,exist_ok=True)
    for i in range(n):
        with torch.no_grad():
            p=model(torch.from_numpy(X[i:i+1]),torch.from_numpy(C[i:i+1]))
        m=np.zeros((bounds.n_slots,12),dtype=float)
        m[:,0]=p["occupancy_logits"][0].numpy(); m[:,1:4]=p["position"][0].numpy()
        m[:,4:7]=p["dimensions"][0].numpy(); m[:,7:11]=p["orientation_quaternion"][0].numpy()
        m[:,11]=p["polarisation"][0].numpy()
        aidx=int(torch.argmax(p["angular_count_logits"][0]).item())
        zidx=int(torch.argmax(p["axial_count_logits"][0]).item())
        tray,magnets=decode_design(p["tray"][0].numpy(),m,bounds,
            angular_positions=bounds.angular_count_options[aidx],axial_positions=bounds.axial_count_options[zidx])
        issues=validate_design(tray,magnets,bounds)
        active=magnets[magnets["active"]]
        rec={"case":i,"active_magnets":len(active),"design_valid":not issues,
             "validation_issues":" | ".join(issues),"baseline_rms_ppm":calculate_metrics(fields[i])["rms_ppm"],
             "baseline_peak_to_peak_ppm":calculate_metrics(fields[i])["peak_to_peak_ppm"],
             "tray_inner_radius_m":tray["inner_radius_m"],"tray_outer_radius_m":tray["outer_radius_m"],
             "tray_z_half_length_m":tray["z_half_length_m"]}
        if not issues:
            try:
                shim_field,solver=calculate_design_shim_field(magnets,points,allow_dipole_fallback=args.allow_dipole_fallback)
                after=calculate_metrics(fields[i]+shim_field)
                before=calculate_metrics(fields[i])
                rec.update({"solver":solver,"after_rms_ppm":after["rms_ppm"],
                    "after_peak_to_peak_ppm":after["peak_to_peak_ppm"],
                    "rms_improvement_percent":100*(before["rms_ppm"]-after["rms_ppm"])/max(before["rms_ppm"],1e-12),
                    "peak_to_peak_improvement_percent":100*(before["peak_to_peak_ppm"]-after["peak_to_peak_ppm"])/max(before["peak_to_peak_ppm"],1e-12)})
            except RuntimeError as exc:
                rec["solver_note"]=str(exc)
        prefix=args.output_dir/f"case_{i:04d}"
        magnets.to_csv(prefix.with_name(prefix.name+"_magnets.csv"),index=False)
        (prefix.with_name(prefix.name+"_tray.json")).write_text(json.dumps(tray,indent=2),encoding="utf-8")
        records.append(rec)
    report=pd.DataFrame(records)
    report.to_csv(args.output_dir/"metrics.csv",index=False)
    summary={"cases":n,"design_valid_count":int(report["design_valid"].sum()),
        "note":"Any dipole result is software-only. Final evaluation requires Magpylib cuboids and then measured scanner maps."}
    for col in ["rms_improvement_percent","peak_to_peak_improvement_percent"]:
        if col in report:
            vals=report[col].dropna()
            if len(vals): summary[col]={"mean":float(vals.mean()),"median":float(vals.median()),"min":float(vals.min()),"max":float(vals.max())}
    (args.output_dir/"summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))

if __name__=="__main__": main()
