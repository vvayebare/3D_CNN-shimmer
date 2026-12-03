"""Create a simple millimetre-scale OpenSCAD visualisation from tray JSON + magnet CSV.

The generated model is an envelope/placement visualisation only; it is not a
release drawing and has no retention, fasteners, structural analysis or tolerances.
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import pandas as pd
from scipy.spatial.transform import Rotation


def main() -> None:
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tray",type=Path,required=True,help="Tray JSON from direct-design evaluation")
    ap.add_argument("--magnets",type=Path,required=True,help="Magnet CSV from direct-design evaluation")
    ap.add_argument("--output",type=Path,default=Path("shim_design_visualisation.scad"))
    args=ap.parse_args()
    tray=json.loads(args.tray.read_text(encoding="utf-8"))
    magnets=pd.read_csv(args.magnets)
    active=magnets[magnets["active"]]
    mm=1000.0
    ri=float(tray["inner_radius_m"])*mm; ro=float(tray["outer_radius_m"])*mm
    z=float(tray["z_half_length_m"])*mm
    lines=["// Generated visualisation only — not a fabrication drawing.",
      "$fn = 160;",f"tray_inner = {ri:.6f};",f"tray_outer = {ro:.6f};",
      f"tray_half_length = {z:.6f};", "",
      "// Hollow cylindrical tray envelope (all dimensions in mm)", "color([0.72,0.75,0.80,0.35]) difference() {",
      "  cylinder(h=2*tray_half_length, r=tray_outer, center=true);",
      "  cylinder(h=2*tray_half_length+0.2, r=tray_inner, center=true);", "}", "",
      "// Predicted active shim cuboids (coloured by polarity)"]
    for row in active.itertuples(index=False):
        euler=Rotation.from_quat([row.qx,row.qy,row.qz,row.qw]).as_euler("xyz",degrees=True)
        color="[0.85,0.25,0.20]" if row.polarisation_local_z_T >= 0 else "[0.20,0.40,0.85]"
        lines += [f"color({color}) translate([{row.x_m*mm:.6f},{row.y_m*mm:.6f},{row.z_m*mm:.6f}])",
          f"  rotate([{euler[0]:.6f},{euler[1]:.6f},{euler[2]:.6f}])",
          f"    cube([{row.dx_m*mm:.6f},{row.dy_m*mm:.6f},{row.dz_m*mm:.6f}], center=true);"]
    lines += ["", "// CAD release still requires pocket/retention design, tolerances, fasteners,",
      "// material choice, magnetic-force analysis and engineering approval."]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text("\n".join(lines)+"\n",encoding="utf-8")
    print(f"Wrote {args.output} with {len(active)} active magnets.")

if __name__=="__main__": main()
