# Magnetic Shimming Workbench

**Version 0.4.0 — redesigned engineering workbench UI + physics baseline + direct-design 3D-CNN research pipeline**

A local Streamlit application and Python research pipeline for magnetic-field simulation, field-map inspection, permanent-magnet shim-tray design and neural-network experiments. The 0.4.0 release introduces a dark engineering-workstation interface with dedicated workspaces for overview, field exploration, scanner geometry, shim optimisation, data exports and CNN research.

## What the system does

### Physics baseline and dashboard

- Builds an illustrative 192-block cylindrical Halbach scanner and calculates a field over a 5 × 5 × 37 (925-point) ROI grid.
- Imports vector field maps (`Bx`, `By`, `Bz`) or scalar B0 maps (`Bmag` / `B0`). Vector maps are preferred.
- Calculates mean B0, proton Larmor frequency, RMS homogeneity and peak-to-peak homogeneity.
- Runs a bounded least-squares optimiser for a fixed set of trial shim cuboids and re-evaluates the complete vector field.
- Exports field maps, candidate shim lists and validation notes.

### Direct-design 3D-CNN pipeline — the supervisor's intended task

The new `DirectShimDesignCNN3D` does **not** merely predict coefficients for fixed slots. Its multi-head output is designed to predict:

- shim-tray inner radius, wall thickness and axial half-length;
- tray layout: angular pocket count (8, 10, 12 or 16) and axial rows (3, 4, 5 or 6);
- occupancy of up to 96 potential magnet pockets;
- each active magnet's XYZ centre position;
- individual cuboid dimensions;
- magnet orientation as a quaternion;
- signed local magnetic polarisation in tesla (sign carries polarity).

The input is a 7-channel field volume (normalised Bx, By, Bz, B-magnitude deviation and x/y/z coordinates) plus a 12-value conditioning vector describing the ROI and allowed scanner / tray design envelope.

A physics-based teacher searches five provisional tray templates for each generated field map. It evaluates both RMS and peak-to-peak improvement and creates labels for the complete design. The trainer holds an entire disturbance family out of training. The evaluator decodes the design, screens geometric constraints and, when Magpylib is installed, re-evaluates the predicted magnets using the finite-cuboid solver.

## Critical status and engineering boundary

**The direct-design network architecture and software pipeline are implemented and have passed software smoke tests. The direct-design CNN is not yet meaningfully trained or physically validated.** A 20-case smoke dataset was generated successfully to test label creation; that is far too small to establish performance.

The earlier CNN checkpoint under `cnn/artifacts/` is a separate legacy experiment that predicts polarisation coefficients for 60 fixed shim slots. It does not meet the supervisor's direct tray-and-magnet output requirement. Do not present its metrics as results for the new direct-design model.

The development environment used for these smoke tests did not have Magpylib installed. Where indicated, the dipole fallback is an approximate far-field model, useful only to exercise the software path. It is not valid for engineering sign-off. The finite-cuboid Magpylib model is the preferred forward solver, but its results must still be compared with measured scanner maps because real scanner structures, material variation and assembly effects may not be represented.

The 192-magnet demo geometry, tray templates, dimensions, magnetisation assumptions and tolerance distributions are placeholders until replaced with actual laboratory CAD, magnet catalogue and measurements. A scalar-only B0 map does not contain vector direction; it is insufficient for a fully grounded vector-field inverse design without an explicit assumption.

The dashboard currently exposes the physics-based optimiser. Direct-CNN data generation, training and evaluation are run from the included scripts; direct-CNN dashboard inference has not yet been integrated.

## Dashboard interface

The 0.4.0 workbench is organised into six workspaces: **Overview**, **Field explorer**, **Scanner geometry**, **Shim design**, **Data & reports**, and **CNN research**. The sidebar controls the input source and candidate shim constraints. The interface uses a navy engineering canvas, restrained blue interaction accents and orange caution states. Plotly figures are interactive and can be rotated, zoomed and inspected.

The dashboard deliberately distinguishes measured data, Magpylib finite-cuboid simulation and dipole fallback output. A direct-design CNN checkpoint is not assumed to exist, and the old fixed-slot checkpoint is labelled as a separate legacy experiment.

## Windows installation

1. Install Python 3.10 or newer from [python.org](https://www.python.org/downloads/windows/). Enable **Add Python to PATH**.
2. Extract the complete project folder to a writable location, e.g. `C:\Engineering\Shimming_System`.
3. Connect to the internet and double-click `setup_windows.bat`.
4. Double-click `run_dashboard.bat` to open the workbench at `http://localhost:8501`.
5. Double-click `run_tests.bat` to re-run the automated tests.

The base setup installs Magpylib 5.x, Streamlit, SciPy, NumPy, pandas and test dependencies. PyTorch is optional and installed separately:

```bat
.venv\Scripts\python.exe -m pip install -r requirements-cnn.txt
```

Magpylib 5.x uses SI units for magnet position/dimensions (m), B field (T) and cuboid polarisation (T). The project currently pins the 5.x API range; do not remove the `<6` upper bound without testing the migration.

## Build and train the direct-design CNN

After the base installation and PyTorch installation:

```bat
.venv\Scripts\python.exe scripts\generate_direct_design_dataset.py --samples 120
.venv\Scripts\python.exe scripts\train_direct_design_cnn.py --epochs 100
.venv\Scripts\python.exe scripts\evaluate_direct_design_cnn.py
```

Or double-click `run_direct_design_pipeline.bat`.

Artifacts are written under `cnn/direct_design_artifacts/` and `cnn/direct_design_evaluation/`. The evaluator exports a tray JSON and a magnet CSV for each case. An OpenSCAD placement visualisation can be generated from one evaluated case:

```bat
.venv\Scripts\python.exe scripts\export_design_scad.py --tray cnn\direct_design_evaluation\case_0000_tray.json --magnets cnn\direct_design_evaluation\case_0000_magnets.csv --output cnn\direct_design_evaluation\case_0000.scad
```

The SCAD file is a visualisation only, not a fabrication drawing. It does not design magnet pockets, retainers, fasteners or structural features.

For an explicit software-only fallback evaluation when Magpylib is not installed, add `--allow-dipole-fallback` to the evaluator. Never use such results as evidence of physical field accuracy.

## How the synthetic data are intended to be justified

Synthetic data are only credible when the simulation inputs are grounded in the real scanner. The lab must supply magnet coordinates, dimensions, orientations, material properties, bore/ROI geometry, available shim magnet stock and tray constraints. Perturbation distributions must be derived from supplier tolerances, measured magnet variation and repeatable assembly/measurement uncertainty—not invented for convenience.

The current training labels come from a bounded numerical optimiser that searches a small library of tray templates. The CNN is therefore a teacher-student model: it learns a fast approximation to the numerical design search. The teacher's designs are not independently proven ground truth. The forward field model, teacher optimiser and CNN must all be evaluated separately.

## Required success criteria

For each field map, calculate the two homogeneity changes using the same ROI, acquisition protocol and ppm convention:

`RMS improvement (%) = (RMS_before - RMS_after) / RMS_before × 100`

`Peak-to-peak improvement (%) = (PP_before - PP_after) / PP_before × 100`

A positive improvement is required for **both** RMS and peak-to-peak on held-out simulation cases and later on the physical scanner. Report case-by-case distributions, worst cases and invalid-design rate; do not report only a favourable example. Peak-to-peak is sensitive to outliers, so define and keep the ROI and processing method consistent.

## Project layout

```text
Shimming_System/
├── app.py
├── README.md
├── ARCHITECTURE.md
├── SUPERVISOR_MEETING_BRIEF.md
├── setup_windows.bat
├── run_dashboard.bat
├── run_tests.bat
├── run_direct_design_pipeline.bat
├── shimmer/
│   ├── physics.py
│   ├── shimming.py
│   ├── metrics.py
│   ├── direct_cnn.py
│   ├── design.py
│   └── cnn_model.py                 # legacy coefficient CNN
├── scripts/
│   ├── generate_direct_design_dataset.py
│   ├── train_direct_design_cnn.py
│   ├── evaluate_direct_design_cnn.py
│   └── export_design_scad.py
├── cnn/
│   ├── direct-design model and dataset artifacts (generated by scripts)
│   └── artifacts/                   # legacy coefficient CNN only
├── data/
└── tests/
```

## Key references

- AAPM Task Group Report 325 (2024), *MRI static magnetic field homogeneity measurement and evaluation procedures*: https://doi.org/10.1002/mp.17351
- Magpylib 5.2, *Units and Types*: https://magpylib.readthedocs.io/en/5.2.0/_pages/user_guide/docs/docs_units_types.html
- Magpylib, *Cuboid magnet*: https://magpylib.readthedocs.io/en/5.2.2/_autogen/magpylib.magnet.html
- SciPy optimisation documentation: https://docs.scipy.org/doc/scipy/reference/optimize.html

## Next engineering gates

1. Replace illustrative Halbach geometry with the actual scanner magnet list and coordinate convention.
2. Confirm usable shim-tray envelope, tray material/retention concept, and magnet catalogue.
3. Install/run Magpylib and compare its cuboid field predictions with an independent solver or measured map.
4. Calibrate the synthetic tolerance distributions against laboratory evidence.
5. Expand the dataset over independent geometries and disturbance families; retain untouched held-out tests.
6. Validate CNN-generated designs using both RMS and peak-to-peak homogeneity and strict geometric checks.
7. Perform a reviewed, repeatable physical scanner test before claiming real-world viability.
