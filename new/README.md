# Lab9 | Simulation pilot and validation guide

## 1. Pick a starting point

For the simplest start, upload Lab9_train.ipynb to a fresh Google Colab or Kaggle notebook. No dataset upload is necessary. Enable internet for the package installation. A CPU is sufficient. Run all cells in order. Download Lab9_run.zip before the session ends. If the notebook is in the full project, use a separate working directory to avoid replacing files. The notebook uses the Python modules embedded in its cells.

To see the existing trained result without retraining, extract Lab9_pilot.zip. Open a terminal inside the pilot directory containing app.py. The following Windows commands assume Python 3.11 or 3.12. Do not type the Markdown fences.

```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py
```

Use the local address shown in the terminal. Keep the terminal open. Press Ctrl+C to stop. This is a separate local pilot. The hosted H50 prototype and the public repository were not changed. To use a fresh notebook run, extract Lab9_run.zip in a new directory and follow the same commands there.

## 2. Preserve the measured data

The full project includes measured/Lab9_measured_SI.csv and measured/Lab9_G_mm.npz. The CSV uses metres and tesla. The array contains original gauss, millimetres, SI copies and a 13 × 13 × 13 grid with 925 sampled points. Centre 28.122 mT, mean 28.07546 mT, 6 mm diameter, 0.5 mm sampling. The reported field channel has no independently confirmed direction or magnitude reconstruction. Do not convert twice. The experimental data are excluded from this pilot. Their spread differs considerably from the simulations. The earlier H50 app cannot use these scalar readings.

## 3. Understand the learning task

The reference has 338 cubes of 12 mm, nine rings at 25 mm pitch, X bore, +Y ideal field, 105 mm main radius, 80 mm additional end-layer radius, assumed 1.41 T. A transverse dipole pattern is an assumption. It differs from the reported +X field direction. The generator creates independent hypothetical assemblies with 1–5% case-specific standard deviations of fractional block strength and 1–8 arbitrary polarity flips, increasing to 9–16 flips for stress testing. These are artificial errors, not measured tolerances or ageing estimates.

The network uses a centered, scaled 3D field magnitude volume with zero padding outside the sphere. The 96 radial slots have radius 47.5 mm and eight axial levels with twelve positions each. Candidates include the empty tray, single cubes, and a restricted set of two-cube designs in adjacent or mirrored axial levels at matching azimuths. The 673 options do not cover every possible arrangement. This first pilot predicts a ranking for a fixed tray, not tray dimensions. The restriction keeps scoring inexpensive and makes an exhaustive comparison possible. Cube retention and mechanical clearance are not evaluated.

The teacher uses exact simulated vector sums. The score is standard deviation plus 0.2 times range plus 0.1 times absolute mean shift in microtesla. A 26,599-parameter CNN predicts all scores relative to their training-set mean. AdamW trains for 100 epochs with batch size 32. The lowest validation MSE checkpoint is retained. The checked design minimizes the sum of the two relative spreads among the top twelve with improvement in both metrics and absolute mean shift at most 1%. Otherwise the empty tray is used. This exploratory limit is not a scanner specification. The checked method needs a vector baseline. The network itself sees only scalar magnitude.

## 4. Inspect the outputs

- simulation.npz contains B in tesla [640,925,3], xyz in metres, mask, factors, split, slot positions, response A and signed design states. Rows follow NumPy XYZ mask order. Match external maps by coordinates, never source order alone.
- labels.npz contains the target scores and full candidate metrics. model.pt contains the PyTorch checkpoint. Load only trusted checkpoints.
- loss.csv reports validation loss. summary.csv and evaluation.csv show 64 ordinary test and 64 stress cases. Compare cnn_raw, cnn_checked, fixed_shortlist and search_all. The fixed control uses the twelve best training-average scores. The full search checks all 673. Success requires both reductions and the mean limit. No speed advantage has been established.
- The sidebar selects cases 512 to 639. Compare the 3D tray, field slices and metrics. Download the magnet CSV, DSV points, base and shim field for the same case. An empty magnet CSV means no accepted improvement.
- To rerun locally use the virtual environment's Python with simulate.py, labels.py, train.py, evaluate.py and exchange.py, in that order. Run from the folder containing the scripts. Restart the app after replacing weights. Results can vary across platforms.

## 5. Verify the exchange before solving

In the app select 512. Open the app's COMSOL tab and upload case512_shim.csv for the first data check. The difference should round to zero. This checks the file interface only. The bundled checkpoint predicts 333.48 to 264.25 ppm RMS and 1449.39 to 1148.69 ppm peak-to-peak. A retrained model may select a different design.

## 6. Run a separate COMSOL model

1. Use a 3D model with metres, AC/DC > Magnetic Fields, No Currents and a stationary study. Use only the shim blocks in this first solve.
2. For each row in case512_magnets.csv, create a block with its base set to Center. Enter the given XYZ centre and dimensions. Rotate the local geometry around the X direction through its own centre by rotation_X_deg. Do not revolve the centre about the scanner axis.
3. Enclose the blocks in air, retaining the magnet boundaries. Use an appropriate distant or infinite-element exterior. Assign the global remanent vector Jx_T, Jy_T, Jz_T in tesla directly. The sign and rotation are already included. Start with relative recoil permeability 1 for the fixed-source comparison.
4. Mesh the magnets and air. Solve, refine near the blocks, and repeat with a larger exterior to check stability. Record each change in the field metrics. This is a numerical check before introducing actual magnet material effects.
5. Sample the solved shim field at the 925 points in points_m.txt. Export six numeric columns in order x_m,y_m,z_m,Bx_T,By_T,Bz_T. Use mfnc.Bx, mfnc.By, mfnc.Bz if the interface tag is mfnc. Save in metres and tesla with high precision. A headerless file or this exact header is supported. Percent-comment lines are accepted.
6. In the app select the matching case and upload the COMSOL shim-only file. Inspect the vector difference and combined homogeneity. Compare with the analytical result. Do not import the total field as a shim-only solution. Superposition assumes fixed sources and a linear environment. COMSOL was not run in preparing the pilot.

## 7. Move toward real validation

Record the actual probe type and sensing direction relative to the scanner. Establish whether a magnitude was derived. With the lab team, obtain a registered three-component map if feasible, or design and evaluate an explicitly signed single-axis model. Compare centre, spatial slopes and residuals to simulation before using real predictions. If calibration uses the current map, reserve a separate measurement for independent validation. Confirm available magnet grade, count, effects of the RF coil, mechanical retention, and laboratory review before any hardware changes. The downloadable simulations are not assembly instructions.

References

- https://doc.comsol.com/6.3/doc/com.comsol.help.acdc/acdc_ug_magnetic_fields.08.002.html
- https://doc.comsol.com/6.3/doc/com.comsol.help.models.acdc.permanent_magnet/permanent_magnet.html
- https://magpylib.readthedocs.io/en/stable/_pages/user_guide/guide_resources_01_physics.html
