# CNN models in this project

There are two separate 3D-CNN tasks. Keep their datasets, checkpoints and claims separate.

## 1. Legacy fixed-slot coefficient surrogate

`shimmer.cnn_model.ShimCNN3D` predicts a scalar polarisation coefficient for each of 60 fixed candidate shim slots. It was trained on 240 synthetic field maps using the numerical optimiser as a teacher. It is a useful code-path experiment, but it does **not** directly predict tray geometry, magnet positions or individual magnet dimensions/orientations. Its reported results must not be used as evidence for the supervisor's direct-design target.

Run its scripts only for legacy comparison:

```bat
.venv\Scripts\python.exe -m pip install -r requirements-cnn.txt
.venv\Scripts\python.exe scripts\generate_cnn_dataset.py --samples 320
.venv\Scripts\python.exe scripts\train_3d_cnn.py --epochs 50
.venv\Scripts\python.exe scripts\evaluate_3d_cnn.py
```

## 2. Direct tray-and-magnet design CNN (current research target)

`shimmer.direct_cnn.DirectShimDesignCNN3D` predicts:

- tray inner radius, wall thickness and axial half-length;
- angular pocket count and axial row count;
- up to 96 pocket occupancy decisions;
- individual magnet centre XYZ, cuboid dimensions, quaternion orientation and signed polarisation.

The 7-channel input contains normalised Bx, By, Bz, B-magnitude deviation and x/y/z coordinates. A 12-value conditioning vector describes the ROI and feasible design envelope.

### Run on Windows

1. Complete `setup_windows.bat`.
2. Install PyTorch if not already present:

   ```bat
   .venv\Scripts\python.exe -m pip install -r requirements-cnn.txt
   ```

3. Generate the synthetic teacher dataset:

   ```bat
   .venv\Scripts\python.exe scripts\generate_direct_design_dataset.py --samples 120
   ```

4. Train the direct model:

   ```bat
   .venv\Scripts\python.exe scripts\train_direct_design_cnn.py --epochs 100
   ```

5. Decode and evaluate predicted designs:

   ```bat
   .venv\Scripts\python.exe scripts\evaluate_direct_design_cnn.py
   ```

6. A per-case tray JSON and magnet CSV are written to `cnn/direct_design_evaluation/`. To create a conceptual OpenSCAD visualisation:

   ```bat
   .venv\Scripts\python.exe scripts\export_design_scad.py --tray cnn\direct_design_evaluation\case_0000_tray.json --magnets cnn\direct_design_evaluation\case_0000_magnets.csv --output cnn\direct_design_evaluation\case_0000.scad
   ```

For a labelled software-only smoke test in an environment without Magpylib, the evaluator accepts `--allow-dipole-fallback`. Never use that mode as evidence of field accuracy or physical viability.

## Training-data and validation caveats

- The currently coded tray templates, magnet dimensions and disturbance ranges are provisional.
- The generator labels designs using a bounded numerical optimiser. These are teacher labels, not experimentally proven optimal designs.
- The direct architecture and pipeline have passed small software smoke tests. The included smoke dataset is deliberately too small to establish CNN performance.
- The project environment used for development did not have Magpylib installed. Any dipole-generated smoke data are approximate and not for final validation.
- Before a credible run, replace the demo Halbach geometry, field ROI, tray envelope, magnet catalogue and error distributions with laboratory data; then use Magpylib's finite-cuboid solver.
- Hold out entire geometries / error families. Report both RMS and peak-to-peak percentage improvement, worst cases, invalid geometry rate and comparisons with the teacher optimiser.
- Physical scanner measurements are required before describing the model as viable for the real scanner.
