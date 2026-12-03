# Magnetic Shimming Workbench 0.4.0: interface guide

## Design intent

The interface is designed as a focused engineering workstation: a dark navy canvas reduces visual noise, blue marks primary interaction and information, and orange is reserved for caution. The hierarchy prioritises field metrics and spatial evidence over decorative graphics.

## Workspaces

1. **Overview**: current field-map metrics, a 3D view of B0 deviation, distribution histogram, longitudinal profile and data provenance.
2. **Field explorer**: transverse XY slice, deviation distribution, longitudinal profile and field statistics.
3. **Scanner geometry**: interactive 3D view of magnet centres, magnet polarisation and the geometry table.
4. **Shim design**: bounded physics-based optimisation, before/after RMS and peak-to-peak metrics, active candidate magnets and downloadable outputs.
5. **Data & reports**: source field-map preview, scanner geometry export and predicted field-map export.
6. **CNN research**: direct-design architecture status, reproducible command sequence and validation gates.

## Starting a session

1. Launch `run_dashboard.bat` from the extracted project folder.
2. Choose a data source in the left sidebar.
3. For an initial UI check, choose **Generate demo scanner** and press **Generate field map**.
4. Review the Overview and Field explorer workspaces.
5. Load the laboratory geometry CSV before drawing conclusions about the actual scanner.
6. Set candidate shim constraints in the sidebar, then run the physics optimiser in **Shim design**.
7. Export the field map and engineering review notes when needed.

## Scientific status labels

- **Measured field map** means the values were uploaded from measurement. It does not imply the forward model has been calibrated.
- **Magpylib exact cuboid solution** means the cuboid magnet model was calculated using Magpylib's finite-cuboid solver. It still requires comparison with the physical scanner.
- **Dipole fallback** is a software/testing approximation. It is not suitable for final engineering validation.
- **Predicted after** means numerical simulation only. It is not a physical measurement.
- **Direct-design CNN not trained** means the code and architecture may exist, but a validated checkpoint is not available. The legacy fixed-slot CNN does not satisfy complete tray-and-magnet prediction.

## Known boundaries

The dashboard currently integrates the physics-based baseline optimiser. It does not yet run direct-design CNN inference inside the interface. The optimiser uses a predefined candidate layout and should not be confused with the CNN's full tray-and-magnet design objective. The dashboard does not create fabrication-ready tray CAD, assess magnet retention or certify patient safety.
