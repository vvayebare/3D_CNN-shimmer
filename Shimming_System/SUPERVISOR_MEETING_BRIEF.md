# Magnetic shimming — supervisor meeting brief

**Meeting purpose:** confirm the direct-design 3D-CNN formulation, the physical scanner inputs needed to build defensible synthetic data, and the acceptance tests for simulated and measured field improvement.

## 1. The important correction to the problem formulation

The earlier prototype was a 3D-CNN that predicted continuous polarisation coefficients for a pre-defined set of shim slots. That is a useful *coefficient-surrogate baseline*, but it does **not** meet the intended research target clarified with the supervisor.

The intended network must predict a complete, physically interpretable shim design from a 3D B0 field map:

- the cylindrical shim-tray dimensions and slot layout;
- which shim pockets are populated;
- each magnet's 3D centre position;
- cuboid dimensions and orientation;
- signed magnetisation/polarisation strength (polarity included).

The updated research target is therefore a **structured, multi-output 3D-CNN for direct shim-tray and permanent-magnet design**, followed by physics-based verification.

## 2. Proposed network formulation

### Inputs

A regular volumetric field-map tensor containing seven channels:

1. normalised Bx;
2. normalised By;
3. normalised Bz;
4. normalised B-magnitude deviation;
5. normalised X coordinate;
6. normalised Y coordinate;
7. normalised Z coordinate.

A second conditioning vector carries scanner/ROI and allowed-design-envelope parameters. This prevents the network from treating a field map as sufficient information to infer unknown mechanical clearances or available magnet stock.

### Outputs

A shared 3D-CNN encoder feeds several heads:

| Head | Direct prediction |
|---|---|
| Tray continuous head | Inner radius, wall thickness and axial half-length |
| Tray discrete heads | Angular pocket count (8, 10, 12 or 16) and axial rows (3, 4, 5 or 6) |
| Pocket occupancy head | Install / do not install a magnet at each possible pocket |
| Magnet position head | X, Y and Z centre coordinates |
| Magnet geometry head | Local cuboid dimensions (dx, dy, dz) |
| Magnet orientation head | Unit quaternion (qx, qy, qz, qw) |
| Magnet strength head | Signed local polarisation in tesla; sign sets polarity |

The current implementation reserves a maximum 16 × 6 = 96-pocket lattice. Lower-count tray designs use a subset of these slots. The initial five-template teacher library uses radial magnetisation and cubic cuboids; the CNN output can represent per-magnet positions, dimensions and quaternions, but it has not yet been trained over a broad continuous range of free-form positions or shapes. Those variations must be added from the lab's actual magnet catalogue and design envelope before claiming that generality.

### Physical decoding and checks

The model's normalised values are decoded into metres and tesla. Quaternion outputs are normalised before use. The design checker screens tray bounds, magnet locations, ROI clearance, magnet-to-magnet spacing, dimensional bounds and maximum polarisation. A predicted design that fails a check is rejected, not silently repaired.

The decoded magnet list and tray parameters can be exported as CSV and JSON. A simple OpenSCAD visualisation exporter is also included, but it is explicitly a visualisation—not a fabrication-ready tray drawing.

## 3. How synthetic training data can be justified

Synthetic data are reasonable for the first training stage because each field map can be generated from a defined 3D magnet geometry and each candidate shim design can be evaluated numerically. Magpylib's finite-cuboid field calculation is an appropriate analytical forward-model component for uniformly magnetised cuboids, with SI units in its 5.x API. It does not automatically capture every feature of a real scanner (for example, ferromagnetic structures, assembly effects or unmodelled material behaviour), so model validation remains essential.

The data pipeline now follows this sequence:

1. Generate a scanner geometry from measured or specified magnet positions, dimensions and polarisation directions.
2. Perturb the geometry using distributions based on measured manufacturing tolerances, magnet-strength variation and repeatable assembly uncertainty—not arbitrary convenient noise.
3. Calculate a volumetric B-field map on the same ROI/grid convention used for the scanner measurements.
4. Search a bounded library of candidate tray designs. For each candidate, solve the shim coefficients with the physics-based optimiser and evaluate the resulting full vector field.
5. Select the best feasible candidate using both RMS and peak-to-peak homogeneity, with a penalty for unnecessary magnets/design complexity.
6. Save the selected tray and every magnet's occupancy, position, dimensions, orientation and signed strength as supervised labels.

This is initially a teacher-student strategy. The numerical design search supplies canonical labels; the CNN learns a fast mapping from field map to design. This canonicalisation matters because inverse magnetic design is generally non-unique: several magnet layouts can produce similar field improvements, and naïve regression can average different valid layouts into an invalid one. A deterministic teacher score, manufacturability rules and a stable tie-break are therefore required. The optimiser's output is not experimentally proven ground truth. The teacher itself must be checked and improved, and final viability must be shown against independent held-out cases and physical measurements.

A useful second-stage improvement is a **physics-in-the-loop / encoder-analytic model**: the CNN proposes tray and magnet parameters, a differentiable analytical field model predicts the resulting B-field, and a loss penalises poor homogeneity and constraint violations. This helps align training with the required field metrics instead of relying only on teacher imitation. The Magpylib finite-cuboid solver can remain the high-fidelity validation engine even if a differentiable approximation is used for gradient-based training.

### What makes the synthetic data usable rather than merely plausible?

- Build the geometry from the laboratory's actual CAD / magnet inventory.
- Calibrate field solver predictions against at least one measured scanner map at the same coordinates and ROI.
- Base all random perturbations on measured tolerances, supplier specifications or repeatability experiments and document their sources.
- Include several error families: magnet-strength variation, position error, angular misalignment, block-to-block variation, environmental variation where relevant, and measurement noise.
- Hold out entire scanner geometries and disturbance families for validation; do not randomly split neighbouring points from one field map.
- Preserve a final untouched test set and do not tune the model against it.

## 4. Success criteria: both homogeneity metrics must improve

Use the same measurement ROI, coordinate grid, field-map processing and ppm convention before and after shimming.

For the field magnitude values B_i and mean B_mean:

- RMS homogeneity (ppm) = standard deviation of B_i / B_mean × 1,000,000.
- Peak-to-peak homogeneity (ppm) = (maximum B_i − minimum B_i) / B_mean × 1,000,000.

For either metric:

`Improvement (%) = (before − after) / before × 100`

A positive value means improvement. A successful model must produce positive improvement in **both RMS and peak-to-peak** on the held-out evaluation set, while also producing designs that pass mechanical and magnetic constraints. Report the distribution across cases (median, spread and worst cases), not only a single favourable example.

Peak-to-peak is more sensitive to isolated outliers than RMS. The ROI, outlier handling, map acquisition method and ppm convention therefore need to be agreed in advance and held constant. AAPM Task Group Report 325 specifically emphasises stating whether homogeneity is RMS or peak-to-peak and defining the measurement volume/DSV.

## 5. Validation ladder

| Gate | Test | Evidence required |
|---|---|---|
| 1. Geometry | Reconstruct actual scanner and candidate tray envelope | Approved CAD / magnet list, coordinates, dimensions and material data |
| 2. Forward model | Compare predicted scanner field with measured field map | Error map and numerical agreement in the same ROI |
| 3. Teacher design | Test candidate optimisation on diverse synthetic cases | Feasible designs and both RMS / peak-to-peak changes |
| 4. CNN simulation | Evaluate on untouched geometries and disturbance families | Both metrics improve; invalid-design rate and worst cases reported |
| 5. Physical test | Install a reviewed test design and remeasure the scanner | Repeatable improvement in both metrics using the same protocol |

A CNN that improves simulated fields but fails on measured scanner data is not yet viable for the physical scanner. A CNN that predicts good metrics but outputs colliding, inaccessible or unretainable magnets is also not successful.

## 6. Current software status — say this accurately

- The original coefficient-regression CNN has been trained on 240 synthetic cases, but it predicts fixed-slot polarisation coefficients and therefore does not satisfy the direct-design output requirement.
- A new direct-design 3D-CNN architecture has now been implemented. It predicts tray dimensions, discrete tray pocket counts, per-pocket occupancy, XYZ position, cuboid dimensions, quaternion orientation and signed polarisation.
- A synthetic teacher-search generator now compares five provisional tray templates using both RMS and peak-to-peak results. It generated and saved a 20-case smoke dataset successfully; a separate 30-case generation run also completed.
- The direct-design training script and evaluation / design-screening script have both completed software smoke tests. The small smoke run is not a meaningful trained model or a performance result.
- The current environment did not have Magpylib installed, so these synthetic checks used the dipole fallback. They are not adequate for physical design conclusions.
- The dashboard currently displays the physics-based optimiser; direct CNN training and evaluation are available as separate scripts. Direct-CNN dashboard inference is not yet integrated.

**Do not say that the supervisor's direct-output CNN is already trained or validated.** The new model architecture and dataset-generation pipeline are implemented; credible training and evaluation depend on the actual scanner geometry, design limits and finite-cuboid solver.

## 7. Information requested from the laboratory

1. Scanner CAD or a dimensioned drawing: magnet centres, dimensions, orientations, bore radius and axial envelope.
2. Magnet data: grade/material, remanence or polarisation, orientation, supplier tolerances and measured strength variation if available.
3. Shim-tray design envelope: allowed inner/outer radius, axial length, clearance, tray material, maximum dimensions, mounting/retention method and accessible surfaces.
4. Available shim-magnet stock: shapes, dimensions, grades and whether magnets can be cut or only selected from a catalogue.
5. Field-map protocol: vector or scalar data, coordinate origin and axes, units, grid spacing, ROI/DSV, repeatability and acquisition conditions.
6. Physical test conditions and safety/review procedure for installing a non-clinical test shim tray.

## 8. Recommended statement for the meeting

> I initially formulated the CNN as a surrogate that predicts coefficients for fixed shim locations. After clarifying the intended output, I have reformulated it as a structured 3D-CNN that predicts the shim-tray geometry and the individual magnet configuration directly. The new architecture and synthetic teacher-search pipeline are implemented and have passed software smoke tests. I have not yet claimed a trained or physically validated direct-design model. The next critical step is to use the laboratory's actual scanner geometry, available magnet catalogue and tray constraints, run the finite-cuboid field solver, and generate a representative dataset. I will then test generalisation on held-out disturbance families and require improvement in both RMS and peak-to-peak homogeneity before moving to the physical scanner.

## 9. Literature precedent and what it does / does not establish

- Pollok, Bjørk and Jørgensen (2021) demonstrated CNN-based inverse design of a single permanent magnet from a 2D magnetic-field representation, predicting magnetisation, size and location. This supports the basic inverse-magnet-design premise, but their single-magnet / 2D task is materially simpler than a 3D, multi-magnet shim tray.
- Tewari, Yousefi and Webb (2022) demonstrated an encoder-analytic hybrid for a multi-element surface magnet in low-field MRI, with a known analytical forward map in the learning loop. This is a strong reason to consider physics-in-the-loop training as a second stage rather than relying only on supervised labels.

These papers establish precedent for related inverse-design methods; neither validates this particular scanner, geometry, dataset or performance target.

## 10. Decisions to obtain

- Confirm whether the proposed cylindrical tray and pocketed-layout parameterisation matches the actual mechanical concept.
- Confirm allowable tray dimensions and the exact set of slot-count options.
- Confirm whether the first model may assume one magnet family/grade and radial magnetisation, or must immediately support mixed grades and arbitrary orientations.
- Agree the required percentage improvement in RMS and peak-to-peak, plus acceptable invalid-design rate, before training begins.
- Agree who will approve the forward model and the physical installation test.

## References

- Pollok S, Bjørk R, Jørgensen PS. *Inverse Design of Magnetic Fields using Deep Learning*. IEEE Transactions on Magnetics. 2021;57(7). https://doi.org/10.1109/TMAG.2021.3082431
- Tewari S, Yousefi S, Webb A. *Deep neural-network based optimization for the design of a multi-element surface magnet for MRI applications*. Inverse Problems. 2022;38(3). https://doi.org/10.1088/1361-6420/ac492a
- AAPM Task Group Report 325, *MRI static magnetic field homogeneity measurement and evaluation procedures* (2024): https://doi.org/10.1002/mp.17351
- Magpylib 5.2 documentation, *Units and Types*: https://magpylib.readthedocs.io/en/5.2.0/_pages/user_guide/docs/docs_units_types.html
- Magpylib documentation, *Cuboid magnet*: https://magpylib.readthedocs.io/en/5.2.2/_autogen/magpylib.magnet.html
