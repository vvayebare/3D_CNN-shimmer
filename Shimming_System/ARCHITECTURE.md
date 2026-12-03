# Magnetic shimming system architecture

## Two distinct computational roles

1. **Physics / teacher engine:** simulates the scanner and evaluates candidate permanent-magnet tray designs. It produces teacher labels and independently checks predicted field improvements.
2. **Direct-design 3D-CNN:** receives a 3D field map plus scanner/design constraints and predicts tray geometry and individual shim magnets. It is a fast design predictor, not a replacement for the forward solver.

```text
Scanner CAD + material data + measured tolerances
                     |
                     v
       Finite-cuboid physics forward model
                     |
          synthetic B0 field maps
                     |
                     v
      Bounded tray-template / shim search
                     |
     teacher tray + magnet geometry labels
                     |
                     v
           Direct-design 3D-CNN
                     |
       tray + magnet geometry prediction
                     |
                     v
      geometry / clearance / material checks
                     |
                     v
       finite-cuboid field re-evaluation
                     |
           RMS + peak-to-peak tests
                     |
             physical scanner test
```

## Direct-design network contract

### Inputs

- Seven volumetric channels: normalised Bx, By, Bz, B-magnitude deviation and normalised x/y/z coordinates.
- Twelve dimensionless conditioning values describing the measurement ROI, scanner bore and allowed tray / magnet design envelope.
- The initial demonstration grid is 5 × 5 × 37 (925 points); the input grid must be regular and its coordinates ordered consistently.

### Outputs

- Continuous tray parameters: inner radius, wall thickness, axial half-length.
- Categorical tray layout: angular pockets in {8, 10, 12, 16}; axial rows in {3, 4, 5, 6}.
- A maximum 16 × 6 = 96 pocket records. For each record: occupancy logit, XYZ position, cuboid dimensions, orientation quaternion and signed local polarisation.
- A pocket-validity mask ensures unused positions in smaller tray layouts do not contribute to training losses.

Polarisation is represented along the cuboid's local +Z axis; quaternion rotation maps the magnet into the scanner frame. The signed scalar carries polarity. The first teacher library uses cubic cuboids with radial magnetisation; this restriction must be revisited against the actual stock list.

## Synthetic data and teacher labels

`scripts/generate_direct_design_dataset.py`:

1. Samples scanner magnet-strength, position and phase perturbations from provisional families.
2. Calculates the 3D vector field over the ROI.
3. Evaluates five bounded tray templates with the physics optimiser.
4. Scores each candidate using equal-weight ratios of post/pre RMS and peak-to-peak plus a small sparsity penalty.
5. Exports the winning tray values and per-pocket physical magnet properties as labels.

The current five templates and tolerance distributions are development placeholders. Replace them with feasible ranges and probability distributions justified by scanner drawings, supplier data and laboratory repeatability. The numerical optimiser provides teacher labels, not experimentally proven ground truth.

## Direct model, training and evaluation

- Model: `shimmer/direct_cnn.py` (`DirectShimDesignCNN3D`).
- Physical design representation, decoding and screening: `shimmer/design.py`.
- Dataset generation: `scripts/generate_direct_design_dataset.py`.
- Training: `scripts/train_direct_design_cnn.py`.
- Decode / validation / field evaluation: `scripts/evaluate_direct_design_cnn.py`.
- OpenSCAD placement visualisation: `scripts/export_design_scad.py`.

The trainer keeps one complete disturbance family out of training. Its held-out family is a stronger check than randomly assigning near-identical cases, but research validation should also hold out scanner geometries and test sets. The evaluator reports both percentage improvements:

`RMS improvement (%) = (RMS_before - RMS_after) / RMS_before × 100`

`Peak-to-peak improvement (%) = (PP_before - PP_after) / PP_before × 100`

Both must be positive under the agreed evaluation protocol, and the design must pass mechanical/magnetic checks. Final evaluation must use Magpylib's finite-cuboid solver and then measured field maps. The explicit dipole fallback is for software smoke tests only.

## Legacy coefficient CNN

`shimmer/cnn_model.py` and `scripts/train_3d_cnn.py` implement the earlier coefficient-regression experiment. It predicts polarisation coefficients for fixed candidate slots and does not meet the direct geometry output requirement. Keep its results separate from the new direct-design model.

## Coordinate and unit contract

- Global coordinates: right-handed XYZ, metres.
- Magnetic field: tesla.
- Cuboid dimensions: metres.
- Magpylib 5.x cuboid `polarization`: tesla; positions and dimensions: metres.
- Quaternion: SciPy order `(qx, qy, qz, qw)`.
- Signed local polarisation: tesla.
- The scanner's actual coordinate origin, axes and magnetisation convention must be confirmed from lab drawings and measurements.

## Homogeneity metrics

For field magnitudes `B_i` and mean `B_mean`:

- RMS (ppm) = `std(B_i) / B_mean × 1e6`.
- Peak-to-peak (ppm) = `(max(B_i) - min(B_i)) / B_mean × 1e6`.

The ROI/DSV, acquisition method, phase unwrapping, outlier handling and ppm convention must stay consistent before/after. Peak-to-peak is sensitive to isolated outliers; report it alongside RMS and document the measurement protocol.

## Safety and design release boundary

The direct model predicts a design candidate. The geometry checker is an initial screen, not a complete mechanical or magnetic safety analysis. Before any magnets are installed, engineering review must cover retention, fasteners, forces/torques, tray material, tolerances, access, patient/phantom clearance, heating and repeatability. The OpenSCAD exporter creates a conceptual visualisation, not a release drawing.
