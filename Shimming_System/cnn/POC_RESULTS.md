# 3D-CNN proof-of-concept results

**Run date:** 3 December 2026  
**Purpose:** verify that the synthetic-data generation, 3D-CNN training, checkpointing and held-out inference pipeline execute end-to-end.

## Dataset and model

| Item | Value |
|---|---:|
| Synthetic field-map cases | 240 |
| Training cases | 192 |
| Held-out validation cases | 48 |
| Observation grid | 5 × 5 × 37 = 925 points |
| Input channels | 4 (Bx, By, Bz, B-magnitude deviation) |
| Output values | 60 shim-slot coefficients |
| Training device | CPU |
| Best validation Smooth L1 loss | 0.01847 |
| Best epoch | 49 of 50 |
| Forward model | Dipole fallback approximation |
| Teacher | Bounded least-squares shim optimiser |

## Held-out synthetic evaluation

| Metric | Mean result |
|---|---:|
| Baseline RMS homogeneity | 10,114 ppm |
| CNN-predicted shim RMS | 1,502 ppm |
| Physics-optimiser teacher RMS | 916 ppm |
| CNN mean coefficient MAE | 129.2 mT |
| Holdout cases with lower RMS after CNN prediction | 48 / 48 (100%) |

## Interpretation

The model trained successfully and generalised to the 48 held-out cases sampled from the same synthetic demo distribution. Its predicted shim coefficients improved RMS homogeneity on all 48 cases in this test, but were less accurate than the physics optimiser teacher. The 129.2 mT mean coefficient error also shows that the network is not yet reproducing the teacher's shim settings closely.

Most importantly, the forward model used here was the dipole approximation, not Magpylib's finite-cuboid solver, because Magpylib was not installed in the development environment. The synthetic magnet geometry and tolerance distributions are illustrative. These results therefore demonstrate software feasibility only. They are not evidence of physical scanner performance, physical shim accuracy, or safe installation settings.

## Next validation gates

1. Install and run Magpylib 5.x and regenerate the dataset with the cuboid solver.
2. Replace the demo geometry with the measured scanner geometry and actual material / magnetisation data.
3. Justify perturbation distributions using manufacturing tolerances and measured scanner variability.
4. Use held-out geometry / error families rather than only random cases from one generator.
5. Compare CNN output with the optimiser using coefficient error, mean B0, RMS ppm and peak-to-peak ppm.
6. Validate against physical field maps when scanner access is available.
