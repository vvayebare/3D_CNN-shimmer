"""Default scanner and optimisation configuration."""

from dataclasses import dataclass


@dataclass(frozen=True)
class HalbachConfig:
    magnets_around: int = 16
    axial_rows: int = 12
    radius_m: float = 0.230
    tangential_width_m: float = 0.080
    radial_depth_m: float = 0.040
    axial_length_m: float = 0.050
    polarization_T: float = 0.50
    phase_deg: float = 0.0
    strength_sigma: float = 0.015
    position_sigma_m: float = 0.0005
    seed: int = 7

    @property
    def magnet_count(self) -> int:
        return self.magnets_around * self.axial_rows

    @property
    def total_length_m(self) -> float:
        return self.axial_rows * self.axial_length_m


@dataclass(frozen=True)
class ShimConfig:
    shim_radius_m: float = 0.130
    shim_size_m: float = 0.020
    angular_positions: int = 12
    axial_positions: int = 5
    candidate_orientation: str = "radial"
    axial_half_length_m: float = 0.180
    max_polarization_T: float = 1.20
    regularization: float = 1e-6
    target_mean_B0_T: float | None = None
    mean_preservation_weight: float = 1.0
    max_nfev: int = 300


@dataclass(frozen=True)
class GridConfig:
    nx: int = 5
    ny: int = 5
    nz: int = 37
    x_half_width_m: float = 0.045
    y_half_width_m: float = 0.045
    z_half_length_m: float = 0.100
