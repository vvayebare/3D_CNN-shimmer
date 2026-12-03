"""Optional PyTorch 3D-CNN surrogate for permanent-magnet shim optimisation.

The network learns to imitate the physics optimiser on simulated field maps.
It is a surrogate, not a replacement for physics-based verification.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from torch import nn


class ShimCNN3D(nn.Module):
    """Regress a fixed set of shim-slot polarisation coefficients from a 3D map.

    Input shape: (batch, 4, nx, ny, nz)
      channels 0..2: Bx, By, Bz divided by mean |B|
      channel 3:    (|B| - mean |B|) divided by mean |B|

    Output shape: (batch, n_shims), normalised to [-1, 1]. Multiply by the
    configured maximum shim polarisation (tesla) to obtain coefficients.
    """

    def __init__(self, n_shims: int = 60, in_channels: int = 4) -> None:
        super().__init__()
        self.n_shims = int(n_shims)
        self.in_channels = int(in_channels)
        self.features = nn.Sequential(
            nn.Conv3d(in_channels, 16, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(4, 16),
            nn.GELU(),
            nn.Conv3d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.GELU(),
            # Pool only along z; the small x/y grid is retained.
            nn.MaxPool3d(kernel_size=(1, 1, 2)),
            nn.Conv3d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.GroupNorm(8, 64),
            nn.GELU(),
            nn.AdaptiveAvgPool3d(output_size=1),
        )
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 128),
            nn.GELU(),
            nn.Dropout(p=0.10),
            nn.Linear(128, self.n_shims),
            nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError("CNN input must have shape (batch, channels, nx, ny, nz).")
        if x.shape[1] != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} channels; received {x.shape[1]}.")
        return self.regressor(self.features(x))


def field_map_to_volume(field_T: np.ndarray, grid_shape: Sequence[int]) -> np.ndarray:
    """Convert an ordered regular-grid vector map to a 4-channel CNN volume."""
    field = np.asarray(field_T, dtype=np.float64)
    shape = tuple(int(v) for v in grid_shape)
    if len(shape) != 3 or any(v < 2 for v in shape):
        raise ValueError("grid_shape must contain three dimensions, each at least 2.")
    if field.shape != (int(np.prod(shape)), 3):
        raise ValueError(f"Expected field shape ({int(np.prod(shape))}, 3) for grid {shape}.")
    if not np.isfinite(field).all():
        raise ValueError("Field map contains non-finite values.")

    magnitude = np.linalg.norm(field, axis=1)
    mean_magnitude = float(magnitude.mean())
    if mean_magnitude <= 0:
        raise ValueError("Mean field magnitude must be positive.")
    components = field / mean_magnitude
    residual = (magnitude - mean_magnitude) / mean_magnitude
    volume = np.concatenate([components, residual[:, None]], axis=1)
    # Grid generation uses meshgrid(indexing='ij') and C-order flattening.
    return volume.reshape(*shape, 4).transpose(3, 0, 1, 2).astype(np.float32)
