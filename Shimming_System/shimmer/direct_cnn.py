"""3D-CNN that predicts a complete parameterised permanent-magnet shim design.

This is an architecture module. A checkpoint is not considered trained for the
full-design task until it has been trained on the direct-design dataset created
by scripts/generate_direct_design_dataset.py.
"""
from __future__ import annotations

import torch
from torch import nn


class DirectShimDesignCNN3D(nn.Module):
    """Predict tray dimensions and a fixed-capacity set of shim cuboids.

    Input
    -----
    field_volume: (B, 7, nx, ny, nz)
        Bx, By, Bz, normalised |B| deviation and normalised x/y/z coordinates.
    conditions: (B, condition_dim)
        Normalised scanner / ROI / tray design-envelope parameters.

    Outputs
    -------
    tray: (B, 3), sigmoid-normalised [inner radius, wall thickness, z half-length].
    angular_count_logits / axial_count_logits: discrete tray slot-count choices.
    magnets: (B, n_slots, 12), ordered as:
        0     occupancy logit
        1:4   centre x/y/z, tanh-normalised
        4:7   local cuboid dimensions, sigmoid-normalised
        7:11  cuboid orientation quaternion (x,y,z,w), raw; normalise at decode
        11    signed magnet polarisation, tanh-normalised

    Polarisation is local +Z. Its sign encodes polarity. The quaternion rotates
    local geometry and magnetisation into scanner coordinates.
    """

    def __init__(self, n_slots: int = 96, condition_dim: int = 12, in_channels: int = 7) -> None:
        super().__init__()
        self.n_slots = int(n_slots)
        self.condition_dim = int(condition_dim)
        self.in_channels = int(in_channels)
        self.encoder = nn.Sequential(
            nn.Conv3d(in_channels, 16, 3, padding=1, bias=False),
            nn.GroupNorm(4, 16), nn.GELU(),
            nn.Conv3d(16, 32, 3, padding=1, bias=False),
            nn.GroupNorm(8, 32), nn.GELU(),
            nn.MaxPool3d((1, 1, 2)),
            nn.Conv3d(32, 64, 3, padding=1, bias=False),
            nn.GroupNorm(8, 64), nn.GELU(),
            nn.AdaptiveAvgPool3d(1),
            nn.Flatten(),
        )
        self.fusion = nn.Sequential(
            nn.Linear(64 + condition_dim, 160),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(160, 128),
            nn.GELU(),
        )
        self.tray_head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 3), nn.Sigmoid())
        self.angular_count_head = nn.Linear(128, 4)  # choices: 8, 10, 12, 16
        self.axial_count_head = nn.Linear(128, 4)    # choices: 3, 4, 5, 6
        self.magnet_head = nn.Linear(128, n_slots * 12)

    def forward(self, field_volume: torch.Tensor, conditions: torch.Tensor) -> dict[str, torch.Tensor]:
        if field_volume.ndim != 5:
            raise ValueError("field_volume must have shape (batch, channels, nx, ny, nz).")
        if field_volume.shape[1] != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} input channels; received {field_volume.shape[1]}.")
        if conditions.ndim != 2 or conditions.shape[1] != self.condition_dim:
            raise ValueError(f"conditions must have shape (batch, {self.condition_dim}).")
        if conditions.shape[0] != field_volume.shape[0]:
            raise ValueError("Field volume and condition batch sizes do not match.")
        encoded = self.encoder(field_volume)
        fused = self.fusion(torch.cat([encoded, conditions], dim=1))
        raw = self.magnet_head(fused).view(-1, self.n_slots, 12)
        return {
            "tray": self.tray_head(fused),
            "angular_count_logits": self.angular_count_head(fused),
            "axial_count_logits": self.axial_count_head(fused),
            "occupancy_logits": raw[:, :, 0],
            "position": torch.tanh(raw[:, :, 1:4]),
            "dimensions": torch.sigmoid(raw[:, :, 4:7]),
            "orientation_quaternion": raw[:, :, 7:11],
            "polarisation": torch.tanh(raw[:, :, 11]),
        }


def direct_design_loss(prediction: dict[str, torch.Tensor], target_tray: torch.Tensor,
                       target_discrete: torch.Tensor, target_magnets: torch.Tensor) -> dict[str, torch.Tensor]:
    """Multi-task supervised loss for the direct physical-design outputs."""
    valid = target_magnets[:, :, 0]
    occupancy_target = target_magnets[:, :, 1]
    valid_sum = valid.sum().clamp_min(1.0)
    bce_each = nn.functional.binary_cross_entropy_with_logits(
        prediction["occupancy_logits"], occupancy_target, reduction="none"
    )
    bce = torch.sum(bce_each * valid) / valid_sum
    smooth = nn.functional.smooth_l1_loss
    def masked_smooth(pred: torch.Tensor, truth: torch.Tensor) -> torch.Tensor:
        per_slot = torch.mean(smooth(pred, truth, reduction="none"), dim=-1)
        return torch.sum(per_slot * valid) / valid_sum
    pos = masked_smooth(prediction["position"], target_magnets[:, :, 2:5])
    dims = masked_smooth(prediction["dimensions"], target_magnets[:, :, 5:8])
    strength_each = smooth(prediction["polarisation"], target_magnets[:, :, 12], reduction="none")
    strength = torch.sum(strength_each * valid) / valid_sum
    tray = smooth(prediction["tray"], target_tray)
    angular = nn.functional.cross_entropy(prediction["angular_count_logits"], target_discrete[:, 0])
    axial = nn.functional.cross_entropy(prediction["axial_count_logits"], target_discrete[:, 1])

    # q and -q represent the same rotation. Compare orientation by absolute dot product.
    q_pred = nn.functional.normalize(prediction["orientation_quaternion"], dim=-1, eps=1e-8)
    q_true = nn.functional.normalize(target_magnets[:, :, 8:12], dim=-1, eps=1e-8)
    q_dot = torch.sum(q_pred * q_true, dim=-1).abs().clamp(max=1.0)
    orientation_each = 1.0 - q_dot
    orientation = torch.sum(orientation_each * valid) / valid_sum

    total = 1.0 * bce + 1.0 * pos + 0.5 * dims + 0.5 * orientation + 1.0 * strength + 1.0 * tray + 0.25 * angular + 0.25 * axial
    return {"total": total, "occupancy": bce, "position": pos, "dimensions": dims,
            "orientation": orientation, "polarisation": strength, "tray": tray,
            "angular_count": angular, "axial_count": axial}
