import numpy as np
import pandas as pd
import pytest
import torch

from shimmer.direct_cnn import DirectShimDesignCNN3D, direct_design_loss
from shimmer.design import DesignBounds, decode_design, validate_design
from shimmer.config import ShimConfig
from shimmer.shimming import create_shim_candidates


def test_direct_design_cnn_outputs_expected_shapes_and_loss():
    model = DirectShimDesignCNN3D(n_slots=96, condition_dim=12, in_channels=7)
    x = torch.randn(2, 7, 5, 5, 37)
    c = torch.randn(2, 12)
    out = model(x, c)
    assert out["tray"].shape == (2, 3)
    assert out["occupancy_logits"].shape == (2, 96)
    assert out["position"].shape == (2, 96, 3)
    assert out["dimensions"].shape == (2, 96, 3)
    assert out["orientation_quaternion"].shape == (2, 96, 4)
    assert out["polarisation"].shape == (2, 96)
    target_tray = torch.rand(2, 3)
    target_magnets = torch.rand(2, 96, 13)
    target_magnets[:, :, 0] = 1.0
    target_magnets[:, :, 1] = (target_magnets[:, :, 1] > 0.7).float()
    target_magnets[:, :, 8:12] = torch.nn.functional.normalize(target_magnets[:, :, 8:12], dim=-1)
    target_discrete = torch.tensor([[2, 2], [1, 1]])
    losses = direct_design_loss(out, target_tray, target_discrete, target_magnets)
    assert torch.isfinite(losses["total"])


def test_design_decoder_produces_tray_and_magnets():
    bounds = DesignBounds()
    tray_norm = np.array([0.5, 0.5, 0.5])
    raw = np.zeros((bounds.n_slots, 12), dtype=float)
    raw[:, 0] = 10.0  # logits -> active
    raw[:, 1] = 0.60  # x position ~ 0.138 m
    raw[:, 2] = 0.0
    raw[:, 3] = 0.0
    raw[:, 4:7] = 0.2
    raw[:, 10] = 1.0  # identity quaternion w
    raw[:, 11] = 0.1
    tray, magnets = decode_design(tray_norm, raw, bounds, angular_positions=16, axial_positions=6)
    assert tray["outer_radius_m"] > tray["inner_radius_m"]
    assert len(magnets) == bounds.n_slots
    assert magnets["active"].all()
    assert np.allclose(magnets["qw"], 1.0)


def test_candidate_slots_have_rotation_metadata_for_direct_labels():
    c = create_shim_candidates(ShimConfig())
    assert len(c) == 60
    assert "rot_z_deg" in c.columns
    assert c["rot_z_deg"].nunique() == 12


def test_variable_tray_template_pads_unused_slots_and_masks_them():
    from shimmer.design import magnet_targets, tray_discrete_targets
    bounds = DesignBounds()
    cfg = ShimConfig(shim_radius_m=0.128, shim_size_m=0.012,
                     angular_positions=8, axial_positions=4,
                     axial_half_length_m=0.155, candidate_orientation="radial")
    candidates = create_shim_candidates(cfg)
    labels = magnet_targets(candidates, np.full(len(candidates), 0.1), bounds)
    assert labels.shape == (96, 13)
    assert int(labels[:, 0].sum()) == 32
    assert int(labels[:, 1].sum()) == 32
    assert tuple(tray_discrete_targets(8, 4, bounds)) == (0, 1)
