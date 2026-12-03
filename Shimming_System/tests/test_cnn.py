import numpy as np
import pytest

torch = pytest.importorskip("torch")

from shimmer.cnn_model import ShimCNN3D, field_map_to_volume


def test_field_map_to_volume_has_four_channels_and_expected_shape():
    rng = np.random.default_rng(4)
    field = rng.normal(size=(5 * 5 * 37, 3))
    field[:, 2] += 70.0
    volume = field_map_to_volume(field, (5, 5, 37))
    assert volume.shape == (4, 5, 5, 37)
    assert volume.dtype == np.float32
    assert np.isfinite(volume).all()


def test_cnn_forward_output_shape():
    model = ShimCNN3D(n_shims=60)
    batch = torch.randn(2, 4, 5, 5, 37)
    result = model(batch)
    assert result.shape == (2, 60)
    assert torch.max(torch.abs(result)).item() <= 1.0


def test_field_map_to_volume_rejects_wrong_shape():
    with pytest.raises(ValueError):
        field_map_to_volume(np.ones((20, 3)), (5, 5, 5))
