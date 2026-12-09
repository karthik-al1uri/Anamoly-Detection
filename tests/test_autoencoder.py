import pytest

torch = pytest.importorskip("torch")

from ml.inference.score_frame import (  # noqa: E402
    compute_batch_reconstruction_errors,
    compute_reconstruction_error,
)
from ml.models.autoencoder import ConvAutoencoder  # noqa: E402


def test_autoencoder_preserves_shape():
    x = torch.rand(2, 3, 64, 64)
    assert ConvAutoencoder()(x).shape == x.shape


def test_reconstruction_errors_are_per_image():
    torch.manual_seed(0)
    errors = compute_batch_reconstruction_errors(torch.rand(4, 3, 64, 64), ConvAutoencoder())
    assert len(errors) == 4 and all(e >= 0 for e in errors)


def test_single_frame_is_batched():
    assert compute_reconstruction_error(torch.rand(3, 64, 64)) >= 0
