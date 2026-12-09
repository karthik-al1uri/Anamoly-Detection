import pytest

torch = pytest.importorskip("torch")

from torch import nn  # noqa: E402

from ml.inference.pixel_stats import (  # noqa: E402
    anomaly_maps,
    fit_error_statistics,
    gaussian_blur,
    normalized_scores,
    top_fraction_score,
)


class MeanColour(nn.Module):
    """Stand-in 'autoencoder' that reconstructs every image as flat grey."""

    def forward(self, x):
        return torch.full_like(x, 0.5)


def normal_images(n=12, seed=0):
    g = torch.Generator().manual_seed(seed)
    return 0.5 + 0.05 * torch.randn(n, 3, 32, 32, generator=g)


def test_blur_preserves_mass_and_shape():
    m = torch.zeros(1, 1, 32, 32)
    m[0, 0, 16, 16] = 1.0
    out = gaussian_blur(m, sigma=2)
    assert out.shape == m.shape
    assert out.sum().item() == pytest.approx(1.0, rel=1e-3)
    assert out.max().item() < 1.0


def test_fit_statistics_shapes_and_floor():
    mean, std = fit_error_statistics([normal_images()[:6], normal_images()[6:]], MeanColour())
    assert mean.shape == std.shape == (1, 1, 32, 32)
    assert (std > 0).all()


def test_fit_statistics_needs_two_images():
    with pytest.raises(ValueError):
        fit_error_statistics([normal_images(1)], MeanColour())


def test_small_defect_scores_higher_than_normal():
    model = MeanColour()
    mean, std = fit_error_statistics([normal_images(20)], model)
    good = normal_images(4, seed=1)
    defect = good.clone()
    defect[:, :, 10:13, 10:13] = 1.0  # a 3x3 bright scratch: under 1% of the image
    good_scores = normalized_scores(good, model, mean, std, sigma=1)
    defect_scores = normalized_scores(defect, model, mean, std, sigma=1)
    assert min(defect_scores) > max(good_scores)


def test_maps_localise_the_defect():
    model = MeanColour()
    mean, std = fit_error_statistics([normal_images(20)], model)
    img = normal_images(1, seed=3)
    img[:, :, 20:23, 5:8] = 1.0
    m = anomaly_maps(img, model, mean, std, sigma=1)[0, 0]
    y, x = divmod(int(m.argmax()), m.shape[1])
    assert 19 <= y <= 23 and 4 <= x <= 8


def test_top_fraction_score():
    maps = torch.zeros(2, 1, 10, 10)
    maps[1, 0, 0, 0] = 5.0
    assert top_fraction_score(maps, top_fraction=0.01) == [0.0, 5.0]
