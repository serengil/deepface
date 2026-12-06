"""OpenFace reductions retain finite values and TensorFlow normalization semantics."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from deepface.models.facial_recognition.pytorch.OpenFace import OpenFaceNet, l2_pool, lrn

DTYPES = [torch.float16, torch.bfloat16, torch.float32, torch.float64]
RTOL = {torch.float16: 8e-4, torch.bfloat16: 8e-3, torch.float32: 1e-6, torch.float64: 1e-12}


@pytest.mark.parametrize("dtype", DTYPES)
def test_local_response_normalization_matches_channel_window(dtype):
    image = torch.linspace(-300, 300, 2 * 13 * 4 * 4, dtype=torch.float64)
    image = image.reshape(2, 13, 4, 4).to(dtype)
    values = image.double().numpy()
    expected = np.empty_like(values)
    for channel in range(values.shape[1]):
        window = values[:, max(0, channel - 5) : channel + 6]
        denominator = (1 + 1e-4 * np.sum(window**2, axis=1)) ** 0.75
        expected[:, channel] = values[:, channel] / denominator

    result = lrn(image)

    assert result.dtype == dtype
    assert torch.isfinite(result).all()
    np.testing.assert_allclose(result.double().numpy(), expected, rtol=RTOL[dtype], atol=1e-7)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("value", [0.0, 1e-8, 1e-4, 300.0])
def test_l2_pool_keeps_representable_reduced_precision_results(dtype, value):
    image = torch.full((2, 3, 6, 6), value, dtype=dtype)
    values = image.double().numpy()
    windows = values.reshape(2, 3, 2, 3, 2, 3)
    expected = np.sqrt(np.sum(windows**2, axis=(3, 5)))

    result = l2_pool(image)

    assert result.dtype == dtype
    assert torch.isfinite(result).all()
    np.testing.assert_allclose(result.double().numpy(), expected, rtol=RTOL[dtype], atol=1e-8)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("value", [0.0, 1e-8, 1e-4, 300.0])
def test_openface_network_preserves_clipped_l2_normalization(dtype, value):
    # Execute the real convolutional network without downloading weights.
    # A controlled final layer isolates the normalization across input scales.
    torch.manual_seed(0)
    model = OpenFaceNet().to(dtype).eval()
    with torch.no_grad():
        model.dense_layer.weight.zero_()
        model.dense_layer.bias.fill_(value)
        result = model(torch.zeros((1, 3, 96, 96), dtype=dtype))

    dense_output = model.dense_layer.bias.detach().double().numpy()
    expected = dense_output / np.sqrt(max(np.sum(dense_output**2), 1e-12))
    assert result.shape == (1, 128)
    assert result.dtype == dtype
    assert torch.isfinite(result).all()
    np.testing.assert_allclose(result.double().numpy()[0], expected, rtol=RTOL[dtype], atol=1e-8)
