"""Converted PyTorch models must receive image tensors in their own precision."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from deepface.models.demography.pytorch.TorchDemography import TorchDemography
from deepface.models.facial_recognition.pytorch.TorchFacialRecognition import (
    TorchFacialRecognition,
)


class AttributeClient(TorchDemography):
    def predict(self, img):
        return self._predict_internal(img)


def make_client(kind):
    client = TorchFacialRecognition() if kind == "recognition" else AttributeClient()
    client.model_name = "test"
    client.device = torch.device("cpu")
    convolution = torch.nn.Conv2d(3, 2, kernel_size=1, bias=False)
    with torch.no_grad():
        convolution.weight.copy_(
            torch.tensor([[1.0, 0.5, -0.25], [-0.5, 0.25, 1.0]])[:, :, None, None]
        )
    client.model = torch.nn.Sequential(
        convolution, torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(1)
    ).eval()
    return client


@pytest.mark.parametrize("kind", ["recognition", "attributes"])
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32, torch.float64])
@pytest.mark.parametrize("batch", [1, 3])
def test_converted_model_predicts_in_its_parameter_precision(kind, dtype, batch):
    client = make_client(kind)
    client.model.to(dtype=dtype)
    images = (np.arange(batch * 2 * 4 * 3).reshape(batch, 2, 4, 3) / 32)[..., ::-1]
    original = images.copy()
    model_input = images[0] if kind == "recognition" and batch == 1 else images

    actual = client.predict(model_input)
    expected = images.mean(axis=(1, 2)) @ np.array([[1.0, -0.5], [0.5, 0.25], [-0.25, 1.0]])
    if kind == "attributes" and batch == 1:
        expected = expected[0]
    numpy_dtype = {torch.float16: np.float16, torch.float32: np.float32, torch.float64: np.float64}
    assert actual.dtype == numpy_dtype[dtype]
    np.testing.assert_allclose(actual, expected, rtol=2e-3 if dtype == torch.float16 else 1e-7)
    np.testing.assert_array_equal(images, original)


@pytest.mark.parametrize("kind", ["recognition", "attributes"])
def test_double_inputs_are_not_rounded_to_float32_before_inference(kind):
    client = make_client(kind)
    client.model.double()
    images = np.full((1, 2, 4, 3), 1.0 + 2**-30, dtype=np.float64)

    actual = client.predict(images)
    expected = np.array([[1.25, 0.75]]) * (1.0 + 2**-30)
    if kind == "attributes":
        expected = expected[0]
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-14)


@pytest.mark.parametrize("kind", ["recognition", "attributes"])
def test_parameterless_models_keep_float32_inputs(kind):
    client = make_client(kind)
    client.model = torch.nn.Sequential(torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(1))
    images = np.full((2, 2, 4, 3), 0.25, dtype=np.float64)

    actual = client.predict(images)
    assert actual.dtype == np.float32
    np.testing.assert_array_equal(actual, np.full((2, 3), 0.25))
