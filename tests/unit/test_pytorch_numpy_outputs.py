from typing import Any

import numpy as np
from numpy.typing import NDArray
import pytest

torch = pytest.importorskip("torch")

from deepface.models.demography.pytorch.TorchDemography import TorchDemography
from deepface.models.facial_recognition.pytorch.TorchFacialRecognition import (
    TorchFacialRecognition,
)


class AttributeClient(TorchDemography):
    def predict(self, img: NDArray[Any]) -> NDArray[Any]:
        return self._predict_internal(self._preprocess_batch_or_single_input(img))


class OutputDtype(torch.nn.Module):
    def __init__(self, dtype: torch.dtype) -> None:
        super().__init__()
        self.dtype = dtype

    def forward(self, tensor: torch.Tensor) -> torch.Tensor:
        return tensor.to(self.dtype)


def make_client(kind: str, dtype: torch.dtype = torch.float32):
    client = TorchFacialRecognition() if kind == "recognition" else AttributeClient()
    client.model_name = "test"
    client.device = torch.device("cpu")
    linear = torch.nn.Linear(12, 4, bias=False)
    with torch.no_grad():
        linear.weight.copy_(torch.arange(48).reshape(4, 12) / 64)
    client.model = torch.nn.Sequential(torch.nn.Flatten(), linear).eval()
    if dtype != torch.float32:
        client.model.append(OutputDtype(dtype))
    return client


@pytest.mark.parametrize("kind", ["recognition", "attributes"])
@pytest.mark.parametrize("batch_size", [1, 3])
def test_bfloat16_autocast_returns_predictions(kind: str, batch_size: int) -> None:
    images = (
        np.arange(batch_size * 12, dtype=np.float32).reshape(batch_size, 2, 2, 3) / 16
    )
    flat = images.transpose(0, 3, 1, 2).reshape(batch_size, 12)
    expected = flat @ (np.arange(48).reshape(4, 12) / 64).T
    client = make_client(kind)

    with torch.autocast("cpu", dtype=torch.bfloat16):
        raw = client.predict(images)
        result = client.forward(images) if kind == "recognition" else raw

    assert raw.dtype == np.float32
    if batch_size == 1:
        expected = expected[0]
    np.testing.assert_allclose(result, expected, rtol=0.008, atol=0.008)


@pytest.mark.parametrize("kind", ["recognition", "attributes"])
@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize(
    "torch_dtype,numpy_dtype",
    [
        (torch.float16, np.float16),
        (torch.float32, np.float32),
        (torch.float64, np.float64),
    ],
)
def test_numpy_supported_output_dtypes_are_preserved(
    kind: str, batch_size: int, torch_dtype: torch.dtype, numpy_dtype: Any
) -> None:
    images = np.ones((batch_size, 2, 2, 3), dtype=np.float32)
    client = make_client(kind, torch_dtype)
    result = client.predict(images)

    expected = (np.arange(48).reshape(4, 12) / 64).sum(axis=1)
    if kind == "recognition" or batch_size > 1:
        expected = np.tile(expected, (batch_size, 1))
    assert result.dtype == numpy_dtype
    np.testing.assert_allclose(result, expected, rtol=0, atol=0)
