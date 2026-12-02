"""Local-layer batching must preserve weights, values, gradients and graph export."""

import pytest

torch = pytest.importorskip("torch")

from deepface.models.facial_recognition.pytorch import FbDeepFace


def unchunked(layer, x):
    patches = torch.nn.functional.unfold(x, kernel_size=layer.kernel_size, stride=layer.stride)
    result = torch.einsum("npl,lfp->nfl", patches, layer.weight)
    return result.reshape(x.shape[0], -1, layer.output_size, layer.output_size) + layer.bias


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("stride", [1, 2])
def test_chunked_local_layer_matches_values(monkeypatch, dtype, stride):
    torch.manual_seed(51)
    layer = FbDeepFace.LocallyConnected2d(2, 3, 9, 3, stride=stride).to(dtype)
    x = torch.randn(7, 2, 9, 9, dtype=dtype).to(memory_format=torch.channels_last)
    monkeypatch.setattr(FbDeepFace, "MAX_LOCAL_PATCH_BYTES", 4096, raising=False)
    with torch.no_grad():
        torch.testing.assert_close(layer(x), unchunked(layer, x))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_chunked_local_layer_preserves_gradients(monkeypatch, dtype):
    torch.manual_seed(52)
    layer = FbDeepFace.LocallyConnected2d(2, 3, 9, 3).to(dtype)
    x = torch.randn(7, 2, 9, 9, dtype=dtype, requires_grad=True)
    monkeypatch.setattr(FbDeepFace, "MAX_LOCAL_PATCH_BYTES", 4096, raising=False)
    actual = layer(x)
    expected = unchunked(layer, x)
    grad = torch.randn_like(actual)
    parameters = (x, layer.weight, layer.bias)
    actual_grads = torch.autograd.grad(actual, parameters, grad)
    expected_grads = torch.autograd.grad(expected, parameters, grad)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads):
        torch.testing.assert_close(actual_grad, expected_grad)


def test_l4_unfold_memory_stays_bounded(monkeypatch):
    torch.manual_seed(53)
    layer = FbDeepFace.LocallyConnected2d(16, 16, 63, 9)
    x = torch.randn(5, 16, 63, 63)
    original_unfold = torch.nn.functional.unfold
    allocation_bytes = []

    def record_unfold(*args, **kwargs):
        result = original_unfold(*args, **kwargs)
        allocation_bytes.append(result.numel() * result.element_size())
        return result

    with torch.no_grad():
        expected = unchunked(layer, x)
        monkeypatch.setattr(torch.nn.functional, "unfold", record_unfold)
        actual = layer(x)
    torch.testing.assert_close(actual, expected)
    assert len(allocation_bytes) > 1
    assert max(allocation_bytes) <= FbDeepFace.MAX_LOCAL_PATCH_BYTES


def test_traced_local_layer_accepts_other_batch_sizes(monkeypatch):
    torch.manual_seed(54)
    layer = FbDeepFace.LocallyConnected2d(2, 3, 9, 3).eval()
    monkeypatch.setattr(FbDeepFace, "MAX_LOCAL_PATCH_BYTES", 4096, raising=False)
    with torch.no_grad():
        traced = torch.jit.trace(layer, torch.randn(5, 2, 9, 9))
        x = torch.randn(7, 2, 9, 9)
        torch.testing.assert_close(traced(x), unchunked(layer, x))
