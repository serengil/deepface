"""GhostFaceNet convolution padding preserves TensorFlow SAME semantics."""

import copy
import math

import pytest

torch = pytest.importorskip("torch")
from torch.nn import functional as F

from deepface.models.facial_recognition.pytorch.GhostFaceNet import ConvBn


@pytest.fixture(scope="module", autouse=True)
def single_threaded_convolutions():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def explicit_padding_forward(layer, image, kernel, stride, pad_same):
    if pad_same:
        height, width = image.shape[-2:]
        pad_height = max((math.ceil(height / stride) - 1) * stride + kernel - height, 0)
        pad_width = max((math.ceil(width / stride) - 1) * stride + kernel - width, 0)
        image = F.pad(
            image,
            (
                pad_width // 2,
                pad_width - pad_width // 2,
                pad_height // 2,
                pad_height - pad_height // 2,
            ),
        )
    output = F.conv2d(
        image,
        layer.conv.weight,
        stride=stride,
        groups=layer.conv.groups,
    )
    output = layer.bn(output)
    return layer.prelu(output) if layer.prelu is not None else output


@pytest.mark.parametrize("depthwise", [False, True])
@pytest.mark.parametrize("activation", [False, True])
@pytest.mark.parametrize(
    "kernel,stride,pad_same,height,width",
    [
        (1, 1, True, 9, 12),
        (3, 1, True, 10, 11),
        (5, 1, True, 9, 12),
        (2, 1, True, 10, 11),
        (4, 1, True, 9, 12),
        (3, 2, True, 9, 12),
        (5, 2, True, 10, 11),
        (1, 2, True, 9, 12),
        (3, 1, False, 10, 11),
        (5, 2, False, 9, 12),
    ],
)
def test_conv_bn_matches_explicit_padding(
    depthwise, activation, kernel, stride, pad_same, height, width
):
    torch.manual_seed(3011)
    layer = ConvBn(
        4,
        4,
        kernel,
        stride=stride,
        depthwise=depthwise,
        activation=activation,
        pad_same=pad_same,
    ).eval()
    reference = copy.deepcopy(layer)
    image = torch.randn(2, 4, height, width).to(memory_format=torch.channels_last)
    before = image.clone()

    with torch.no_grad():
        expected = explicit_padding_forward(reference, image, kernel, stride, pad_same)
        actual = layer(image)

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(image, before, rtol=0, atol=0)
    assert layer.state_dict().keys() == reference.state_dict().keys()


@pytest.mark.parametrize(
    "kernel,depthwise", [(1, False), (3, False), (3, True), (5, True)]
)
def test_conv_bn_matches_explicit_padding_gradients(kernel, depthwise):
    torch.manual_seed(3012)
    layer = ConvBn(4, 4, kernel, depthwise=depthwise).double().train()
    reference = copy.deepcopy(layer)
    image = torch.randn(2, 4, 9, 12, dtype=torch.float64, requires_grad=True)
    reference_image = image.detach().clone().requires_grad_()

    actual = layer(image)
    expected = explicit_padding_forward(reference, reference_image, kernel, 1, True)
    actual.square().sum().backward()
    expected.square().sum().backward()

    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-10)
    torch.testing.assert_close(image.grad, reference_image.grad, rtol=1e-9, atol=1e-9)
    for parameter, reference_parameter in zip(
        layer.parameters(), reference.parameters()
    ):
        torch.testing.assert_close(
            parameter.grad, reference_parameter.grad, rtol=1e-9, atol=1e-9
        )
    torch.testing.assert_close(layer.bn.running_mean, reference.bn.running_mean)
    torch.testing.assert_close(layer.bn.running_var, reference.bn.running_var)
