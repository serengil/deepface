"""Resizing owns its output while preserving the model's float32 pixel values."""

import numpy as np
import pytest

from deepface.modules import preprocessing


@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float64])
@pytest.mark.parametrize("layout", ["contiguous", "fortran", "reversed", "readonly"])
def test_resize_preserves_every_byte_value_without_mutating_input(dtype, layout):
    values = np.arange(256, dtype=dtype).reshape(16, 16)
    image = np.stack([values, values.T, values[::-1]], axis=-1)
    if layout == "fortran":
        image = np.asfortranarray(image)
    elif layout == "reversed":
        image = image[::-1, :, ::-1]
    elif layout == "readonly":
        image.flags.writeable = False
    original = image.copy()
    expected = original.astype(np.float32) / np.float32(255)

    result = preprocessing.resize_image(image, target_size=(16, 16))

    assert result.shape == (1, 16, 16, 3)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result[0], expected)
    assert not np.shares_memory(image, result)
    result.fill(0)
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_resize_keeps_normalized_float_pixels_and_input_ownership(dtype):
    image = np.linspace(0, 1, 16 * 16 * 3, dtype=dtype).reshape(16, 16, 3)
    image.flags.writeable = False
    original = image.copy()

    result = preprocessing.resize_image(image, target_size=(16, 16))

    assert result.dtype == np.float32
    np.testing.assert_array_equal(result[0], original.astype(np.float32))
    assert not np.shares_memory(image, result)
    result.fill(1)
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize("dtype", [np.uint8, np.float32, np.float64])
def test_resizing_and_padding_keep_color_values(dtype):
    image = np.full((4, 8, 3), [32, 128, 224], dtype=dtype)
    original = image.copy()
    expected = np.zeros((1, 12, 16, 3), dtype=np.float32)
    expected[:, 2:10] = np.array([32, 128, 224], dtype=np.float32) / np.float32(255)

    result = preprocessing.resize_image(image, target_size=(12, 16))

    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, expected)
    np.testing.assert_array_equal(image, original)
