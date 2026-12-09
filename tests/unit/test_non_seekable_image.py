"""Decode real binary streams without taking ownership of the caller's handle."""

import io
import os
from contextlib import contextmanager

import cv2
import numpy as np
import pytest

from deepface.commons import image_utils


@contextmanager
def image_pipe(contents, buffering):
    read_fd, write_fd = os.pipe()
    with os.fdopen(read_fd, "rb", buffering=buffering) as reader:
        with os.fdopen(write_fd, "wb") as writer:
            # These tiny fixtures fit in a pipe before the reader starts.
            assert len(contents) < 512
            writer.write(contents)
        yield reader


@pytest.fixture
def encoded_image():
    pixels = np.array([[[0, 0, 255], [12, 34, 56]], [[255, 0, 0], [0, 255, 0]]], dtype=np.uint8)
    success, encoded = cv2.imencode(".png", pixels)
    assert success
    return pixels, encoded.tobytes()


@pytest.mark.parametrize("buffering", [0, -1], ids=["raw", "buffered"])
def test_pipe_image_preserves_pixels_and_caller_handle(encoded_image, buffering):
    pixels, contents = encoded_image
    with image_pipe(contents, buffering) as source:
        assert not source.seekable()
        image, name = image_utils.load_image(source)

        np.testing.assert_array_equal(image, pixels)
        assert name == "io object"
        assert not source.closed


@pytest.mark.parametrize("buffering", [0, -1], ids=["raw", "buffered"])
def test_invalid_pipe_image_reports_decode_error_and_keeps_handle_open(buffering):
    with image_pipe(b"not an image", buffering) as source:
        with pytest.raises(ValueError, match="Failed to decode image"):
            image_utils.load_image(source)

        assert not source.closed


@pytest.mark.parametrize("source_type", ["memory", "file"])
def test_seekable_image_is_rewound_and_kept_open(encoded_image, tmp_path, source_type):
    pixels, contents = encoded_image
    path = tmp_path / "image.png"
    path.write_bytes(contents)
    source = io.BytesIO(contents) if source_type == "memory" else path.open("rb")
    with source:
        source.read(8)
        image, name = image_utils.load_image(source)

        np.testing.assert_array_equal(image, pixels)
        assert name == "io object"
        assert not source.closed
