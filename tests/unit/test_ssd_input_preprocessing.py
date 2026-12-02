"""Feed the published SSD model mean in BGR order without changing source pixels."""

# built-in dependencies
from unittest.mock import Mock

# third-party dependencies
import cv2
import numpy as np
import pytest

# project dependencies
from deepface.models.face_detection.opencv import Ssd


@pytest.mark.parametrize("shape", [(300, 300), (173, 521)])
@pytest.mark.parametrize("dtype", [np.uint8, np.float32])
def test_ssd_applies_published_bgr_mean(monkeypatch, shape, dtype):
    height, width = shape
    pixels = np.arange(height * width * 3, dtype=np.uint32).reshape(height, width, 3)
    img = (pixels % 256).astype(dtype)
    original = img.copy()

    network = Mock()
    network.forward.return_value = np.array([[[[0, 1, 0.99, 0.1, 0.2, 0.6, 0.7]]]])
    monkeypatch.setattr(Ssd.SsdClient, "build_model", lambda self: network)
    detector = Ssd.SsdClient()

    faces = detector.detect_faces(img)

    # OpenCV's models.yml specifies scale=1, mean=[104, 177, 123], rgb=false.
    resized = cv2.resize(original.astype(np.uint8), (300, 300)).astype(np.float32)
    expected = (resized - np.array([104, 177, 123], dtype=np.float32)).transpose(
        2, 0, 1
    )
    blob = network.setInput.call_args.args[0]
    assert blob.dtype == np.float32
    np.testing.assert_array_equal(blob, expected[np.newaxis])
    np.testing.assert_array_equal(img, original)
    assert len(faces) == 1
    assert faces[0].confidence == 0.99
