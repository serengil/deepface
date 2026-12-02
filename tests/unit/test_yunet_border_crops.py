"""YuNet border proposals must keep their right and bottom endpoints when clipped."""

from unittest.mock import Mock

import numpy as np
import pytest

from deepface import DeepFace
from deepface.models.face_detection.onnx.YuNet import YuNetClient
from deepface.modules import modeling


def yunet_proposal(monkeypatch, box):
    client = YuNetClient.__new__(YuNetClient)
    client.forward = Mock(
        return_value=np.array([list(box) + [30, 50, 60, 50, 45, 70, 30, 90, 60, 90, 0.99]])
    )
    monkeypatch.setattr(modeling, "build_model", lambda **kwargs: client)
    return client


@pytest.mark.parametrize("scale", [1, 1.5])
@pytest.mark.parametrize(
    "box",
    [
        (-20, 30, 100, 80),
        (20, -15, 100, 80),
        (-20, -15, 100, 80),
        (-13, 31, 190, 80),
        (20, 30, 100, 80),
        (600, 440, 100, 80),
    ],
)
def test_yunet_crops_intersect_original_image(monkeypatch, scale, box):
    yunet_proposal(monkeypatch, box)
    height, width = int(480 * scale), int(640 * scale)
    image = np.arange(height * width * 3, dtype=np.uint8).reshape(height, width, 3)

    faces = DeepFace.extract_faces(
        image, detector_backend="yunet", align=False, color_face="bgr", normalize_face=False
    )

    # Intersect the decoded box in the original image's pixel grid. In particular,
    # clipping the left/top cannot move the right/bottom edge further into the image.
    x, y, w, h = (int(value * scale) for value in box)
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(width, x + w), min(height, y + h)
    assert len(faces) == 1
    np.testing.assert_array_equal(faces[0]["face"], image[y1:y2, x1:x2])
    assert faces[0]["facial_area"] == {
        "x": x1,
        "y": y1,
        "w": x2 - x1,
        "h": y2 - y1,
        "left_eye": (int(60 * scale), int(50 * scale)),
        "right_eye": (int(30 * scale), int(50 * scale)),
    }
    assert faces[0]["confidence"] == 0.99


@pytest.mark.parametrize(
    "box",
    [
        (-100, 20, 50, 50),
        (20, -100, 50, 50),
        (650, 20, 50, 50),
        (20, 490, 50, 50),
        (20, 30, 0, 50),
        (20, 30, 50, 0),
        (-50, 30, -10, 50),
    ],
)
def test_yunet_empty_intersection_does_not_create_a_face(monkeypatch, box):
    yunet_proposal(monkeypatch, box)
    assert (
        DeepFace.extract_faces(
            np.zeros((480, 640, 3), np.uint8),
            detector_backend="yunet",
            align=False,
            enforce_detection=False,
        )
        == []
    )
