"""Dlib's inclusive rectangles retain every visible pixel during extraction."""

from types import SimpleNamespace

import numpy as np
import pytest

from deepface.models.face_detection.external.Dlib import DlibClient
from deepface.modules import detection


@pytest.mark.parametrize(
    "left,top,right,bottom",
    [
        (3, 4, 8, 10),
        (0, 0, 19, 19),
        (19, 19, 19, 19),
        (-4, 3, 8, 10),
        (3, -4, 8, 10),
        (-4, -4, 8, 10),
        (-4, -4, 24, 24),
        (3, 4, 25, 26),
    ],
)
def test_dlib_crops_include_visible_right_and_bottom_edges(monkeypatch, left, top, right, bottom):
    image = np.arange(20 * 20 * 3, dtype=np.uint8).reshape(20, 20, 3)
    rectangle = SimpleNamespace(
        left=lambda: left,
        top=lambda: top,
        right=lambda: right,
        bottom=lambda: bottom,
    )
    shape = SimpleNamespace(part=lambda index: SimpleNamespace(x=index + 2, y=5))
    client = DlibClient.__new__(DlibClient)
    client.model = {
        "face_detector": SimpleNamespace(run=lambda img, upsample: ([rectangle], [0.8], [0])),
        "sp": lambda img, rect: shape,
    }
    monkeypatch.setattr(detection.modeling, "build_model", lambda **kwargs: client)

    faces = detection.extract_faces(
        img_path=image,
        detector_backend="dlib",
        align=False,
        color_face="bgr",
        normalize_face=False,
    )

    expected = image[max(0, top) : min(20, bottom + 1), max(0, left) : min(20, right + 1)]
    assert len(faces) == 1
    np.testing.assert_array_equal(faces[0]["face"], expected)
    assert faces[0]["facial_area"] == {
        "x": max(0, left),
        "y": max(0, top),
        "w": expected.shape[1],
        "h": expected.shape[0],
        "left_eye": (2, 5),
        "right_eye": (4, 5),
    }
    assert faces[0]["confidence"] == 0.8
