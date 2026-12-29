"""Images of any dtype must give the same faces as uint8 images."""

# built-in dependencies
import os
from types import SimpleNamespace

# 3rd party dependencies
import cv2
import numpy as np
import pytest

# project dependencies
from deepface.models.Detector import FacialAreaRegion
from deepface.modules import detection

DATASET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")


@pytest.fixture(scope="module", name="img")
def fixture_img():
    return cv2.imread(os.path.join(DATASET, "img11.jpg"))


def assert_same_face(actual, expected):
    assert len(actual) == len(expected) == 1
    assert actual[0]["facial_area"] == expected[0]["facial_area"]
    np.testing.assert_array_equal(actual[0]["face"], expected[0]["face"])


@pytest.mark.parametrize("align", [True, False])
@pytest.mark.parametrize("dtype", ["float32", "float64", "int64"])
def test_opencv_detector_finds_the_same_face(img, dtype, align):
    expected = detection.extract_faces(img, detector_backend="opencv", align=align)
    actual = detection.extract_faces(img.astype(dtype), detector_backend="opencv", align=align)

    assert_same_face(actual, expected)


@pytest.mark.parametrize("dtype", ["float32", "float64", "int64"])
def test_aligned_face_of_other_detectors_is_the_same(img, dtype, monkeypatch):
    # img is extended by half of its size on each side before the detection
    face = FacialAreaRegion(
        x=428, y=488, w=353, h=353, left_eye=(672, 647), right_eye=(548, 611), confidence=0.9
    )
    detector = SimpleNamespace(detect_faces=lambda _img: [face])
    monkeypatch.setattr(detection.modeling, "build_model", lambda **_kwargs: detector)

    expected = detection.extract_faces(img, detector_backend="retinaface")
    actual = detection.extract_faces(img.astype(dtype), detector_backend="retinaface")

    assert_same_face(actual, expected)


def test_values_out_of_range_are_clipped(img):
    brightened = img * 1.3 - 20
    assert brightened.min() < 0 and brightened.max() > 255

    expected = detection.extract_faces(np.clip(brightened, 0, 255).astype(np.uint8))
    actual = detection.extract_faces(brightened)

    assert_same_face(actual, expected)


def test_normalized_images_are_not_changed(img, monkeypatch):
    normalized = img / 255
    face = FacialAreaRegion(
        x=128, y=88, w=353, h=353, left_eye=(372, 247), right_eye=(248, 211), confidence=0.9
    )
    detector = SimpleNamespace(detect_faces=lambda _img: [face])
    monkeypatch.setattr(detection.modeling, "build_model", lambda **_kwargs: detector)

    actual = detection.extract_faces(
        normalized, detector_backend="retinaface", align=False, color_face="bgr"
    )

    np.testing.assert_array_equal(actual[0]["face"], normalized[88:441, 128:481])
