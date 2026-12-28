"""Confidence of the opencv detector must grow with the certainty of the cascade."""

# built-in dependencies
import os
from types import SimpleNamespace

# 3rd party dependencies
import numpy as np
import pytest

# project dependencies
from deepface import DeepFace
from deepface.models.face_detection.opencv.OpenCv import OpenCvClient

DATASET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")


def test_cascade_scores_are_scaled_to_confidences(monkeypatch):
    scores = [15.36, 9.0, 1.5, -0.54]
    boxes = [[2, 2, 4, 4]] * len(scores)
    monkeypatch.setattr(
        OpenCvClient,
        "build_model",
        lambda self: {
            "face_detector": SimpleNamespace(
                detectMultiScale3=lambda *_args, **_kwargs: (boxes, [], scores)
            ),
            "eye_detector": SimpleNamespace(detectMultiScale=lambda *_args: []),
        },
    )

    faces = OpenCvClient().detect_faces(np.zeros((16, 16, 3), dtype=np.uint8))

    assert [face.confidence for face in faces] == pytest.approx([1.0, 0.9, 0.15, 0.0])


def test_real_face_is_more_confident_than_false_positive():
    # opencv finds the face and a small pattern on the clothes in this image
    img_path = os.path.join(DATASET, "img26.jpg")
    faces = DeepFace.extract_faces(img_path=img_path, detector_backend="opencv")
    faces = sorted(faces, key=lambda face: face["facial_area"]["w"])

    assert len(faces) == 2
    assert faces[1]["confidence"] > faces[0]["confidence"]
