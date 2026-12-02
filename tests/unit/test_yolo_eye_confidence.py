"""Unreliable eye landmarks must not determine face alignment."""

from types import SimpleNamespace

import numpy as np
import pytest

from deepface.models.face_detection.onnx import Yolo as onnx_yolo
from deepface.models.face_detection.pytorch import Yolo as torch_yolo
from deepface.modules.detection import align_img_wrt_eyes


@pytest.mark.parametrize("backend", ["onnx", "pytorch"])
@pytest.mark.parametrize(
    "confidence", [(0.1, 0.9), (0.9, 0.1), (0.1, 0.1), (0.5, 0.9), (0.9, 0.5), (0.9, 0.9)]
)
@pytest.mark.parametrize("size", [320, 640])
def test_eye_visibility_is_preserved_for_alignment(backend, confidence, size):
    points = np.array(
        [
            [250, 250, confidence[0]],
            [390, 280, confidence[1]],
            [320, 320, 0.9],
            [280, 390, 0.9],
            [360, 390, 0.9],
        ],
        dtype=np.float32,
    )
    if backend == "onnx":
        prediction = np.concatenate(([320, 320, 240, 240, 0.95], points.ravel()))
        client = onnx_yolo.YoloDetectorClient.__new__(onnx_yolo.YoloDetectorClient)
        client.input_size = 640
        client.model = SimpleNamespace(
            get_inputs=lambda: [SimpleNamespace(name="images")],
            run=lambda *_: [prediction.astype(np.float32)[None, :, None]],
        )
    else:
        points[:, :2] *= size / 640
        result = SimpleNamespace(
            boxes=SimpleNamespace(
                xywh=np.array([[320, 320, 240, 240]]) * size / 640, conf=np.array([0.95])
            ),
            keypoints=SimpleNamespace(xy=points[None, :, :2], conf=points[None, :, 2]),
        )
        client = torch_yolo.YoloDetectorClient.__new__(torch_yolo.YoloDetectorClient)
        client.model = SimpleNamespace(predict=lambda *_, **__: [[result]])

    image = np.zeros((size, size, 3), dtype=np.uint8)
    face = client.detect_faces(image)[0]
    scale = size / 640
    assert face.right_eye == (
        (int(250 * scale), int(250 * scale)) if confidence[0] >= 0.5 else None
    )
    assert face.left_eye == ((int(390 * scale), int(280 * scale)) if confidence[1] >= 0.5 else None)
    if min(confidence) < 0.5:
        aligned, angle = align_img_wrt_eyes(image, face.left_eye, face.right_eye)
        assert aligned is image
        assert angle == 0


def test_coordinate_only_keypoints_keep_their_landmarks():
    result = SimpleNamespace(
        boxes=SimpleNamespace(xywh=np.array([[50, 50, 100, 100]]), conf=np.array([0.95])),
        keypoints=SimpleNamespace(xy=np.array([[[0, 20], [70, 20]]]), conf=None),
    )
    client = torch_yolo.YoloDetectorClient.__new__(torch_yolo.YoloDetectorClient)
    client.model = SimpleNamespace(predict=lambda *_, **__: [[result]])
    face = client.detect_faces(np.zeros((100, 100, 3), dtype=np.uint8))[0]
    assert face.right_eye == (0, 20)
    assert face.left_eye == (70, 20)
