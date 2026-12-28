"""Detected crops and reported regions must agree at image boundaries."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from deepface.models.Detector import FacialAreaRegion
from deepface.models.face_detection.tf.MtCnn import MtCnnClient
from deepface.models.face_detection.opencv.OpenCv import OpenCvClient
from deepface.models.face_detection.opencv.Ssd import SsdClient
from deepface.modules import detection


@pytest.mark.parametrize(
    "x,y,w,h",
    [
        (-4, 3, 12, 10),
        (3, -4, 10, 12),
        (-4, -4, 12, 12),
        (3, 4, 8, 9),
        (16, 3, 8, 10),
        (3, 16, 10, 8),
        (16, 16, 8, 8),
        (16, 3, 4, 10),
        (3, 16, 10, 4),
        (19, 3, 1, 10),
        (3, 19, 10, 1),
        (0, 0, 20, 20),
    ],
)
def test_mtcnn_boxes_are_cropped_to_visible_image(monkeypatch, x, y, w, h):
    img = np.arange(20 * 20 * 3, dtype=np.uint8).reshape(20, 20, 3)
    client = MtCnnClient.__new__(MtCnnClient)
    client.model = SimpleNamespace(
        detect_faces=lambda _: [
            {
                "box": (x, y, w, h),
                "confidence": 0.95,
                "keypoints": {"left_eye": (2, 5), "right_eye": (6, 5)},
            }
        ]
    )
    monkeypatch.setattr(detection.modeling, "build_model", lambda **kwargs: client)

    region = client.detect_faces(img)[0]
    face = detection.extract_face(
        facial_area=region,
        img=img,
        align=False,
        expand_percentage=0,
        width_border=0,
        height_border=0,
        detector_backend="mtcnn",
    )
    expected = img[max(0, y) : y + h, max(0, x) : x + w]
    np.testing.assert_array_equal(face.img, expected)

    faces = detection.extract_faces(
        img_path=img,
        detector_backend="mtcnn",
        align=False,
        color_face="bgr",
        normalize_face=False,
    )

    assert len(faces) == 1
    np.testing.assert_array_equal(faces[0]["face"], expected)
    assert faces[0]["facial_area"] == {
        "x": max(0, x),
        "y": max(0, y),
        "w": expected.shape[1],
        "h": expected.shape[0],
        "left_eye": (6, 5),
        "right_eye": (2, 5),
    }


def test_ssd_negative_box_uses_visible_face_and_real_eye_fallback(monkeypatch):
    img = np.arange(20 * 20 * 3, dtype=np.uint8).reshape(20, 20, 3)
    monkeypatch.setattr(SsdClient, "build_model", lambda self: Mock())
    client = SsdClient()
    client.model.forward.return_value = np.array(
        [[[[0, 1, 0.95, -0.2, 0.15, 0.4, 0.65]]]], dtype=np.float32
    )
    monkeypatch.setattr(OpenCvClient, "build_model", lambda self: {"eye_detector": Mock()})
    eye_detector = OpenCvClient()
    eye_detector.model["eye_detector"].detectMultiScale.return_value = []
    monkeypatch.setattr(
        detection.modeling,
        "build_model",
        lambda task, model_name: client if model_name == "ssd" else eye_detector,
    )

    faces = detection.extract_faces(
        img_path=img,
        detector_backend="ssd",
        align=False,
        color_face="bgr",
        normalize_face=False,
    )

    assert len(faces) == 1
    np.testing.assert_array_equal(faces[0]["face"], img[3:13, :8])
    assert faces[0]["facial_area"] == {
        "x": 0,
        "y": 3,
        "w": 8,
        "h": 10,
        "left_eye": None,
        "right_eye": None,
    }


def test_default_alignment_restores_border_coordinates(monkeypatch):
    img = np.arange(20 * 20 * 3, dtype=np.uint8).reshape(20, 20, 3)
    client = MtCnnClient.__new__(MtCnnClient)

    def infer(padded_img):
        assert padded_img.shape == (40, 40, 3)
        return [
            {
                "box": (13, 14, 8, 9),
                "confidence": 0.95,
                "keypoints": {"left_eye": (12, 15), "right_eye": (16, 15)},
            }
        ]

    client.model = SimpleNamespace(detect_faces=infer)
    monkeypatch.setattr(detection.modeling, "build_model", lambda **kwargs: client)
    faces = detection.extract_faces(
        img_path=img,
        detector_backend="mtcnn",
        color_face="bgr",
        normalize_face=False,
    )

    np.testing.assert_array_equal(faces[0]["face"], img[4:13, 3:11])
    assert faces[0]["facial_area"] == {
        "x": 3,
        "y": 4,
        "w": 8,
        "h": 9,
        "left_eye": (6, 5),
        "right_eye": (2, 5),
    }


@pytest.mark.parametrize("left_eye,right_eye", [((6, 4), (2, 4)), ((6, 6), (2, 4))])
def test_alignment_of_negative_box_matches_visible_box(left_eye, right_eye):
    img = np.arange(20 * 20 * 3, dtype=np.uint8).reshape(20, 20, 3)
    kwargs = dict(
        img=img,
        align=True,
        expand_percentage=0,
        width_border=0,
        height_border=0,
        detector_backend="mtcnn",
    )
    expected = detection.extract_face(
        facial_area=FacialAreaRegion(
            x=0,
            y=0,
            w=8,
            h=10,
            left_eye=left_eye,
            right_eye=right_eye,
        ),
        **kwargs,
    )
    actual = detection.extract_face(
        facial_area=FacialAreaRegion(
            x=-4,
            y=-3,
            w=12,
            h=13,
            left_eye=left_eye,
            right_eye=right_eye,
        ),
        **kwargs,
    )

    np.testing.assert_array_equal(actual.img, expected.img)
    assert actual.facial_area == expected.facial_area


def test_in_bounds_expanded_box_keeps_existing_crop():
    img = np.arange(20 * 20 * 3, dtype=np.uint8).reshape(20, 20, 3)
    face = detection.extract_face(
        facial_area=FacialAreaRegion(x=4, y=5, w=8, h=8),
        img=img,
        align=False,
        expand_percentage=50,
        width_border=0,
        height_border=0,
        detector_backend="opencv",
    )

    np.testing.assert_array_equal(face.img, img[3:15, 2:14])
    assert (
        face.facial_area.x,
        face.facial_area.y,
        face.facial_area.w,
        face.facial_area.h,
    ) == (
        2,
        3,
        12,
        12,
    )


@pytest.mark.parametrize("align", [False, True])
@pytest.mark.parametrize(
    "x,y,w,h", [(-10, 3, 5, 10), (3, -10, 10, 5), (25, 3, 5, 10), (3, 25, 10, 5)]
)
def test_fully_outside_boxes_have_empty_crops_and_nonnegative_sizes(align, x, y, w, h):
    img = np.arange(20 * 20 * 3, dtype=np.uint8).reshape(20, 20, 3)
    face = detection.extract_face(
        facial_area=FacialAreaRegion(x=x, y=y, w=w, h=h),
        img=img,
        align=align,
        expand_percentage=0,
        width_border=0,
        height_border=0,
        detector_backend="opencv",
    )

    assert face.img.size == 0
    assert face.facial_area.w >= 0
    assert face.facial_area.h >= 0
    assert face.facial_area.w == 0 or face.facial_area.h == 0


@pytest.mark.parametrize(
    "box,expected_box",
    [
        ((-10, 13, 5, 10), (-10, 3, 0, 10)),
        ((13, -10, 10, 5), (3, -10, 10, 0)),
        ((45, 13, 5, 10), (35, 3, 0, 10)),
        ((13, 45, 10, 5), (3, 35, 10, 0)),
    ],
)
def test_default_alignment_restores_outside_boxes_after_padding(
    monkeypatch, box, expected_box
):
    img = np.arange(20 * 20 * 3, dtype=np.uint8).reshape(20, 20, 3)
    client = MtCnnClient.__new__(MtCnnClient)

    def infer(padded_img):
        assert padded_img.shape == (40, 40, 3)
        np.testing.assert_array_equal(padded_img[10:30, 10:30], img[:, :, ::-1])
        assert not padded_img[:10].any()
        return [
            {
                "box": box,
                "confidence": 0.95,
                "keypoints": {"left_eye": (12, 15), "right_eye": (16, 15)},
            }
        ]

    client.model = SimpleNamespace(detect_faces=infer)
    monkeypatch.setattr(detection.modeling, "build_model", lambda **kwargs: client)

    faces = detection.detect_faces(detector_backend="mtcnn", img=img)

    assert len(faces) == 1
    face = faces[0]
    assert face.img.size == 0
    area = face.facial_area
    assert (area.x, area.y, area.w, area.h) == expected_box
    assert area.left_eye == (6, 5)
    assert area.right_eye == (2, 5)
    assert (
        detection.extract_faces(
            img_path=img, detector_backend="mtcnn", enforce_detection=False
        )
        == []
    )


@pytest.mark.parametrize("height,width", [(20, 30), (1, 20), (20, 1), (1, 1)])
def test_skip_reports_the_complete_image_region(height, width):
    img = np.arange(height * width * 3, dtype=np.uint8).reshape(height, width, 3)

    faces = detection.extract_faces(
        img_path=img,
        detector_backend="skip",
        color_face="bgr",
        normalize_face=False,
    )

    assert len(faces) == 1
    np.testing.assert_array_equal(faces[0]["face"], img)
    area = faces[0]["facial_area"]
    assert (area["x"], area["y"], area["w"], area["h"]) == (0, 0, width, height)


@pytest.mark.parametrize(
    "box",
    [(16, 3, 8, 10), (3, 16, 10, 8), (16, 16, 8, 8), (19, 19, 1, 1), (0, 0, 20, 20)],
)
def test_antispoofing_receives_the_visible_crop_region(monkeypatch, box):
    img = np.arange(20 * 20 * 3, dtype=np.uint8).reshape(20, 20, 3)
    detector = MtCnnClient.__new__(MtCnnClient)
    detector.model = SimpleNamespace(
        detect_faces=lambda _: [
            {
                "box": box,
                "confidence": 0.95,
                "keypoints": {"left_eye": (2, 5), "right_eye": (6, 5)},
            }
        ]
    )
    antispoof_model = Mock()
    antispoof_model.analyze.return_value = (True, 0.9)
    monkeypatch.setattr(
        detection.modeling,
        "build_model",
        lambda task, model_name: antispoof_model if task == "spoofing" else detector,
    )

    faces = detection.extract_faces(
        img_path=img,
        detector_backend="mtcnn",
        align=False,
        color_face="bgr",
        normalize_face=False,
        anti_spoofing=True,
    )

    x, y, w, h = box
    expected = img[y : y + h, x : x + w]
    assert len(faces) == 1
    np.testing.assert_array_equal(faces[0]["face"], expected)
    area = faces[0]["facial_area"]
    assert (area["x"], area["y"], area["w"], area["h"]) == (
        x,
        y,
        expected.shape[1],
        expected.shape[0],
    )
    antispoof_model.analyze.assert_called_once()
    assert antispoof_model.analyze.call_args.kwargs["img"] is img
    assert antispoof_model.analyze.call_args.kwargs["facial_area"] == (
        x,
        y,
        expected.shape[1],
        expected.shape[0],
    )
    assert faces[0]["is_real"] is True
    assert faces[0]["antispoof_score"] == 0.9


@pytest.mark.parametrize("height,width", [(20, 30), (1, 1)])
def test_opencv_no_face_fallback_reports_the_complete_image_region(height, width):
    img = np.zeros((height, width, 3), dtype=np.uint8)

    faces = detection.extract_faces(
        img_path=img,
        detector_backend="opencv",
        enforce_detection=False,
        align=False,
        color_face="bgr",
        normalize_face=False,
    )

    assert len(faces) == 1
    np.testing.assert_array_equal(faces[0]["face"], img)
    area = faces[0]["facial_area"]
    assert (area["x"], area["y"], area["w"], area["h"]) == (0, 0, width, height)


@pytest.mark.parametrize(
    "box,expected_area",
    [
        # bordered-image coordinates; the 20x20 image sits at [10, 30) after padding
        ((5, 14, 10, 9), (0, 4, 5, 9)),
        ((14, 5, 9, 10), (4, 0, 9, 5)),
        ((5, 5, 10, 10), (0, 0, 5, 5)),
        ((26, 14, 10, 9), (16, 4, 4, 9)),
    ],
)
def test_default_alignment_clips_reported_area_to_the_image(monkeypatch, box, expected_area):
    img = np.arange(20 * 20 * 3, dtype=np.uint8).reshape(20, 20, 3)
    x, y, _, _ = box
    client = MtCnnClient.__new__(MtCnnClient)
    client.model = SimpleNamespace(
        detect_faces=lambda _: [
            {
                "box": box,
                "confidence": 0.95,
                "keypoints": {"left_eye": (x + 6, y + 3), "right_eye": (x + 2, y + 3)},
            }
        ]
    )
    monkeypatch.setattr(detection.modeling, "build_model", lambda **kwargs: client)

    faces = detection.extract_faces(
        img_path=img,
        detector_backend="mtcnn",
        color_face="bgr",
        normalize_face=False,
    )

    area = faces[0]["facial_area"]
    assert (area["x"], area["y"], area["w"], area["h"]) == expected_area
    assert area["x"] + area["w"] <= 20
    assert area["y"] + area["h"] <= 20


@pytest.mark.parametrize("box", [(2, 14, 5, 9), (32, 14, 5, 9)])
def test_default_alignment_skips_boxes_entirely_in_the_padding(monkeypatch, box):
    img = np.arange(20 * 20 * 3, dtype=np.uint8).reshape(20, 20, 3)
    x, y, _, _ = box
    client = MtCnnClient.__new__(MtCnnClient)
    client.model = SimpleNamespace(
        detect_faces=lambda _: [
            {
                "box": box,
                "confidence": 0.95,
                "keypoints": {"left_eye": (x + 4, y + 3), "right_eye": (x + 1, y + 3)},
            }
        ]
    )
    monkeypatch.setattr(detection.modeling, "build_model", lambda **kwargs: client)

    faces = detection.extract_faces(
        img_path=img,
        detector_backend="mtcnn",
        align=True,
        enforce_detection=False,
    )

    assert faces == []


@pytest.mark.parametrize("angle", [46, 90, -90, 134, -134, 270])
def test_projected_box_of_a_sideways_face_becomes_upright(angle):
    x1, y1, x2, y2 = detection.project_facial_area(
        facial_area=(70, 80, 130, 120), angle=angle, size=(200, 200)
    )
    assert (x2 - x1, y2 - y1) == (40, 60)
    # the box was centered, so it stays centered
    assert ((x1 + x2) / 2, (y1 + y2) / 2) == (100, 100)


@pytest.mark.parametrize(
    "facial_area,angle",
    [
        # slightly tilted or upside down faces
        ((80, 70, 120, 130), 0),
        ((80, 70, 120, 130), 20),
        ((80, 70, 120, 130), -44),
        ((80, 70, 120, 130), 136),
        ((80, 70, 120, 130), 180),
        ((70, 80, 130, 120), 44),
        # already taller than wide, so the eyes do not agree with the box
        ((80, 70, 120, 130), 90),
        ((80, 70, 120, 130), -60),
    ],
)
def test_projected_box_keeps_its_size_otherwise(facial_area, angle):
    projected = detection.project_facial_area(facial_area=facial_area, angle=angle, size=(200, 200))
    assert projected == facial_area


@pytest.mark.parametrize("quarter_turns", [1, 2, 3])
def test_alignment_of_a_turned_face_matches_the_upright_crop(quarter_turns):
    # a face-like gradient, 40 wide and 60 tall, placed off center on a black image
    img = np.zeros((200, 240, 3), dtype=np.uint8)
    face_y, face_x = np.mgrid[:60, :40]
    img[50:110, 90:130] = np.stack([40 + 3 * face_y, 40 + 5 * face_x, 60 + 2 * face_y], axis=-1)

    def turn(x, y):
        # follow a point through np.rot90, which turns counterclockwise
        width, height = img.shape[1], img.shape[0]
        for _ in range(quarter_turns):
            x, y = y, width - x
            width, height = height, width
        return x, y

    corners = np.array([turn(90, 50), turn(130, 110)])
    x1, y1 = corners.min(axis=0).tolist()
    x2, y2 = corners.max(axis=0).tolist()

    face = detection.extract_face(
        facial_area=FacialAreaRegion(
            x=x1,
            y=y1,
            w=x2 - x1,
            h=y2 - y1,
            left_eye=turn(120, 70),
            right_eye=turn(100, 70),
            confidence=0.95,
        ),
        img=np.ascontiguousarray(np.rot90(img, quarter_turns)),
        align=True,
        expand_percentage=0,
        width_border=0,
        height_border=0,
        detector_backend="retinaface",
    )

    assert face.img.shape == (60, 40, 3)
    # rotating around a pixel corner may shift the crop by a pixel, so skip its edge
    difference = np.abs(face.img.astype(int) - img[50:110, 90:130].astype(int))
    assert difference[2:-2, 2:-2].max() <= 10
