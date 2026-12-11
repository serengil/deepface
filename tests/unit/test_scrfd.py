# 3rd party dependencies
import cv2
import numpy as np
import pytest

# project dependencies
from deepface import DeepFace
from deepface.models.face_detection.onnx.Scrfd import ScrfdClient, nms


@pytest.fixture(scope="module", name="client")
def fixture_client() -> ScrfdClient:
    return ScrfdClient()


def test_scrfd_finds_a_single_face_with_person_relative_landmarks(client):
    img = cv2.imread("dataset/img1.jpg")
    faces = client.detect_faces(img)

    assert len(faces) == 1
    face = faces[0]
    assert 0 <= face.x < img.shape[1] and 0 <= face.y < img.shape[0]
    assert face.w > 0 and face.h > 0
    assert 0.5 <= face.confidence <= 1.0
    # right eye is the right eye of the person, so it lies on the left side of the image
    assert face.left_eye[0] > face.right_eye[0]
    assert face.mouth_left[0] > face.mouth_right[0]
    # eyes are above the nose, the nose is above the mouth
    assert max(face.left_eye[1], face.right_eye[1]) < face.nose[1]
    assert face.nose[1] < min(face.mouth_left[1], face.mouth_right[1])
    for point in [face.left_eye, face.right_eye, face.nose, face.mouth_left, face.mouth_right]:
        assert all(isinstance(coordinate, int) for coordinate in point)


def test_scrfd_finds_both_faces_of_a_couple(client):
    faces = client.detect_faces(cv2.imread("dataset/couple.jpg"))
    assert len(faces) == 2


def test_scrfd_maps_boxes_back_to_the_original_scale(client):
    img = cv2.imread("dataset/img1.jpg")
    original = client.detect_faces(img)[0]
    enlarged = client.detect_faces(cv2.resize(img, (img.shape[1] * 2, img.shape[0] * 2)))[0]

    # the graph always sees a 640 input, so doubling the image doubles the box
    assert enlarged.x == pytest.approx(original.x * 2, abs=6)
    assert enlarged.w == pytest.approx(original.w * 2, abs=6)


@pytest.mark.parametrize("shape", [(480, 640, 3), (900, 300, 3), (23, 37, 3)])
def test_scrfd_returns_nothing_for_an_empty_image(client, shape):
    assert client.detect_faces(np.zeros(shape, dtype=np.uint8)) == []


def test_scrfd_threshold_is_configurable(client, monkeypatch):
    img = cv2.imread("dataset/img1.jpg")
    monkeypatch.setenv("SCRFD_THRESHOLD", "0.9999")
    assert client.detect_faces(img) == []


def test_nms_keeps_the_best_of_overlapping_boxes():
    detections = np.array(
        [[0, 0, 10, 10, 0.9], [1, 1, 11, 11, 0.8], [50, 50, 60, 60, 0.7]], dtype=np.float32
    )
    assert nms(detections, 0.4) == [0, 2]


def test_scrfd_is_available_as_a_detector_backend():
    face_objs = DeepFace.extract_faces(img_path="dataset/img1.jpg", detector_backend="scrfd")
    assert len(face_objs) == 1
    facial_area = face_objs[0]["facial_area"]
    assert facial_area["left_eye"][0] > facial_area["right_eye"][0]
    assert face_objs[0]["confidence"] > 0.5
