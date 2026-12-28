"""Undecodable local and web images must raise a decode error instead of returning None."""

# pylint: disable=unused-argument

# built-in dependencies
import io
from unittest.mock import Mock

# 3rd party dependencies
import cv2
import numpy as np
import pytest
import requests

# project dependencies
from deepface import DeepFace
from deepface.commons import image_utils
from deepface.modules import modeling


def truncated_jpeg() -> bytes:
    pixels = np.array([[[12, 34, 56], [255, 0, 0]]], dtype=np.uint8)
    encoded, contents = cv2.imencode(".jpg", pixels)
    assert encoded
    return contents.tobytes()[:8]


@pytest.fixture(name="dummy_model")
def fixture_dummy_model(monkeypatch):
    class DummyModel:  # pylint: disable=too-few-public-methods
        input_shape = (112, 112)
        output_shape = 2

        def forward(self, images):
            return [[0.0, 1.0] for _ in range(len(images))]

    monkeypatch.setattr(modeling, "build_model", lambda **kwargs: DummyModel())


@pytest.mark.parametrize(
    "contents",
    [b"", b"this is not an image", truncated_jpeg()],
    ids=["empty", "text", "truncated-jpeg-header"],
)
def test_corrupt_local_image_raises_decode_error(tmp_path, contents):
    path = tmp_path / "corrupt.jpg"
    path.write_bytes(contents)

    with pytest.raises(ValueError, match="Failed to decode image"):
        image_utils.load_image(str(path))


def test_represent_skip_reports_decode_error_for_corrupt_path(tmp_path, dummy_model):
    path = tmp_path / "corrupt.jpg"
    path.write_bytes(b"this is not an image")

    with pytest.raises(ValueError, match="Failed to decode image"):
        DeepFace.represent(str(path), model_name="SFace", detector_backend="skip")


def http_response_with_body(body: bytes) -> requests.Response:
    response = requests.Response()
    response.status_code = 200
    response.url = "https://example.com/image.jpg"
    response.raw = io.BytesIO(body)
    return response


def test_http_non_image_body_raises_decode_error_and_closes_response(monkeypatch):
    response = http_response_with_body(b"<html>this is not an image</html>")
    monkeypatch.setattr(image_utils.requests, "get", Mock(return_value=response))

    with pytest.raises(ValueError, match="Failed to decode image"):
        image_utils.load_image_from_web(response.url)

    assert response.raw.closed


def test_represent_skip_reports_decode_error_for_non_image_url(monkeypatch, dummy_model):
    response = http_response_with_body(b"<html>this is not an image</html>")
    monkeypatch.setattr(image_utils.requests, "get", Mock(return_value=response))

    with pytest.raises(ValueError, match="Failed to decode image"):
        DeepFace.represent(response.url, model_name="SFace", detector_backend="skip")
