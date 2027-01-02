"""Empty input should give a decode error regardless of the image source."""

import io
from unittest.mock import Mock

import pytest
import requests

from deepface.commons import image_utils


@pytest.mark.parametrize("filename", ["empty.jpg", "ảnh.jpg"])
def test_empty_image_path(tmp_path, filename):
    path = tmp_path / filename
    path.touch()
    with pytest.raises(ValueError, match="Failed to decode image"):
        image_utils.load_image(path)


def test_empty_stream_stays_open():
    with io.BytesIO() as stream:
        with pytest.raises(ValueError, match="Failed to decode image"):
            image_utils.load_image(stream)
        assert not stream.closed


def test_empty_upload():
    upload = Mock()
    upload.read.return_value = b""
    with pytest.raises(ValueError, match="Failed to decode image"):
        image_utils.load_image_from_file_storage(upload)


def test_empty_response_closes_stream(monkeypatch):
    response = requests.Response()
    response.status_code = 200
    response.raw = io.BytesIO()
    monkeypatch.setattr(image_utils.requests, "get", Mock(return_value=response))
    with pytest.raises(ValueError, match="Failed to decode image"):
        image_utils.load_image_from_web("https://example.com/empty.jpg")
    assert response.raw.closed
