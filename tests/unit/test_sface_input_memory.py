# built-in dependencies
from types import SimpleNamespace

# 3rd party dependencies
import cv2
import numpy as np
import pytest

# project dependencies
from deepface.models.facial_recognition.onnx.SFace import SFaceClient


class RecordingSession:
    def __init__(self):
        self.inputs = []
        self.backing_bytes = []

    def get_inputs(self):
        return [SimpleNamespace(name="faces")]

    def run(self, output_names, inputs):
        assert output_names is None
        blob = inputs["faces"]
        owner = blob
        while isinstance(owner.base, np.ndarray):
            owner = owner.base
        self.backing_bytes.append(owner.nbytes)
        self.inputs.append(blob.copy())
        return [blob.mean(axis=(2, 3))]


def make_client():
    client = SFaceClient.__new__(SFaceClient)
    client.model = RecordingSession()
    return client


def test_sface_does_not_retain_a_converted_batch_for_single_image_inference():
    images = np.random.default_rng(7).random((8, 112, 112, 3), dtype=np.float32)
    client = make_client()

    result = client.predict(images)

    assert result.shape == (8, 3)
    assert len(client.model.inputs) == 8
    one_input_bytes = 112 * 112 * 3 * np.dtype(np.float32).itemsize
    assert client.model.backing_bytes == [one_input_bytes] * 8


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("noncontiguous", [False, True])
def test_sface_inputs_and_predictions_match_opencv(dtype, batch_size, noncontiguous):
    images = np.random.default_rng(23).random((batch_size, 112, 112, 3)).astype(dtype)
    if noncontiguous:
        images = images[:, ::-1]
    original = images.copy()
    expected = cv2.dnn.blobFromImages(
        list((images * 255).astype(np.uint8)), swapRB=True, crop=False
    )
    client = make_client()

    actual = client.predict(images)

    np.testing.assert_array_equal(np.concatenate(client.model.inputs), expected)
    np.testing.assert_array_equal(actual, expected.mean(axis=(2, 3)))
    np.testing.assert_array_equal(images, original)
    assert all(blob.shape == (1, 3, 112, 112) for blob in client.model.inputs)
    assert all(blob.flags.c_contiguous for blob in client.model.inputs)


def test_sface_single_image_keeps_forward_result_shape():
    image = np.random.default_rng(11).random((112, 112, 3), dtype=np.float32)
    client = make_client()

    prediction = client.predict(image)
    embedding = client.forward(image)
    batched_embedding = client.forward(np.stack([image, image]))

    assert prediction.shape == (1, 3)
    assert embedding == prediction[0].tolist()
    assert batched_embedding == [embedding, embedding]
