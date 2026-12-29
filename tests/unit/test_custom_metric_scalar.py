"""Custom distance callables returning a size-one array must work for single embeddings."""

# built-in dependencies
import numpy as np
import pytest
import cv2

# project dependencies
from deepface import DeepFace
from deepface.modules import modeling, verification


class DummyModel:  # pylint: disable=too-few-public-methods
    input_shape = (8, 8)
    output_shape = 2

    def forward(self, images):
        embeddings = [[1.0, 0.0] for _ in range(len(images))]
        return embeddings[0] if len(embeddings) == 1 else embeddings


def matrix_cosine_similarity(x, y):
    """Serve both 1D embeddings and batches, as the unit test helpers do."""
    x = np.atleast_2d(x)
    y = np.atleast_2d(y)
    x_norm = x / np.linalg.norm(x, axis=1, keepdims=True)
    y_norm = y / np.linalg.norm(y, axis=1, keepdims=True)
    return 1.0 - np.dot(y_norm, x_norm.T)


@pytest.fixture(name="dummy_model")
def fixture_dummy_model(monkeypatch):
    monkeypatch.setattr(modeling, "build_model", lambda **kwargs: DummyModel())


def test_find_distance_unwraps_size_one_array_for_1d_embeddings():
    distance = verification.find_distance([1.0, 0.0], [0.0, 1.0], matrix_cosine_similarity)

    assert float(distance) == pytest.approx(1.0)


def test_find_distance_keeps_batch_matrix_even_for_a_single_row():
    batch_distance = verification.find_distance(
        np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]]), matrix_cosine_similarity
    )

    assert isinstance(batch_distance, np.ndarray)
    assert batch_distance.shape == (1, 1)


def test_verify_accepts_custom_metric_returning_size_one_array(
    dummy_model,
):  # pylint: disable=unused-argument
    image = np.full((8, 8, 3), 120, dtype=np.uint8)

    result = DeepFace.verify(
        img1_path=image,
        img2_path=image,
        model_name="Facenet512",
        detector_backend="skip",
        distance_metric=matrix_cosine_similarity,
        threshold=0.5,
    )

    assert result["distance"] == pytest.approx(0.0)
    assert result["verified"] is True


def test_find_pandas_accepts_custom_metric_returning_size_one_array(
    tmp_path, dummy_model
):  # pylint: disable=unused-argument
    gallery_image = tmp_path / "face.jpg"
    assert cv2.imwrite(str(gallery_image), np.full((8, 8, 3), 120, dtype=np.uint8))

    results = DeepFace.find(
        img_path=str(gallery_image),
        db_path=str(tmp_path),
        model_name="SFace",
        detector_backend="skip",
        distance_metric=matrix_cosine_similarity,
        threshold=0.5,
        return_type="pandas",
        silent=True,
    )

    assert results[0]["identity"].tolist() == [str(gallery_image)]
