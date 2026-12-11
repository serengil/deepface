"""NumPy scalar lists describe one embedding, not a batch of scalar rows."""

# built-in dependencies
from copy import deepcopy

# 3rd party dependencies
import numpy as np
import pytest

# project dependencies
from deepface.commons.embed_utils import is_flat_embedding
from deepface.config.minmax import get_minmax_values
from deepface.modules.database.sqlite import SqliteClient
from deepface.modules.normalization import normalize_embedding_l2, normalize_embedding_minmax


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.int32, np.int64])
def test_numpy_scalar_vector_is_normalized_as_one_embedding(dtype):
    values = list(np.array([3, 4], dtype=dtype))
    original = deepcopy(values)

    result = normalize_embedding_l2(values)

    np.testing.assert_allclose(result, [0.6, 0.8], rtol=0, atol=5e-4)
    assert isinstance(result, list)
    assert is_flat_embedding(values)
    np.testing.assert_array_equal(values, original)
    assert all(type(value) is dtype for value in values)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64, np.int32, np.int64])
def test_numpy_scalar_minmax_normalization_preserves_vector_shape(dtype):
    values = list(np.array([-10, 0, 2, 10], dtype=dtype))
    original = deepcopy(values)
    lower, upper = get_minmax_values("Facenet")
    expected = [0.0, -lower / (upper - lower), (2.0 - lower) / (upper - lower), 1.0]

    result = normalize_embedding_minmax("Facenet", values)

    np.testing.assert_allclose(result, expected, rtol=0, atol=5e-4)
    assert isinstance(result, list)
    assert len(result) == len(values)
    np.testing.assert_array_equal(values, original)


def test_mixed_python_and_numpy_scalars_are_one_embedding():
    values = [np.float32(1), 2.0, np.int64(2)]
    np.testing.assert_allclose(normalize_embedding_l2(values), [1 / 3, 2 / 3, 2 / 3])
    assert is_flat_embedding(values)


def test_normalized_numpy_embedding_keeps_unit_length_when_registered(tmp_path):
    values = list(np.ones(128, dtype=np.float32))
    embedding = normalize_embedding_l2(values)
    database = SqliteClient(connection_details=str(tmp_path / "gallery.db"))
    try:
        assert (
            database.insert_embeddings(
                [
                    {
                        "img_name": "normalized.jpg",
                        "face": np.zeros((2, 2, 3), dtype=np.float32),
                        "model_name": "Facenet",
                        "detector_backend": "skip",
                        "aligned": False,
                        "l2_normalized": True,
                        "embedding": embedding,
                    }
                ]
            )
            == 1
        )
        stored = database.fetch_embedding(1)
        assert stored is not None
        assert stored["l2_normalized"] is True
        np.testing.assert_allclose(stored["embedding"], np.full(128, 1 / np.sqrt(128)), rtol=1e-7)
        assert np.linalg.norm(stored["embedding"]) == pytest.approx(1.0, abs=1e-7)
    finally:
        database.close()


def test_numpy_batch_rows_remain_separate():
    rows = [list(np.array([3, 4], dtype=np.float32)), [], list(np.array([5, 12], dtype=np.int64))]
    original = deepcopy(rows)

    result = normalize_embedding_l2(rows)

    assert not is_flat_embedding(rows)
    assert len(result) == 3
    np.testing.assert_allclose(result[0], [0.6, 0.8])
    assert result[1] == []
    np.testing.assert_allclose(result[2], [5 / 13, 12 / 13])
    assert rows == original


@pytest.mark.parametrize("values", [[], [0.0, -0.0], [np.float32(0), np.float32(-0.0)]])
def test_empty_and_zero_embeddings_keep_existing_values(values):
    result = normalize_embedding_l2(values)
    assert result is values
    np.testing.assert_array_equal(np.signbit(result), np.signbit(values))


@pytest.mark.parametrize("values", [["1", "2"], [1 + 2j], [np.complex64(1)], [[1.0], [2.0]]])
def test_non_real_scalars_and_batches_are_not_flat_embeddings(values):
    assert not is_flat_embedding(values)
