"""ANN search without a verified match must keep the search result columns."""

# built-in dependencies
from unittest.mock import Mock, patch

# 3rd party dependencies
import numpy as np
import pytest

# project dependencies
from deepface.modules import datastore

COLUMNS = [
    "id",
    "img_name",
    "model_name",
    "detector_backend",
    "aligned",
    "l2_normalized",
    "search_method",
    "target_x",
    "target_y",
    "target_w",
    "target_h",
    "threshold",
    "distance_metric",
    "distance",
    "confidence",
]


def test_vector_db_ann_without_verified_match_keeps_columns():
    db = Mock()
    db.search_by_vector.return_value = [{"id": "far", "img_name": "other", "distance": 100.0}]

    with (
        patch.object(datastore, "__connect_database", return_value=db),
        patch.object(datastore, "__get_embeddings", return_value=[{"embedding": [1.0]}]),
    ):
        results = datastore.search(
            "query",
            database_type="qdrant",
            search_method="ann",
            distance_metric="euclidean",
            return_type="pandas",
        )

    assert results[0].empty
    assert results[0].columns.tolist() == COLUMNS


def test_faiss_ann_without_verified_match_keeps_columns(monkeypatch):
    faiss = pytest.importorskip("faiss")
    index = faiss.IndexIDMap(faiss.IndexHNSWFlat(2, 32))
    index.add_with_ids(np.array([[0.0, 0.0]], dtype="float32"), np.array([42], dtype="int64"))
    storage = Mock()
    storage.get_embeddings_index.return_value = faiss.serialize_index(index).tobytes()
    monkeypatch.setattr(datastore, "__connect_database", lambda **kw: storage)
    monkeypatch.setattr(datastore, "__get_embeddings", lambda **kw: [{"embedding": [100.0, 0.0]}])

    results = datastore.search(
        "query",
        model_name="Facenet512",
        detector_backend="skip",
        search_method="ann",
        database_type="postgres",
        connection=storage,
        return_type="pandas",
    )

    assert results[0].empty
    assert results[0].columns.tolist() == COLUMNS
    storage.search_by_id.assert_not_called()
