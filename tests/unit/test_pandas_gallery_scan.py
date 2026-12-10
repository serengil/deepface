"""The pandas gallery scan must keep each query aligned with its original gallery rows."""

import numpy as np
import pytest

from deepface.modules import recognition
from deepface.modules.exceptions import DimensionMismatchError


@pytest.fixture
def search(tmp_path, monkeypatch):
    rows = [
        dict(
            identity=name,
            hash=name,
            embedding=vector,
            target_x=index,
            target_y=0,
            target_w=4,
            target_h=4,
        )
        for index, (name, vector) in enumerate(
            [("a", [1.0, 0.0]), ("missing", None), ("b", [0.0, 1.0])]
        )
    ]
    cache = tmp_path / "ds_model_sface_detector_skip_aligned_normalization_base_expand_0.npz"
    cache.write_bytes(recognition.__serialize_npz(rows))
    faces = [
        dict(face=np.full((4, 4, 3), i, dtype=np.uint8), facial_area=dict(x=i, y=0, w=4, h=4))
        for i in (0, 1)
    ]
    monkeypatch.setattr(recognition.detection, "extract_faces", lambda **kwargs: faces)

    def run(**options):
        return recognition.find(
            img_path=np.zeros((8, 8, 3), dtype=np.uint8),
            db_path=str(tmp_path),
            model_name="SFace",
            detector_backend="skip",
            refresh_database=False,
            return_type="pandas",
            threshold=0.0,
            silent=True,
            **options,
        )

    return run


def test_each_query_scans_the_same_gallery(search, monkeypatch):
    def represent(img_path, **kwargs):
        return [{"embedding": [1.0, 0.0] if img_path[0, 0, 0] == 0 else [0.0, 1.0]}]

    monkeypatch.setattr(recognition.representation, "represent", represent)
    first, second = search(distance_metric="euclidean", similarity_search=True)
    for result, x, identities, targets in [
        (first, 0, ["a", "b", "missing"], [0, 2, 1]),
        (second, 1, ["b", "a", "missing"], [2, 0, 1]),
    ]:
        assert "embedding" not in result
        assert result["identity"].tolist() == identities
        assert result["target_x"].tolist() == targets
        assert result["source_x"].tolist() == [x, x, x]
        assert result["distance"].tolist() == pytest.approx([0.0, 2**0.5, np.inf])
        assert result["confidence"].iloc[-1] == 0.0

    matches = search(distance_metric="euclidean")
    assert [frame["identity"].tolist() for frame in matches] == [["a"], ["b"]]


def test_mismatched_query_dimension_is_reported(search, monkeypatch):
    monkeypatch.setattr(
        recognition.representation, "represent", lambda **kwargs: [{"embedding": [1.0]}]
    )
    with pytest.raises(DimensionMismatchError, match="1:2"):
        search(distance_metric="euclidean")
