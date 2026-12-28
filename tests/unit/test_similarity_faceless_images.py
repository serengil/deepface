"""Similarity search must not return gallery images that have no face."""

import numpy as np
import pytest

from deepface.modules import modeling, recognition

CACHE_NAME = "ds_model_sface_detector_skip_aligned_normalization_base_expand_0.npz"


def find(tmp_path, monkeypatch, embeddings, **kwargs):
    class FixedEmbedding:
        input_shape = (8, 8)
        output_shape = 2

        def forward(self, _images):
            return [1.0, 0.0]

    monkeypatch.setattr(modeling, "build_model", lambda **_kwargs: FixedEmbedding())
    size = 8
    rows = [
        dict(
            identity=name,
            hash="cached-" + name,
            embedding=embedding,
            target_x=0,
            target_y=0,
            # images without a face are stored with an empty facial area
            target_w=size if embedding else 0,
            target_h=size if embedding else 0,
        )
        for name, embedding in embeddings.items()
    ]
    (tmp_path / CACHE_NAME).write_bytes(recognition.__serialize_npz(rows))

    result = recognition.find(
        img_path=np.full((size, size, 3), 128, dtype=np.uint8),
        db_path=str(tmp_path),
        model_name="SFace",
        detector_backend="skip",
        enforce_detection=False,
        refresh_database=False,
        silent=True,
        similarity_search=True,
        **kwargs,
    )
    assert len(result) == 1
    matches = result[0]
    return matches if isinstance(matches, list) else matches.to_dict("records")


@pytest.mark.parametrize("return_type", ["dict", "pandas"])
@pytest.mark.parametrize("k", [None, 3], ids=["all", "top-three"])
def test_images_without_a_face_are_not_similar_faces(tmp_path, monkeypatch, return_type, k):
    matches = find(
        tmp_path,
        monkeypatch,
        {"landscape.png": None, "far.png": [-1.0, 0.0], "near.png": [0.8, 0.6]},
        return_type=return_type,
        k=k,
    )

    assert [match["identity"] for match in matches] == ["near.png", "far.png"]
    assert all(np.isfinite(match["distance"]) for match in matches)


@pytest.mark.parametrize("return_type", ["dict", "pandas"])
def test_gallery_without_any_face_has_no_similar_faces(tmp_path, monkeypatch, return_type):
    assert (
        find(tmp_path, monkeypatch, {"landscape.png": None}, return_type=return_type) == []
    )
