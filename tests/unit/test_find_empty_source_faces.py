"""find(..., return_type='dict') must return [] when extraction produces no usable faces."""

# 3rd party dependencies
import numpy as np
import pytest

# project dependencies
from deepface.modules import detection, modeling, recognition

CACHE_NAME = "ds_model_sface_detector_skip_aligned_normalization_base_expand_0.npz"


@pytest.mark.parametrize("return_type", ["dict", "pandas"])
@pytest.mark.parametrize("similarity_search", [False, True])
def test_find_returns_empty_list_when_source_has_no_usable_faces(
    tmp_path, monkeypatch, return_type, similarity_search
):
    rows = [
        dict(
            identity="a.png",
            hash="cached-a",
            embedding=[1.0, 0.0],
            target_x=0,
            target_y=0,
            target_w=8,
            target_h=8,
        )
    ]
    (tmp_path / CACHE_NAME).write_bytes(recognition.__serialize_npz(rows))

    def fail_if_called(**_kwargs):
        raise AssertionError("build_model should not be called when source_objs is empty")

    monkeypatch.setattr(modeling, "build_model", fail_if_called)
    monkeypatch.setattr(detection, "extract_faces", lambda **_kwargs: [])

    result = recognition.find(
        img_path=np.full((8, 8, 3), 128, dtype=np.uint8),
        db_path=str(tmp_path),
        model_name="SFace",
        detector_backend="skip",
        enforce_detection=False,
        refresh_database=False,
        silent=True,
        similarity_search=similarity_search,
        return_type=return_type,
    )

    assert result == []
