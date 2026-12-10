"""The NPZ gallery preserves row boundaries and distinguishes missing faces from zero rows."""

import io

import numpy as np
import pytest

from deepface.modules import recognition


def _gallery(vectors):
    return [
        dict(
            identity=f"图-{index}.jpg",
            hash=str(index),
            target_x=index,
            target_y=2,
            target_w=3,
            target_h=4,
            embedding=vector,
        )
        for index, vector in enumerate(vectors)
    ]


@pytest.mark.parametrize(
    "vectors, width",
    [
        ([], 0),
        ([None, None], 0),
        ([[], None, []], 0),
        ([[1.0 + 2**-52, -0.0], [0.0, 0.0]], 2),
        ([None, [1.0, 2.0], None, [0.0, 0.0], None], 2),
        ([np.array([0.25, -0.5], dtype=np.float32), None], 2),
    ],
)
def test_npz_embedding_layout(vectors, width):
    rows = _gallery(vectors)
    content = recognition.__serialize_npz(rows)
    with np.load(io.BytesIO(content), allow_pickle=False) as data:
        matrix = data["embedding"]
        assert matrix.shape == (len(rows), width)
        assert matrix.dtype == np.float64
        assert data["has_embedding"].tolist() == [v is not None for v in vectors]
        for row, vector in zip(matrix, vectors):
            expected = [0.0] * width if vector is None else vector
            assert row.tobytes() == np.asarray(expected, dtype=np.float64).tobytes()

    restored = recognition.__deserialize_npz(content, "gallery.npz")
    assert restored["identity"] == [row["identity"] for row in rows]
    assert restored["embedding"] == [None if v is None else list(v) for v in vectors]


def test_npz_rejects_inconsistent_widths_even_when_total_length_matches():
    rows = _gallery([[1, 2], None, [3], [4, 5, 6]])
    with pytest.raises(ValueError):
        recognition.__serialize_npz(rows)
