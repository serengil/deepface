# built-in dependencies
import hashlib
import json
import sqlite3
import tracemalloc

# 3rd party dependencies
import numpy as np
import pytest

# project dependencies
from deepface.modules.database.sqlite import SqliteClient
from deepface.modules.exceptions import DuplicateEntryError


def _record(face, number=0):
    return {
        "img_name": f"face-{number}.jpg",
        "face": face,
        "model_name": "Facenet",
        "detector_backend": "skip",
        "aligned": False,
        "l2_normalized": False,
        "embedding": [float(number), 0.25, -0.5],
    }


@pytest.fixture
def client(tmp_path):
    database = SqliteClient(connection_details=str(tmp_path / "faces.db"))
    yield database
    database.close()


def _face(layout):
    face = np.arange(8 * 10 * 3, dtype=np.float32).reshape(8, 10, 3) / 255
    if layout == "float64":
        return face.astype(np.float64)
    if layout == "uint8":
        return np.arange(face.size, dtype=np.uint8).reshape(face.shape)
    if layout == "fortran":
        return np.asfortranarray(face)
    if layout == "transposed":
        return face.transpose(1, 0, 2)
    if layout == "strided":
        return face[::2, ::2]
    if layout == "reversed":
        return face[:, :, ::-1]
    if layout == "big-endian":
        return face.astype(">f4")
    if layout == "readonly":
        face.setflags(write=False)
    return face


@pytest.mark.parametrize(
    "layout",
    [
        "contiguous",
        "float64",
        "uint8",
        "fortran",
        "transposed",
        "strided",
        "reversed",
        "big-endian",
        "readonly",
    ],
)
def test_persisted_face_matches_existing_binary_format(client, layout):
    face = _face(layout)
    original = face.copy()
    expected_bytes = face.astype(np.float32).tobytes()
    expected_hash = hashlib.sha256(json.dumps(face.tolist()).encode()).hexdigest()

    assert client.insert_embeddings([_record(face)]) == 1
    stored, shape, digest = client.conn.execute(
        "SELECT face, face_shape, face_hash FROM embeddings"
    ).fetchone()
    assert stored == expected_bytes
    assert json.loads(shape) == list(face.shape)
    assert digest == expected_hash
    np.testing.assert_array_equal(face, original)

    # SQLite owns the persisted BLOB after binding, even if its source changes.
    if face.flags.writeable:
        face[...] = 0
    assert client.conn.execute("SELECT face FROM embeddings").fetchone()[0] == expected_bytes


def test_registration_does_not_retain_a_second_gallery_of_face_bytes(client):
    # Standard registration returns contiguous float32 faces. Repeated input
    # storage makes the allocation measurement independent of fixture creation.
    face = np.random.default_rng(0).random((96, 96, 3), dtype=np.float32)
    records = [_record(face, number) for number in range(64)]
    tracemalloc.start()
    try:
        assert client.insert_embeddings(records, batch_size=8) == len(records)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    # The old staging list retains one bytes object per face before any batch
    # is written. JSON hashing still needs scratch space for one face.
    assert peak < len(records) * face.nbytes
    count, stored_bytes = client.conn.execute(
        "SELECT COUNT(*), SUM(length(face)) FROM embeddings"
    ).fetchone()
    assert count == len(records)
    assert stored_bytes == len(records) * face.nbytes


def test_prepared_buffers_remain_valid_across_later_face_conversions(client):
    records = [
        _record(_face(layout), number)
        for number, layout in enumerate(["float64", "readonly", "fortran", "uint8", "reversed"])
    ]
    expected = [record["face"].astype(np.float32).tobytes() for record in records]
    assert client.insert_embeddings(records, batch_size=2) == len(records)
    assert [
        row[0] for row in client.conn.execute("SELECT face FROM embeddings ORDER BY id")
    ] == expected


def test_duplicate_batch_preserves_existing_commit_boundaries(client):
    face = _face("contiguous")
    records = [_record(face, number) for number in range(3)]
    with pytest.raises(DuplicateEntryError):
        client.insert_embeddings([*records, records[2]], batch_size=2)

    assert client.conn.execute("SELECT img_name FROM embeddings ORDER BY id").fetchall() == [
        ("face-0.jpg",),
        ("face-1.jpg",),
    ]
    assert client.insert_embeddings([records[0]]) == 0
    assert client.insert_embeddings([records[2]]) == 1


def test_face_conversion_still_precedes_database_writes(client):
    records = [_record(_face("contiguous")), _record(np.array([[["invalid"]]]), 1)]
    with pytest.raises(ValueError):
        client.insert_embeddings(records, batch_size=1)
    assert client.conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0] == 0
    assert client.conn.in_transaction is False


def test_face_blob_is_persisted_for_another_connection(client):
    face = _face("reversed")
    expected = face.astype(np.float32).tobytes()
    assert client.insert_embeddings([_record(face)]) == 1
    path = client.conn.execute("PRAGMA database_list").fetchone()[2]
    with sqlite3.connect(path) as reader:
        assert reader.execute("SELECT face FROM embeddings").fetchone()[0] == expected
