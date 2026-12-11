# built-in dependencies
import base64
import io
from types import SimpleNamespace
from unittest.mock import Mock

# 3rd party dependencies
import cv2
import numpy as np
import pytest

pytest.importorskip("flask", reason="the api extra is not installed")
pytest.importorskip("flask_cors", reason="the api extra is not installed")
pytest.importorskip("pymongo", reason="the MongoDB extra is not installed")
mongomock = pytest.importorskip(
    "mongomock", reason="MongoDB test service is not installed"
)

# project dependencies
# pylint: disable=wrong-import-position
from deepface.api.src.app import create_app
from deepface.modules import modeling
from deepface.modules.database.mongo import MongoDbClient


@pytest.fixture
def mongo_api(monkeypatch):
    database = mongomock.MongoClient()
    monkeypatch.setattr("pymongo.MongoClient", lambda *args, **kwargs: database)
    monkeypatch.setenv("DEEPFACE_DATABASE_TYPE", "mongo")
    monkeypatch.setenv("DEEPFACE_CONNECTION_DETAILS", "mongodb://fixture/deepface")
    monkeypatch.setenv("DEEPFACE_AUTH_TOKEN", "fixture-token")
    monkeypatch.delenv("DEEPFACE_FACE_RECOGNITION_MODELS", raising=False)
    monkeypatch.delenv("DEEPFACE_FACE_DETECTION_MODELS", raising=False)

    adapter = MongoDbClient(connection=database)
    vectors = np.eye(2, 128).tolist()
    records = [
        {
            "img_name": f"person-{index + 1}",
            "face": np.full((8, 8, 3), index, dtype=np.float32),
            "embedding": embedding,
            "model_name": "Facenet",
            "detector_backend": "skip",
            "aligned": True,
            "l2_normalized": False,
        }
        for index, embedding in enumerate(vectors)
    ]
    assert adapter.insert_embeddings(records) == 2
    assert [record["sequence"] for record in adapter.embeddings.find()] == [1, 2]

    forward = Mock(return_value=vectors[0])
    monkeypatch.setattr(
        modeling,
        "build_model",
        Mock(return_value=SimpleNamespace(input_shape=(160, 160), forward=forward)),
    )
    app = create_app()
    app.config["TESTING"] = True
    image = np.full((8, 8, 3), 127, dtype=np.uint8)
    encoded, png = cv2.imencode(".png", image)
    assert encoded
    with app.test_client() as client:
        yield client, png.tobytes(), forward, adapter
    database.close()


def post_identify(fixture, identity_id, transport):
    client, png, _, _ = fixture
    options = {
        "identity_id": identity_id,
        "model_name": "Facenet",
        "detector_backend": "skip",
    }
    headers = {"Authorization": "Bearer fixture-token"}
    if transport == "multipart":
        return client.post(
            "/identify",
            data={**options, "img": (io.BytesIO(png), "query.png")},
            headers=headers,
            content_type="multipart/form-data",
        )
    return client.post(
        "/identify",
        json={
            **options,
            "img": "data:image/png;base64," + base64.b64encode(png).decode(),
        },
        headers=headers,
    )


@pytest.mark.parametrize("identity_id", [1, 2])
@pytest.mark.parametrize("transport", ["json-number", "json-string", "multipart"])
def test_identify_resolves_the_same_registered_numeric_id(
    mongo_api, identity_id, transport
):
    supplied_id = identity_id if transport == "json-number" else str(identity_id)
    response = post_identify(mongo_api, supplied_id, transport)
    assert response.status_code == 200, response.json
    assert response.json["id"] == identity_id
    assert response.json["img_name"] == f"person-{identity_id}"
    assert response.json["verified"] is (identity_id == 1)
    assert response.json["distance"] == float(identity_id - 1)
    assert response.json["facial_areas"]["img1"] == {"x": 0, "y": 0, "w": 8, "h": 8}
    forward = mongo_api[2]
    forward.assert_called_once()
    assert forward.call_args.args[0].shape == (1, 160, 160, 3)


@pytest.mark.parametrize("identity_id", ["missing", "1.5", "99", str(2**63)])
@pytest.mark.parametrize("transport", ["json-string", "multipart"])
def test_unavailable_ids_keep_the_existing_not_found_response(
    mongo_api, identity_id, transport
):
    response = post_identify(mongo_api, identity_id, transport)
    assert response.status_code == 400, response.json
    assert response.json["error"].startswith(
        f"Exception while identifying: No embedding found in the database for identity_id={identity_id!r}."
    )
    mongo_api[2].assert_not_called()


@pytest.mark.parametrize("identity_id", [None, ""])
def test_missing_ids_keep_the_required_field_response(mongo_api, identity_id):
    response = post_identify(mongo_api, identity_id, "json-string")
    assert response.status_code == 400, response.json
    assert response.json == {"exception": "'identity_id' is required"}
    assert mongo_api[3].fetch_embedding(identity_id) is None
    mongo_api[2].assert_not_called()
