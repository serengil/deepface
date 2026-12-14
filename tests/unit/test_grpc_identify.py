# built-in dependencies
import os
from unittest.mock import patch

# 3rd party dependencies
import numpy as np
import pytest

# project dependencies
from deepface.commons.logger import Logger

# grpc is an optional dependency, install it with `pip install "deepface[grpc]"`
grpc = pytest.importorskip("grpc", reason="grpcio is not installed")

try:
    from deepface.api.proto import deepface_pb2
    from deepface.api.src.grpc_server import DeepFaceServicer
    from deepface.api.src.dependencies.variables import Variables
    from deepface.api.src.dependencies.container import Container
except ImportError:
    pytest.skip("gRPC stubs not generated, run `make grpc` first", allow_module_level=True)

logger = Logger()

# pylint: disable=redefined-outer-name


class Aborted(Exception):
    pass


class FakeContext:
    """Stands in for grpc.ServicerContext, so the servicer is tested without a server"""

    def __init__(self, metadata=None):
        self.metadata = metadata or []
        self.code = None
        self.details = None

    def invocation_metadata(self):
        return self.metadata

    def abort(self, code, details):
        self.code = code
        self.details = details
        raise Aborted(details)


def create_servicer(env):
    with patch.dict(os.environ, env, clear=False):
        for key in ("DEEPFACE_AUTH_TOKEN", "DEEPFACE_DATABASE_TYPE"):
            if key not in env:
                os.environ.pop(key, None)
        variables = Variables()
    return DeepFaceServicer(variables=variables, container=Container(variables=variables))


@pytest.fixture
def servicer():
    return create_servicer({"DEEPFACE_CONNECTION_DETAILS": "some_connection_string"})


def read_bytes(img_path: str) -> bytes:
    with open(img_path, "rb") as f:
        return f.read()


def test_identify_with_path(servicer):
    request = deepface_pb2.IdentifyRequest(
        img=deepface_pb2.Image(path="dataset/img1.jpg"),
        identity_id="17",
        model_name="Facenet",
        align=False,
    )
    verdict = {"verified": True, "distance": np.float64(0.21), "id": 17, "img_name": "alice"}
    with patch(
        "deepface.api.src.modules.core.service.identify", return_value=(verdict, 200)
    ) as mock_identify:
        response = servicer.Identify(request, FakeContext())

    assert response.result["verified"] is True
    assert response.result["img_name"] == "alice"

    kwargs = mock_identify.call_args.kwargs
    assert kwargs["img"] == "dataset/img1.jpg"
    assert kwargs["identity_id"] == "17"
    assert kwargs["model_name"] == "Facenet"
    assert kwargs["align"] is False
    # unset fields fall back to the defaults of the rest api
    assert kwargs["detector_backend"] == "opencv"
    assert kwargs["distance_metric"] == "cosine"
    assert kwargs["database_type"] == "postgres"
    assert kwargs["connection_details"] == "some_connection_string"
    logger.info("✅ grpc Identify with a path is done")


def test_identify_with_bytes(servicer):
    request = deepface_pb2.IdentifyRequest(
        img=deepface_pb2.Image(content=read_bytes("dataset/img1.jpg")), identity_id="17"
    )
    with patch(
        "deepface.api.src.modules.core.service.identify", return_value=({"verified": True}, 200)
    ) as mock_identify:
        servicer.Identify(request, FakeContext())

    img = mock_identify.call_args.kwargs["img"]
    assert isinstance(img, np.ndarray)
    assert img.ndim == 3
    logger.info("✅ grpc Identify with raw bytes is done")


def test_identify_requires_identity_id(servicer):
    request = deepface_pb2.IdentifyRequest(img=deepface_pb2.Image(path="dataset/img1.jpg"))
    context = FakeContext()
    with patch("deepface.api.src.modules.core.service.identify") as mock_identify:
        with pytest.raises(Aborted):
            servicer.Identify(request, context)

    assert context.code == grpc.StatusCode.INVALID_ARGUMENT
    assert "identity_id" in context.details
    mock_identify.assert_not_called()
    logger.info("✅ grpc Identify requires identity_id")


def test_identify_requires_database():
    servicer = create_servicer({"DEEPFACE_CONNECTION_DETAILS": ""})
    servicer.variables.conection_details = None
    request = deepface_pb2.IdentifyRequest(
        img=deepface_pb2.Image(path="dataset/img1.jpg"), identity_id="17"
    )
    context = FakeContext()
    with pytest.raises(Aborted):
        servicer.Identify(request, context)

    assert context.code == grpc.StatusCode.FAILED_PRECONDITION
    logger.info("✅ grpc Identify requires database connection details")


def test_identify_requires_token():
    servicer = create_servicer(
        {"DEEPFACE_CONNECTION_DETAILS": "some_connection_string", "DEEPFACE_AUTH_TOKEN": "secret"}
    )
    request = deepface_pb2.IdentifyRequest(
        img=deepface_pb2.Image(path="dataset/img1.jpg"), identity_id="17"
    )

    context = FakeContext()
    with pytest.raises(Aborted):
        servicer.Identify(request, context)
    assert context.code == grpc.StatusCode.UNAUTHENTICATED

    with patch(
        "deepface.api.src.modules.core.service.identify", return_value=({"verified": True}, 200)
    ):
        response = servicer.Identify(request, FakeContext([("authorization", "Bearer secret")]))
    assert response.result["verified"] is True
    logger.info("✅ grpc Identify checks the auth token")


def test_identify_error_is_returned_as_grpc_status(servicer):
    request = deepface_pb2.IdentifyRequest(
        img=deepface_pb2.Image(path="dataset/img1.jpg"), identity_id="404"
    )
    context = FakeContext()
    with patch(
        "deepface.api.src.modules.core.service.identify",
        return_value=({"error": "Identity 404 not found"}, 400),
    ):
        with pytest.raises(Aborted):
            servicer.Identify(request, context)

    assert context.code == grpc.StatusCode.INVALID_ARGUMENT
    assert "Identity 404 not found" in context.details
    logger.info("✅ grpc Identify returns errors as grpc status codes")


def test_search_keeps_large_ids_exact(servicer):
    # milvus ids are 63-bit integers, while protobuf struct stores numbers as doubles
    milvus_id = 7234567890123456789
    found = {"results": [[{"id": milvus_id, "img_name": "alice"}, {"id": 17, "img_name": "bob"}]]}
    request = deepface_pb2.SearchRequest(img=deepface_pb2.Image(path="dataset/img1.jpg"))
    with patch("deepface.api.src.modules.core.service.search", return_value=(found, 200)):
        response = servicer.Search(request, FakeContext())

    alice, bob = response.result["results"][0]
    # large ids come back as text, exactly as identify expects them
    assert alice["id"] == str(milvus_id)
    # ids that a double holds exactly stay as numbers
    assert bob["id"] == 17
    logger.info("✅ grpc Search keeps large ids exact")
