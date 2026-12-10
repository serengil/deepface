# built-in dependencies
import asyncio
import base64
import shutil
from pathlib import Path
from unittest.mock import patch

# 3rd party dependencies
import cv2
import numpy as np
import pytest

# the mcp server is an optional extra, skip these tests when it is not installed
pytest.importorskip("mcp", reason="the mcp extra is not installed")

# project dependencies
# pylint: disable=wrong-import-position
from deepface.api.src import mcp_server
from deepface.commons.logger import Logger
from deepface.modules.database.inventory import database_inventory

logger = Logger()

IMG1 = "dataset/img1.jpg"
IMG2 = "dataset/img2.jpg"
IMG3 = "dataset/img3.jpg"


def to_base64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def test_tools_are_listed():
    tools = asyncio.run(mcp_server.mcp.list_tools())
    names = {tool.name for tool in tools}
    assert names == {
        "verify",
        "analyze",
        "represent",
        "find",
        "register",
        "search",
        "identify",
        "build_index",
    }
    for tool in tools:
        assert tool.description
    logger.info("✅ mcp server lists its tools")


def test_to_image_keeps_urls_paths_and_data_uris():
    url = "https://example.com/img1.jpg"
    data_uri = f"data:image/jpeg;base64,{to_base64(IMG1)}"
    assert mcp_server.to_image(url) == url
    assert mcp_server.to_image(f"  {url}\n") == url
    assert mcp_server.to_image(IMG1) == IMG1
    assert mcp_server.to_image(data_uri) == data_uri
    logger.info("✅ urls, paths and data uris are passed as they are")


def test_to_image_accepts_raw_base64():
    raw = to_base64(IMG1)
    assert mcp_server.to_image(raw) == f"data:image/jpeg;base64,{raw}"

    # line breaks, as base64 tools wrap long output, are dropped
    wrapped = "\n".join(raw[i : i + 76] for i in range(0, len(raw), 76))
    assert mcp_server.to_image(wrapped) == f"data:image/jpeg;base64,{raw}"
    logger.info("✅ raw base64 strings get a data uri prefix")


@pytest.mark.parametrize("img", ["", "   ", "missing/img.jpg", "not base64!"])
def test_to_image_rejects_invalid_inputs(img):
    with pytest.raises(ValueError):
        mcp_server.to_image(img)
    logger.info(f"✅ invalid input {img!r} is rejected")


def test_verify_with_path_and_base64(capsys):
    same = mcp_server.verify(IMG1, to_base64(IMG2))
    different = mcp_server.verify(IMG1, IMG3)
    assert same["verified"] is True
    assert different["verified"] is False
    assert isinstance(same["distance"], float)

    # stdout carries the protocol in the stdio transport, so nothing may be printed there
    assert capsys.readouterr().out == ""
    logger.info("✅ verify tool works with paths and base64 without printing to stdout")


def test_analyze():
    results = mcp_server.analyze(IMG1, actions=["age", "emotion"])
    assert len(results) > 0
    assert isinstance(results[0]["age"], int)
    assert "dominant_emotion" in results[0]
    assert "dominant_gender" not in results[0]
    logger.info("✅ analyze tool works")


def test_represent():
    results = mcp_server.represent(f"data:image/jpeg;base64,{to_base64(IMG1)}", max_faces=1)
    assert len(results) == 1
    assert len(results[0]["embedding"]) == 4096
    assert all(isinstance(value, float) for value in results[0]["embedding"][:10])
    logger.info("✅ represent tool works")


def test_find(tmp_path: Path):
    for img in [IMG1, IMG3]:
        shutil.copy(img, tmp_path)

    results = mcp_server.find(IMG2, db_path=str(tmp_path))
    identities = [Path(match["identity"]).name for match in results[0]]
    assert identities == ["img1.jpg"]
    logger.info("✅ find tool works")


def test_errors_reach_the_client(tmp_path: Path):
    # the server hides the message of unexpected exceptions, but the client needs it
    with pytest.raises(mcp_server.ToolError, match="none of them"):
        mcp_server.verify("missing/img.jpg", IMG2)

    blank = str(tmp_path / "blank.png")
    cv2.imwrite(blank, np.full((224, 224, 3), 255, dtype=np.uint8))
    with pytest.raises(mcp_server.ToolError, match="Face could not be detected"):
        mcp_server.analyze(to_base64(blank))
    logger.info("✅ errors are raised with their message")


def test_call_tool_through_the_protocol_layer():
    result = asyncio.run(
        mcp_server.mcp.call_tool("verify", {"img1": IMG1, "img2": IMG2, "model_name": "Facenet"})
    )
    assert "verified" in str(result)
    logger.info("✅ verify tool can be called through the mcp server")


PG_DETAILS = "postgresql://user:secret@localhost:5432/deepface"


@pytest.fixture(name="pg_env")
def fixture_pg_env(monkeypatch):
    monkeypatch.delenv("DEEPFACE_DATABASE_TYPE", raising=False)
    monkeypatch.setenv("DEEPFACE_CONNECTION_DETAILS", PG_DETAILS)


def test_database_tools_need_configuration(monkeypatch):
    monkeypatch.delenv("DEEPFACE_DATABASE_TYPE", raising=False)
    monkeypatch.delenv("DEEPFACE_CONNECTION_DETAILS", raising=False)
    monkeypatch.delenv(database_inventory["postgres"]["connection_string"], raising=False)

    with patch("deepface.DeepFace.register") as mock_register:
        with pytest.raises(mcp_server.ToolError, match="DEEPFACE_CONNECTION_DETAILS"):
            mcp_server.register(IMG1)
        mock_register.assert_not_called()

    monkeypatch.setenv("DEEPFACE_DATABASE_TYPE", "unknown-db")
    monkeypatch.setenv("DEEPFACE_CONNECTION_DETAILS", PG_DETAILS)
    with pytest.raises(mcp_server.ToolError, match="Unsupported database type"):
        mcp_server.search(IMG1)
    logger.info("✅ database tools explain a missing or wrong configuration")


def test_register_uses_the_configured_database(pg_env):  # pylint: disable=unused-argument
    raw = to_base64(IMG1)
    with patch("deepface.DeepFace.register", return_value={"inserted": 1}) as mock_register:
        result = mcp_server.register(raw, img_name="alice", model_name="Facenet512")

    assert result == {"inserted": 1}
    kwargs = mock_register.call_args.kwargs
    assert kwargs["img"] == f"data:image/jpeg;base64,{raw}"
    assert kwargs["img_name"] == "alice"
    assert kwargs["model_name"] == "Facenet512"
    assert kwargs["database_type"] == "postgres"
    assert kwargs["connection_details"] == PG_DETAILS
    logger.info("✅ register tool uses the database from the environment")


def test_search_uses_the_configured_database(pg_env):  # pylint: disable=unused-argument
    match = {"img_name": "alice", "distance": np.float32(0.25), "confidence": 91.0}
    with patch("deepface.DeepFace.search", return_value=[[match]]) as mock_search:
        result = mcp_server.search(IMG2, k=3, search_method="ann")

    assert result[0][0]["img_name"] == "alice"
    assert isinstance(result[0][0]["distance"], float)
    kwargs = mock_search.call_args.kwargs
    assert kwargs["img"] == IMG2
    assert kwargs["k"] == 3
    assert kwargs["search_method"] == "ann"
    assert kwargs["return_type"] == "dict"
    assert kwargs["database_type"] == "postgres"
    assert kwargs["connection_details"] == PG_DETAILS
    logger.info("✅ search tool uses the database from the environment")


def test_identify_uses_the_configured_database(pg_env):  # pylint: disable=unused-argument
    verdict = {"verified": True, "distance": np.float64(0.21), "id": 17, "img_name": "alice"}
    with patch("deepface.DeepFace.identify", return_value=verdict) as mock_identify:
        result = mcp_server.identify(IMG2, identity_id=17, model_name="Facenet512")

    assert result["verified"] is True
    assert isinstance(result["distance"], float)
    kwargs = mock_identify.call_args.kwargs
    assert kwargs["img"] == IMG2
    assert kwargs["identity_id"] == 17
    assert kwargs["model_name"] == "Facenet512"
    assert kwargs["database_type"] == "postgres"
    assert kwargs["connection_details"] == PG_DETAILS
    logger.info("✅ identify tool uses the database from the environment")


def test_build_index_uses_the_configured_database(pg_env):  # pylint: disable=unused-argument
    with patch("deepface.DeepFace.build_index") as mock_build_index:
        result = mcp_server.build_index(model_name="Facenet512")

    assert result == {"message": "Index built successfully"}
    kwargs = mock_build_index.call_args.kwargs
    assert kwargs["model_name"] == "Facenet512"
    assert kwargs["connection_details"] == PG_DETAILS
    logger.info("✅ build_index tool uses the database from the environment")


def test_database_credentials_are_not_tool_arguments():
    tools = asyncio.run(mcp_server.mcp.list_tools())
    for tool in tools:
        properties = tool.input_schema["properties"]
        assert "connection_details" not in properties
        assert "database_type" not in properties
    logger.info("✅ database credentials never pass through tool arguments")


def test_models_are_loaded_on_startup(monkeypatch, capsys):
    monkeypatch.setenv("DEEPFACE_FACE_RECOGNITION_MODELS", "Facenet512, ArcFace")
    monkeypatch.setenv("DEEPFACE_FACE_DETECTION_MODELS", "opencv")
    monkeypatch.setattr("sys.argv", ["deepface-mcp"])

    with patch("deepface.DeepFace.build_model") as mock_build_model, patch.object(
        mcp_server.mcp, "run"
    ) as mock_run:
        mcp_server.main()

    built = [call.kwargs for call in mock_build_model.call_args_list]
    assert built == [
        {"task": "facial_recognition", "model_name": "Facenet512"},
        {"task": "facial_recognition", "model_name": "ArcFace"},
        {"task": "face_detector", "model_name": "opencv"},
    ]
    mock_run.assert_called_once_with(transport="stdio")

    # stdout carries the protocol in the stdio transport, so startup logs must not go there
    assert capsys.readouterr().out == ""
    logger.info("✅ models listed in the environment are loaded on startup")


@pytest.mark.parametrize("value", [None, ""])
def test_no_models_are_loaded_on_startup_by_default(monkeypatch, value):
    for key in ("DEEPFACE_FACE_RECOGNITION_MODELS", "DEEPFACE_FACE_DETECTION_MODELS"):
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)

    with patch("deepface.DeepFace.build_model") as mock_build_model:
        mcp_server.load_models_on_startup()

    mock_build_model.assert_not_called()
    logger.info(f"✅ no models are loaded on startup when the environment is {value!r}")


def test_startup_does_not_need_a_database(monkeypatch):
    # a database setting must not stop the server, which may never use the database tools
    monkeypatch.setenv("DEEPFACE_DATABASE_TYPE", "unknown-db")
    monkeypatch.setenv("DEEPFACE_FACE_RECOGNITION_MODELS", "Facenet512")
    monkeypatch.delenv("DEEPFACE_FACE_DETECTION_MODELS", raising=False)

    with patch("deepface.DeepFace.build_model") as mock_build_model:
        mcp_server.load_models_on_startup()

    mock_build_model.assert_called_once_with(task="facial_recognition", model_name="Facenet512")
    logger.info("✅ startup preloading does not depend on the database configuration")
