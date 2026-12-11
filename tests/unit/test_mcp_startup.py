# built-in dependencies
import json
import os
import subprocess
import sys
from pathlib import Path

# 3rd party dependencies
import pytest

pytest.importorskip("mcp", reason="the mcp extra is not installed")


@pytest.mark.parametrize(
    "existing_weights,log_level",
    [(False, "20"), (True, "10"), (True, "20")],
)
def test_stdio_initialization_keeps_import_logs_off_the_protocol(
    tmp_path: Path, existing_weights: bool, log_level: str
):
    weights = tmp_path / ".deepface" / "weights"
    if existing_weights:
        weights.mkdir(parents=True)

    env = {
        **os.environ,
        "DEEPFACE_HOME": str(tmp_path),
        "DEEPFACE_LOG_LEVEL": log_level,
    }
    for key in ("DEEPFACE_FACE_RECOGNITION_MODELS", "DEEPFACE_FACE_DETECTION_MODELS"):
        env.pop(key, None)

    request = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "initialize",
        "params": {
            "protocolVersion": "2025-11-25",
            "capabilities": {},
            "clientInfo": {"name": "deepface-startup-test", "version": "1"},
        },
    }
    completed = subprocess.run(
        [sys.executable, "-u", "-m", "deepface.api.src.mcp_server"],
        input=json.dumps(request) + "\n",
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    responses = [json.loads(line) for line in completed.stdout.splitlines()]
    assert len(responses) == 1
    assert responses[0]["id"] == request["id"]
    assert responses[0]["result"]["serverInfo"]["name"] == "deepface"
    assert "tools" in responses[0]["result"]["capabilities"]
    assert weights.is_dir()
    assert "Welcome to DeepFace MCP server" in completed.stderr
    if not existing_weights:
        assert f"Directory {weights} has been created" in completed.stderr
    if log_level == "10":
        assert "deepface will run on" in completed.stderr
