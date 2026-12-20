# built-in dependencies
import sys
from types import SimpleNamespace
from unittest.mock import Mock

# 3rd party dependencies
import pytest

# project dependencies
from deepface.commons import onnx_utils


def build(monkeypatch, requested, available, session=None, **runtime_attrs):
    runtime = SimpleNamespace(
        get_available_providers=lambda: available,
        SessionOptions=lambda: SimpleNamespace(),
        ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL="sequential"),
        InferenceSession=session or Mock(),
        **runtime_attrs,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    monkeypatch.setenv(onnx_utils.PROVIDERS_ENV_VAR, requested)
    monkeypatch.setattr(onnx_utils.weight_utils, "download_weights_if_necessary",
                        lambda **kwargs: "model.onnx")
    onnx_utils.build_session("model.onnx", "https://example.com/model.onnx")
    return runtime


@pytest.fixture(autouse=True)
def reset_preload_state(monkeypatch):
    monkeypatch.setattr(onnx_utils, "_cuda_libraries_preloaded", False)


@pytest.mark.parametrize("requested, available", [
    ("cuda,cpu", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
    ("tensorrt,cuda", ["TensorrtExecutionProvider", "CUDAExecutionProvider",
                       "CPUExecutionProvider"]),
])
def test_preload_dlls_before_gpu_session(monkeypatch, requested, available):
    calls = []
    preload_dlls = Mock(side_effect=lambda: calls.append("preload"))
    session = Mock(side_effect=lambda *args, **kwargs: calls.append("session"))
    build(monkeypatch, requested, available, preload_dlls=preload_dlls, session=session)
    build(monkeypatch, requested, available, preload_dlls=preload_dlls, session=session)

    # the libraries are loaded once per process, before the first session is built
    assert calls == ["preload", "session", "session"]


@pytest.mark.parametrize("requested, available", [
    ("cuda,cpu", ["CPUExecutionProvider"]),
    ("cpu", ["CUDAExecutionProvider", "CPUExecutionProvider"]),
    ("coreml", ["CoreMLExecutionProvider", "CPUExecutionProvider"]),
])
def test_no_preload_without_gpu_provider(monkeypatch, requested, available):
    preload_dlls = Mock()
    build(monkeypatch, requested, available, preload_dlls=preload_dlls)
    preload_dlls.assert_not_called()


def test_older_onnxruntime_without_preload_dlls(monkeypatch):
    runtime = build(monkeypatch, "cuda", ["CUDAExecutionProvider", "CPUExecutionProvider"])
    runtime.InferenceSession.assert_called_once()


def test_preload_failure_does_not_stop_the_session(monkeypatch):
    preload_dlls = Mock(side_effect=OSError("cudnn not found"))
    runtime = build(monkeypatch, "cuda", ["CUDAExecutionProvider", "CPUExecutionProvider"],
                    preload_dlls=preload_dlls)
    preload_dlls.assert_called_once_with()
    runtime.InferenceSession.assert_called_once()
