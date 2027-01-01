# built-in dependencies
import sys
from types import SimpleNamespace
from unittest.mock import Mock

# 3rd party dependencies
import pytest

# project dependencies
from deepface.commons import onnx_utils
from deepface.commons.logger import Logger

CPU = "CPUExecutionProvider"
CUDA = "CUDAExecutionProvider"
DML = "DmlExecutionProvider"
OPENVINO = "OpenVINOExecutionProvider"
QNN = "QNNExecutionProvider"


class SessionOptions:
    def __init__(self):
        self.enable_mem_pattern = True
        self.execution_mode = "parallel"
        self.added = []

    def add_provider(self, name, options):
        if name == CUDA:
            raise RuntimeError("cuda libraries are missing")
        self.added.append(name)

    def add_provider_for_devices(self, devices, options):
        self.added.append(devices)


def device(name, **ep_metadata):
    return SimpleNamespace(ep_name=name, ep_metadata=ep_metadata)


def build(monkeypatch, requested, available, devices=None):
    """Build a session on a fake onnxruntime, return its options and the providers it is given"""
    runtime = SimpleNamespace(
        get_available_providers=lambda: available,
        SessionOptions=SessionOptions,
        ExecutionMode=SimpleNamespace(ORT_SEQUENTIAL="sequential"),
        InferenceSession=Mock(),
    )
    if devices is not None:
        runtime.get_ep_devices = Mock(return_value=devices)
    monkeypatch.setitem(sys.modules, "onnxruntime", runtime)
    if requested is None:
        monkeypatch.delenv(onnx_utils.PROVIDERS_ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(onnx_utils.PROVIDERS_ENV_VAR, requested)
    monkeypatch.setattr(onnx_utils.weight_utils, "download_weights_if_necessary",
                        lambda **kwargs: "model.onnx")

    onnx_utils.build_session("model.onnx", "https://example.com/model.onnx")

    runtime.InferenceSession.assert_called_once()
    kwargs = runtime.InferenceSession.call_args.kwargs
    return kwargs["sess_options"], kwargs.get("providers")


@pytest.fixture(name="warnings")
def fixture_warnings(monkeypatch):
    messages = []
    monkeypatch.setattr(
        Logger, "warn", lambda self, message, show_once=False: messages.append(message)
    )
    return messages


@pytest.mark.parametrize("available, ep_metadata", [
    # onnxruntime 1.23 does not list registered providers as available
    ([CPU], {}),
    # newer ones do, but still run on cpu when qnn is given to the session by name
    ([CPU, QNN], {"library_path": "qnn.dll"}),
])
def test_registered_provider_is_added_with_its_first_device(monkeypatch, warnings, available,
                                                            ep_metadata):
    npu, gpu = device(QNN, **ep_metadata), device(QNN, **ep_metadata)
    options, providers = build(monkeypatch, "qnn", available, [device(CPU), npu, gpu])

    assert len(options.added) == 2
    assert options.added[0][0] is npu and len(options.added[0]) == 1
    assert options.added[1] == CPU
    # providers given to the session would override the devices in its options
    assert providers is None
    assert warnings == []


def test_order_is_kept_with_built_in_providers(monkeypatch):
    openvino = device(OPENVINO, library_path="openvino.dll")
    options, providers = build(monkeypatch, "cpu,openvino,directml", [DML, CPU, OPENVINO],
                               [device(CPU), device(DML), openvino])

    assert options.added == [CPU, [openvino], DML]
    assert providers is None
    # directml settings apply as well
    assert options.enable_mem_pattern is False
    assert options.execution_mode == "sequential"


def test_built_in_provider_with_a_device_is_given_by_name(monkeypatch):
    options, providers = build(monkeypatch, "directml", [DML, CPU], [device(CPU), device(DML)])
    assert options.added == []
    assert providers == [DML, CPU]


@pytest.mark.parametrize("requested", [None, ""])
def test_registered_providers_are_ignored_by_default(monkeypatch, requested):
    devices = [device(CPU), device(QNN, library_path="qnn.dll")]
    options, providers = build(monkeypatch, requested, [CPU, QNN], devices)
    assert options.added == []
    assert providers == [CPU]
    sys.modules["onnxruntime"].get_ep_devices.assert_not_called()


@pytest.mark.parametrize("devices", [None, [device(CPU)]])
def test_warns_when_the_provider_is_not_registered(monkeypatch, warnings, devices):
    # devices is None on onnxruntime releases without get_ep_devices
    options, providers = build(monkeypatch, "qnn", [CPU], devices)
    assert options.added == []
    assert providers == [CPU]
    assert len(warnings) == 1
    assert QNN in warnings[0]


def test_built_in_provider_that_fails_is_skipped(monkeypatch, warnings):
    qnn = device(QNN, library_path="qnn.dll")
    options, _ = build(monkeypatch, "cuda,qnn", [CUDA, CPU, QNN], [device(CPU), qnn])
    assert options.added == [[qnn], CPU]
    assert len(warnings) == 1
    assert CUDA in warnings[0]
