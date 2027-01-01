# built-in dependencies
import os
from typing import Any, Callable, Dict, List, Optional, Tuple, Union, cast

# 3rd party dependencies
import numpy as np
from numpy.typing import NDArray

# project dependencies
from deepface.commons import weight_utils
from deepface.commons.logger import Logger

logger = Logger()

# onnxruntime is an optional dependency, so it is imported only when a session is built.

# graphs exported from the pytorch models take channels last - (n, X, X, c) shaped - inputs
# as the tensorflow backend does. So, neither torch nor tensorflow is required to run them.

# set this environment variable to run onnx graphs on other execution providers, in the
# order of precedence, e.g. DEEPFACE_ONNX_PROVIDERS=coreml or DEEPFACE_ONNX_PROVIDERS=tensorrt,cuda
# providers the application registers with onnxruntime.register_execution_provider_library before
# the first model is built, such as the ones Windows ML installs, can be listed as well
PROVIDERS_ENV_VAR = "DEEPFACE_ONNX_PROVIDERS"

# runs on cpu unless onnxruntime-gpu is installed
DEFAULT_PROVIDERS = "cuda,cpu"

PROVIDERS = {
    "cpu": "CPUExecutionProvider",
    "cuda": "CUDAExecutionProvider",
    "tensorrt": "TensorrtExecutionProvider",
    "coreml": "CoreMLExecutionProvider",
    "directml": "DmlExecutionProvider",
    "openvino": "OpenVINOExecutionProvider",
    "rocm": "ROCMExecutionProvider",
    "qnn": "QNNExecutionProvider",
    "webgpu": "WebGpuExecutionProvider",
    "amdgpu": "AMDGPUExecutionProvider",
    "migraphx": "MIGraphXExecutionProvider",
    "vitisai": "VitisAIExecutionProvider",
    "nvtensorrtrtx": "NvTensorRTRTXExecutionProvider",
}


def build_session(
    file_name: str, source_url: Union[str, List[str]], dynamic_shapes: bool = False
) -> Any:
    """
    Download an onnx graph if necessary and load it into an inference session
    Args:
        file_name (str): name of the onnx file under the weights folder
        source_url (str or list): url(s) to download the onnx file from
        dynamic_shapes (bool): drop the input and output shapes the graph declares, so
            graphs exported with a fixed input shape accept any shape
    Returns:
        session (onnxruntime.InferenceSession)
    """
    # onnxruntime is an optional dependency, enforce it to be installed if a model is built
    try:
        import onnxruntime as ort
    except ModuleNotFoundError as err:
        raise ImportError(
            "onnxruntime is an optional dependency, ensure the library is installed. "
            "Please install using 'pip install onnxruntime' or "
            "'pip install onnxruntime-gpu' to run it on a gpu."
        ) from err

    weight_file = weight_utils.download_weights_if_necessary(
        file_name=file_name, source_url=source_url
    )

    registered = find_registered_devices(ort)
    providers = resolve_providers(
        list(dict.fromkeys([*ort.get_available_providers(), *registered]))
    )

    if PROVIDERS["cuda"] in providers or PROVIDERS["tensorrt"] in providers:
        preload_cuda_libraries(ort)

    # only log errors, some graphs (e.g. sface) flood stderr with harmless optimization warnings
    session_options = ort.SessionOptions()
    session_options.log_severity_level = 3
    if PROVIDERS["directml"] in providers:
        # DirectML does not support memory patterns or parallel graph execution.
        session_options.enable_mem_pattern = False
        session_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    try:
        model: Union[str, bytes] = weight_file
        if dynamic_shapes:
            with open(weight_file, "rb") as f:
                model = strip_io_shapes(f.read())
        if any(provider in registered for provider in providers):
            add_providers(session_options, providers, registered)
            # providers given to the session would override the ones in its options
            return ort.InferenceSession(model, sess_options=session_options)
        return ort.InferenceSession(model, sess_options=session_options, providers=providers)
    except Exception as err:
        raise ValueError(
            f"An exception occurred while loading the onnx graph from {weight_file}."
            "This might have happened due to an interruption during the download."
            "You may want to delete it and allow DeepFace to download it again during the next run."
            "If the issue persists, consider downloading the file directly from the source "
            "and copying it to the target folder."
        ) from err


# onnxruntime.preload_dlls is called at most once per process
_cuda_libraries_preloaded = False


def preload_cuda_libraries(ort: Any) -> None:
    """
    Load the CUDA and cuDNN libraries that onnxruntime-gpu needs before the first session
    that runs on cuda or tensorrt is built. When these libraries come from pip packages
    (e.g. nvidia-cudnn-cu12) instead of a system wide install, onnxruntime does not find
    them by itself and the session silently falls back to cpu.
    Args:
        ort (module): onnxruntime
    """
    global _cuda_libraries_preloaded  # pylint: disable=global-statement
    if _cuda_libraries_preloaded:
        return
    _cuda_libraries_preloaded = True

    # onnxruntime offers preload_dlls since 1.21
    preload_dlls = getattr(ort, "preload_dlls", None)
    if preload_dlls is None:
        return

    try:
        preload_dlls()
    except Exception as err:  # pylint: disable=broad-except
        # the libraries may still be found on the system path, so do not fail here
        logger.debug(f"onnxruntime.preload_dlls failed: {err}")


def find_registered_devices(ort: Any) -> Dict[str, Any]:
    """
    Find the execution providers the application registered with
    onnxruntime.register_execution_provider_library, if DEEPFACE_ONNX_PROVIDERS is set
    Args:
        ort (module): onnxruntime
    Returns:
        devices (dict): provider names to the first device (onnxruntime.OrtEpDevice) of each,
            onnxruntime lists npus first, then gpus and cpus
    """
    # onnxruntime offers get_ep_devices since 1.23
    get_ep_devices = getattr(ort, "get_ep_devices", None)
    if get_ep_devices is None or not os.environ.get(PROVIDERS_ENV_VAR):
        return {}

    available = ort.get_available_providers()
    devices: Dict[str, Any] = {}
    for device in get_ep_devices():
        # some built-in providers are listed here too, but only registered ones have a library
        # path. onnxruntime 1.23 has no such path, it leaves registered ones out of available.
        if "library_path" in device.ep_metadata or device.ep_name not in available:
            devices.setdefault(device.ep_name, device)
    return devices


def add_providers(session_options: Any, providers: List[str], registered: Dict[str, Any]) -> None:
    """
    Add execution providers to the session options in the given order. Registered providers must
    be added with their devices, because onnxruntime silently runs on cpu when some of them
    (e.g. OpenVINO and QNN) are given to the session by name.
    Args:
        session_options (onnxruntime.SessionOptions)
        providers (list): providers found with resolve_providers
        registered (dict): devices found with find_registered_devices
    """
    for provider in providers:
        if provider in registered:
            session_options.add_provider_for_devices([registered[provider]], {})
            continue
        try:
            session_options.add_provider(provider, {})
        except Exception as err:  # pylint: disable=broad-except
            # the other providers in the list can still run the graph
            logger.warn(f"Skipping {provider} set in {PROVIDERS_ENV_VAR}: {err}")


def resolve_providers(available: List[str]) -> List[str]:
    """
    Find the execution providers DEEPFACE_ONNX_PROVIDERS lists, skipping the ones
    the installed onnxruntime does not offer
    Args:
        available (list): providers the installed onnxruntime offers
    Returns:
        providers (list)
    """
    requested = os.environ.get(PROVIDERS_ENV_VAR) or DEFAULT_PROVIDERS
    names = requested.lower().replace(" ", "").split(",")

    providers = []
    for name in names:
        if name not in PROVIDERS:
            raise ValueError(f"{PROVIDERS_ENV_VAR} must list some of {list(PROVIDERS)}")
        if PROVIDERS[name] in available and PROVIDERS[name] not in providers:
            providers.append(PROVIDERS[name])

    # warn if the user explicitly asked for accelerators but none of them is installed,
    # otherwise graphs silently run on cpu
    accelerators = [PROVIDERS[name] for name in names if name != "cpu"]
    if (
        os.environ.get(PROVIDERS_ENV_VAR)
        and accelerators
        and not any(provider in providers for provider in accelerators)
    ):
        logger.warn(
            f"None of {accelerators} set in {PROVIDERS_ENV_VAR} is offered by the installed "
            f"onnxruntime, which offers {available}. Falling back to cpu. You may need to "
            "install the matching package, e.g. onnxruntime-gpu for cuda, or to register the "
            "provider before building a model."
        )

    # cpu is the last resort for the operations other providers do not support
    if PROVIDERS["cpu"] not in providers:
        providers.append(PROVIDERS["cpu"])

    logger.debug(f"onnx graphs run on {providers}")
    return providers


def run_session(session: Any, img: NDArray[Any]) -> NDArray[Any]:
    """
    Feed channels last images into an onnx inference session
    Args:
        session (onnxruntime.InferenceSession): session built with build_session
        img (np.ndarray): (X, X, c) or (n, X, X, c) shaped images
    Returns:
        outputs (np.ndarray): (n, ...) shaped outputs of the graph
    """
    if img.ndim == 3:
        img = np.expand_dims(img, axis=0)

    if img.ndim != 4 or img.shape[0] < 1:
        raise ValueError(f"Input image must be (n, X, X, c) shaped but it is {img.shape}")

    inputs = {session.get_inputs()[0].name: np.ascontiguousarray(img, dtype=np.float32)}
    return cast(NDArray[Any], session.run(None, inputs)[0])


def strip_io_shapes(model: bytes) -> bytes:
    """
    Drop the shapes declared for the inputs and outputs of a serialized onnx graph, so
    onnxruntime does not reject inputs in other shapes. The onnx package is not a dependency,
    so the protobuf wire format is edited directly.
    Args:
        model (bytes): serialized ModelProto
    Returns:
        model (bytes): serialized ModelProto without input and output shapes
    """

    def tensor_type(buf: bytes) -> bytes:
        # TypeProto.Tensor.shape = 2
        return edit_fields(buf, {2: None})

    def type_proto(buf: bytes) -> bytes:
        # TypeProto.tensor_type = 1
        return edit_fields(buf, {1: tensor_type})

    def value_info(buf: bytes) -> bytes:
        # ValueInfoProto.type = 2
        return edit_fields(buf, {2: type_proto})

    def graph(buf: bytes) -> bytes:
        # GraphProto.input = 11, GraphProto.output = 12
        return edit_fields(buf, {11: value_info, 12: value_info})

    # ModelProto.graph = 7
    return edit_fields(model, {7: graph})


def edit_fields(buf: bytes, edits: Dict[int, Optional[Callable[[bytes], bytes]]]) -> bytes:
    """
    Edit the length delimited fields of a serialized protobuf message
    Args:
        buf (bytes): serialized message
        edits (dict): field numbers to the functions editing their payloads,
            None drops the field
    Returns:
        buf (bytes): edited message
    """
    out = bytearray()
    pos = 0
    while pos < len(buf):
        start = pos
        key, pos = read_varint(buf, pos)
        key_end = pos
        field_number, wire_type = key >> 3, key & 7
        if wire_type == 0:
            _, pos = read_varint(buf, pos)
        elif wire_type == 1:
            pos += 8
        elif wire_type == 5:
            pos += 4
        elif wire_type == 2:
            length, payload_start = read_varint(buf, pos)
            pos = payload_start + length
            if field_number in edits:
                edit = edits[field_number]
                if edit is not None:
                    payload = edit(buf[payload_start:pos])
                    out += buf[start:key_end]
                    out += encode_varint(len(payload)) + payload
                continue
        else:
            raise ValueError(f"Unsupported protobuf wire type {wire_type}")
        out += buf[start:pos]
    return bytes(out)


def read_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    """
    Read a protobuf varint
    Args:
        buf (bytes): serialized message
        pos (int): position of the varint
    Returns:
        value (int), pos (int): decoded value and the position after it
    """
    value, shift = 0, 0
    while True:
        byte = buf[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if byte < 0x80:
            return value, pos
        shift += 7


def encode_varint(value: int) -> bytes:
    """
    Encode a protobuf varint
    Args:
        value (int): non negative value
    Returns:
        encoded (bytes)
    """
    out = bytearray()
    while value >= 0x80:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)
