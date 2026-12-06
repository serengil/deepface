"""Precalculated embeddings do not require loading recognition weights."""

import numpy as np
import pytest

from deepface.commons import backend_utils
from deepface.modules import modeling, verification
from deepface.modules.exceptions import DataTypeError, DimensionMismatchError, UnimplementedError

MODELS = [
    ("VGG-Face", 4096),
    ("OpenFace", 128),
    ("Facenet", 128),
    ("Facenet512", 512),
    ("DeepFace", 4096),
    ("DeepID", 160),
    ("Dlib", 128),
    ("ArcFace", 512),
    ("SFace", 128),
    ("GhostFaceNet", 512),
    ("Buffalo_L", 512),
]


@pytest.fixture(params=backend_utils.BACKENDS)
def backend(request, monkeypatch):
    if not backend_utils.is_backend_available(request.param):
        pytest.skip(f"{request.param} backend engine is not installed")
    monkeypatch.setattr(backend_utils, "_backend_engine", request.param)
    monkeypatch.setattr(
        modeling, "cached_models", {task: {} for task in modeling.AVAILABLE_MODELS}, raising=False
    )
    return request.param


def forbid_model_construction(monkeypatch, model_name):
    model_class = modeling.get_model_class("facial_recognition", model_name)

    def unexpected_constructor(_self):
        pytest.fail("Verification of stored embeddings constructed a recognition model")

    monkeypatch.setattr(model_class, "__init__", unexpected_constructor)


@pytest.mark.parametrize("model_name, dimensions", MODELS)
@pytest.mark.parametrize(
    "metric, expected", [("cosine", 1.0), ("angular", 0.5), ("euclidean", 2**0.5)]
)
def test_precalculated_vectors_keep_distances_without_model_weights(
    backend, monkeypatch, model_name, dimensions, metric, expected
):
    forbid_model_construction(monkeypatch, model_name)
    first = [1.0] + [0.0] * (dimensions - 1)
    second = [0.0, 1.0] + [0.0] * (dimensions - 2)

    different = verification.verify(
        first, second, model_name=model_name, distance_metric=metric, threshold=0.25, silent=True
    )
    same = verification.verify(
        first, first, model_name=model_name, distance_metric=metric, threshold=0.25, silent=True
    )

    assert different["distance"] == pytest.approx(expected, abs=1e-6)
    assert not different["verified"]
    assert same["distance"] == pytest.approx(0.0, abs=1e-6)
    assert same["verified"]
    assert same["facial_areas"]["img1"]["x"] is None
    assert same["facial_areas"]["img2"]["x"] is None
    assert modeling.cached_models["facial_recognition"] == {}


@pytest.mark.parametrize("model_name, dimensions", MODELS)
@pytest.mark.parametrize("image_index", [1, 2])
def test_incorrect_embedding_dimensions_fail_without_model_weights(
    backend, monkeypatch, model_name, dimensions, image_index
):
    forbid_model_construction(monkeypatch, model_name)
    inputs = [[1.0] * dimensions, [1.0] * dimensions]
    inputs[image_index - 1].pop()

    with pytest.raises(
        DimensionMismatchError,
        match=f"{image_index}-th image has {dimensions - 1} dimensions input",
    ):
        verification.verify(*inputs, model_name=model_name, silent=True)


def test_custom_distance_and_invalid_values_do_not_load_weights(backend, monkeypatch):
    forbid_model_construction(monkeypatch, "Facenet")
    values = [1.0] * 128
    result = verification.verify(
        values,
        [2.0] * 128,
        model_name="Facenet",
        distance_metric=lambda first, second: float(np.sum(np.abs(first - second))),
        threshold=100.0,
        silent=True,
    )
    assert result["distance"] == 128.0
    assert not result["verified"]
    with pytest.raises(DataTypeError):
        verification.verify(["invalid"] * 128, values, model_name="Facenet", silent=True)
    with pytest.raises(UnimplementedError):
        verification.verify(values, values, model_name="unknown", silent=True)


@pytest.mark.parametrize("image_index", [1, 2])
def test_mixed_image_and_embedding_still_runs_inference(monkeypatch, image_index):
    torch = pytest.importorskip("torch")
    from deepface.models.facial_recognition.pytorch.TorchFacialRecognition import (
        TorchFacialRecognition,
    )

    monkeypatch.setattr(backend_utils, "_backend_engine", backend_utils.PYTORCH)
    client = TorchFacialRecognition()
    client.model_name = "Facenet"
    client.input_shape = (8, 8)
    client.output_shape = 128
    client.device = torch.device("cpu")
    linear = torch.nn.Linear(3, 128, bias=False)
    with torch.no_grad():
        linear.weight.fill_(1 / 3)
    client.model = torch.nn.Sequential(
        torch.nn.AdaptiveAvgPool2d(1), torch.nn.Flatten(1), linear
    ).eval()
    calls = []
    client.model.register_forward_hook(lambda _model, _inputs, _output: calls.append(True))
    monkeypatch.setattr(
        modeling,
        "cached_models",
        {
            task: {"Facenet": client} if task == "facial_recognition" else {}
            for task in modeling.AVAILABLE_MODELS
        },
        raising=False,
    )
    inputs = [[64 / 255.0] * 128, [64 / 255.0] * 128]
    inputs[image_index - 1] = np.full((8, 8, 3), 64, dtype=np.uint8)

    result = verification.verify(
        *inputs,
        model_name="Facenet",
        detector_backend="skip",
        align=False,
        distance_metric="euclidean",
        threshold=1e-5,
        silent=True,
    )
    assert result["verified"]
    assert result["distance"] == pytest.approx(0.0, abs=1e-6)
    assert calls == [True]
    assert result["facial_areas"][f"img{image_index}"]["w"] == 8
    assert result["facial_areas"][f"img{3 - image_index}"]["w"] is None
