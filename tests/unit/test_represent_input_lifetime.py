# built-in dependencies
import weakref
from types import SimpleNamespace

# 3rd party dependencies
import numpy as np
import pytest

# project dependencies
from deepface import DeepFace
from deepface.modules import modeling, preprocessing


@pytest.mark.parametrize("kind", ["single", "list", "numpy_batch"])
@pytest.mark.parametrize("normalization", ["base", "Facenet"])
@pytest.mark.parametrize("return_face", [False, True])
def test_preprocessed_faces_are_released_before_inference(
    monkeypatch, kind, normalization, return_face
):
    images = [
        np.full((8, 12, 3), color, dtype=np.uint8)
        for color in ([20, 100, 220], [60, 180, 90], [200, 80, 30])
    ]
    if kind == "single":
        images = images[:1]
        source = images[0]
    elif kind == "list":
        source = images
    else:
        source = np.stack(images)
    originals = [image.copy() for image in images]
    expected_faces = np.concatenate(
        [
            preprocessing.normalize_input(
                preprocessing.resize_image(image, target_size=(4, 6)),
                normalization=normalization,
            )
            for image in images
        ]
    )
    expected_embeddings = expected_faces.mean(axis=(1, 2)).tolist()
    preprocessed_refs = []
    normalize_input = preprocessing.normalize_input

    def track_preprocessed(*args, **kwargs):
        face = normalize_input(*args, **kwargs)
        preprocessed_refs.append(weakref.ref(face))
        return face

    def forward(batch):
        # Concatenation owns these pixels now: the individual arrays need not
        # stay alive alongside the model's input and inference workspaces.
        assert len(preprocessed_refs) == len(images)
        assert all(ref() is None for ref in preprocessed_refs)
        np.testing.assert_array_equal(batch, expected_faces)
        embeddings = batch.mean(axis=(1, 2)).tolist()
        return embeddings[0] if len(embeddings) == 1 else embeddings

    model = SimpleNamespace(input_shape=(6, 4), forward=forward)
    monkeypatch.setattr(modeling, "build_model", lambda **kwargs: model)
    monkeypatch.setattr(preprocessing, "normalize_input", track_preprocessed)

    results = DeepFace.represent(
        source,
        detector_backend="skip",
        normalization=normalization,
        return_face=return_face,
    )

    faces = results if kind == "single" else [face for item in results for face in item]
    assert len(results) == len(images)
    assert len(faces) == len(images)
    for index, face in enumerate(faces):
        assert face["embedding"] == expected_embeddings[index]
        assert face["facial_area"] == {"x": 0, "y": 0, "w": 12, "h": 8}
        assert face["face_confidence"] == 0
        if return_face:
            np.testing.assert_array_equal(face["face"], expected_faces[index])
        else:
            assert "face" not in face
        np.testing.assert_array_equal(images[index], originals[index])


def test_released_inputs_keep_real_pytorch_representations(monkeypatch):
    torch = pytest.importorskip("torch")
    from deepface.models.facial_recognition.pytorch.DeepID import (
        DeepIdClient,
        DeepIdNet,
    )

    with torch.random.fork_rng():
        torch.manual_seed(17)
        client = object.__new__(DeepIdClient)
        client.input_shape = (47, 55)
        client.device = torch.device("cpu")
        client.model = DeepIdNet().eval()

    images = np.random.default_rng(7).integers(
        0, 256, size=(2, 64, 64, 3), dtype=np.uint8
    )
    expected_faces = np.concatenate(
        [preprocessing.resize_image(image, target_size=(55, 47)) for image in images]
    )
    expected = client.forward(expected_faces)
    preprocessed_refs = []
    normalize_input = preprocessing.normalize_input
    original_forward = client.forward

    def track_preprocessed(*args, **kwargs):
        face = normalize_input(*args, **kwargs)
        preprocessed_refs.append(weakref.ref(face))
        return face

    def forward(batch):
        assert len(preprocessed_refs) == 2
        assert all(ref() is None for ref in preprocessed_refs)
        return original_forward(batch)

    monkeypatch.setattr(client, "forward", forward)
    monkeypatch.setattr(modeling, "build_model", lambda **kwargs: client)
    monkeypatch.setattr(preprocessing, "normalize_input", track_preprocessed)

    results = DeepFace.represent(images, model_name="DeepID", detector_backend="skip")
    np.testing.assert_array_equal(
        [faces[0]["embedding"] for faces in results], expected
    )
