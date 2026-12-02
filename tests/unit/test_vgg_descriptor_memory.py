"""Keep the PyTorch embedding model free of its unused identity classifier."""

import weakref

import pytest

torch = pytest.importorskip("torch")

from deepface.models.facial_recognition.pytorch import VGGFace  # noqa: E402


@pytest.fixture
def weights(tmp_path):
    # Save a complete checkpoint without downloading weights or writing 580 MB.
    # Expanded scalar tensors keep the real parameter shapes and strict-load keys.
    with torch.device("meta"):
        template = VGGFace.base_model()
    state = {
        name: torch.full((), 0.001 if name.endswith("bias") else 0.0001).expand(
            value.shape
        )
        for name, value in template.state_dict().items()
    }
    path = tmp_path / "vgg_face_weights.pth"
    torch.save(state, path)
    return path, state


def test_descriptor_releases_classifier_after_loading(monkeypatch, weights):
    path, _ = weights
    monkeypatch.setattr(
        VGGFace.weight_utils, "download_weights_if_necessary", lambda **_: str(path)
    )
    load_weights = VGGFace.load_model_weights
    images = torch.linspace(0, 1, 2 * 3 * 224 * 224).reshape(2, 3, 224, 224)
    reference = {}

    def load_and_record(model, weight_file):
        # The full classifier checkpoint must still load strictly before pruning.
        assert model.fc8 is not None
        model = load_weights(model, weight_file)
        reference["classifier"] = weakref.ref(model.fc8)
        reference["keys"] = {f"model.{name}" for name in model.state_dict()}
        reference["bytes"] = sum(
            p.numel() * p.element_size() for p in model.parameters()
        )
        with torch.no_grad():
            reference["embedding"] = model.embed(images)
        return model

    monkeypatch.setattr(VGGFace, "load_model_weights", load_and_record)
    descriptor = VGGFace.load_model()

    assert reference["classifier"]() is None
    assert (
        reference["bytes"]
        - sum(p.numel() * p.element_size() for p in descriptor.parameters())
        == 42_969_336
    )
    assert set(descriptor.state_dict()) == reference["keys"] - {
        "model.fc8.weight",
        "model.fc8.bias",
    }
    with torch.no_grad():
        embeddings = descriptor(images)
    assert embeddings.shape == (2, 4096)
    torch.testing.assert_close(embeddings, reference["embedding"], rtol=0, atol=0)
    assert not descriptor.training


def test_descriptor_keeps_strict_embedding_weight_loading(monkeypatch, weights):
    path, state = weights
    del state["conv1_1.weight"]
    torch.save(state, path)
    monkeypatch.setattr(
        VGGFace.weight_utils, "download_weights_if_necessary", lambda **_: str(path)
    )
    with pytest.raises(RuntimeError, match="conv1_1.weight"):
        VGGFace.load_model()


def test_base_model_keeps_identity_classifier():
    with torch.device("meta"):
        classifier = VGGFace.base_model()
    assert classifier.fc8.weight.shape == (2622, 4096, 1, 1)
    assert classifier.fc8.bias.shape == (2622,)
