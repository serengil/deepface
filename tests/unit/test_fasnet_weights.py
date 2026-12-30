"""FasNet weights are legacy torch files, which torch 2.16+ rejects unless weights_only=False."""

# built-in dependencies
import hashlib
import os

# 3rd party dependencies
import pytest

torch = pytest.importorskip("torch")

# project dependencies
from deepface.commons import weight_utils
from deepface.models.spoofing.pytorch import FasNet, FasNetBackbone


@pytest.fixture
def models(tmp_path, monkeypatch):
    monkeypatch.setattr(
        weight_utils,
        "download_weights_if_necessary",
        lambda file_name, source_url: str(tmp_path / file_name),
    )
    first_model = FasNetBackbone.MiniFASNetV2(conv6_kernel=(5, 5))
    second_model = FasNetBackbone.MiniFASNetV1SE(conv6_kernel=(5, 5))
    return {
        tmp_path / "2.7_80x80_MiniFASNetV2.pth": first_model,
        tmp_path / "4_0_0_80x80_MiniFASNetV1SE.pth": second_model,
    }


def save(models, legacy):
    for path, model in models.items():
        torch.save(model.state_dict(), path, _use_new_zipfile_serialization=not legacy)


def assert_loaded(fasnet, models):
    for actual, expected in zip((fasnet.first_model, fasnet.second_model), models.values()):
        expected = expected.state_dict()
        assert actual.state_dict().keys() == expected.keys()
        for key, value in actual.state_dict().items():
            assert torch.equal(value.cpu(), expected[key])


def test_fasnet_loads_legacy_weight_files(models, monkeypatch):
    save(models, legacy=True)
    hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in models]
    monkeypatch.setattr(FasNet, "FIRST_WEIGHTS_SHA256", hashes[0], raising=False)
    monkeypatch.setattr(FasNet, "SECOND_WEIGHTS_SHA256", hashes[1], raising=False)

    assert_loaded(FasNet.Fasnet(), models)


def test_fasnet_loads_resaved_weight_files(models):
    # the zip format is readable in the safe mode, so the hash does not matter
    save(models, legacy=False)

    assert_loaded(FasNet.Fasnet(), models)


class Payload:
    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return os.mkdir, (self.path,)


@pytest.mark.parametrize("legacy", [True, False])
def test_fasnet_rejects_unexpected_weight_files(models, tmp_path, legacy):
    executed = tmp_path / "executed"
    for path in models:
        torch.save(
            {"weight": Payload(str(executed))}, path, _use_new_zipfile_serialization=not legacy
        )

    with pytest.raises(ValueError, match="not the expected weight file"):
        FasNet.Fasnet()
    assert not executed.exists()
