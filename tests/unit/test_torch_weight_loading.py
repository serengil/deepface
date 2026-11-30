"""Checkpoint loading preserves model values and supports allocation-free construction."""

import pytest

torch = pytest.importorskip("torch")

from deepface.models.facial_recognition.pytorch.TorchFacialRecognition import (
    load_model_weights,
)


def make_model():
    return torch.nn.Sequential(torch.nn.Linear(5, 3), torch.nn.BatchNorm1d(3))


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("assign", [False, True])
def test_checkpoint_values_and_predictions(tmp_path, legacy, dtype, assign):
    torch.manual_seed(42)
    reference = make_model().to(dtype).eval()
    with torch.no_grad():
        reference[1].running_mean.copy_(torch.tensor([0.3, -0.4, 0.7]))
        reference[1].running_var.copy_(torch.tensor([0.2, 1.5, 2.0]))
        reference[1].num_batches_tracked.fill_(17)

    checkpoint = tmp_path / "weights.pth"
    torch.save(reference.state_dict(), checkpoint, _use_new_zipfile_serialization=not legacy)
    with torch.device("meta" if assign else "cpu"):
        model = make_model().to(dtype)
    before = list(model.parameters())
    loaded = load_model_weights(model, str(checkpoint), assign=assign)

    assert loaded is model
    assert all(not module.training for module in loaded.modules())
    assert all(parameter.device.type == "cpu" for parameter in loaded.parameters())
    if not assign:
        assert all(current is original for current, original in zip(loaded.parameters(), before))
    for name, value in reference.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], value, rtol=0, atol=0)

    samples = torch.tensor([[0.1, 0.2, -0.3, 0.4, -0.5], [1, 0, -1, 2, 3]], dtype=dtype)
    with torch.no_grad():
        torch.testing.assert_close(loaded(samples), reference(samples), rtol=0, atol=0)


@pytest.mark.parametrize("assign", [False, True])
@pytest.mark.parametrize(
    "source_dtype, target_dtype", [(torch.float32, torch.float64), (torch.float64, torch.float32)]
)
def test_loading_preserves_parameter_dtype(tmp_path, assign, source_dtype, target_dtype):
    reference = make_model().to(source_dtype).eval()
    checkpoint = tmp_path / "weights.pth"
    torch.save(reference.state_dict(), checkpoint)
    with torch.device("meta" if assign else "cpu"):
        model = make_model().to(target_dtype)
    before = list(model.parameters())

    load_model_weights(model, str(checkpoint), assign=assign)

    if not assign:
        assert all(current is original for current, original in zip(model.parameters(), before))
    for name, value in reference.state_dict().items():
        expected = value.to(target_dtype) if value.is_floating_point() else value
        torch.testing.assert_close(model.state_dict()[name], expected, rtol=0, atol=0)


@pytest.mark.parametrize("assign", [False, True])
def test_loading_keeps_strict_checkpoint_validation(tmp_path, assign):
    checkpoint = tmp_path / "weights.pth"
    torch.save({"unrelated.weight": torch.ones(3, 5)}, checkpoint)
    with torch.device("meta" if assign else "cpu"):
        model = make_model()

    with pytest.raises(RuntimeError, match="Missing key"):
        load_model_weights(model, str(checkpoint), assign=assign)


@pytest.mark.parametrize("assign", [False, True])
@pytest.mark.parametrize("has_metadata", [False, True])
def test_batch_norm_checkpoint_versions(tmp_path, assign, has_metadata):
    state = make_model().state_dict()
    del state["1.num_batches_tracked"]
    if not has_metadata:
        state = dict(state)
    checkpoint = tmp_path / "weights.pth"
    torch.save(state, checkpoint)
    with torch.device("meta" if assign else "cpu"):
        model = make_model()

    if has_metadata:
        with pytest.raises(RuntimeError, match="num_batches_tracked"):
            load_model_weights(model, str(checkpoint), assign=assign)
    else:
        load_model_weights(model, str(checkpoint), assign=assign)
        assert model[1].num_batches_tracked.device.type == "cpu"
        assert model[1].num_batches_tracked.item() == 0
        assert model.to("cpu") is model


@pytest.mark.parametrize("assign", [False, True])
def test_broken_checkpoint_keeps_download_guidance(tmp_path, assign):
    checkpoint = tmp_path / "weights.pth"
    checkpoint.write_bytes(b"incomplete checkpoint")
    with torch.device("meta" if assign else "cpu"):
        model = make_model()

    with pytest.raises(ValueError, match="interruption during the download"):
        load_model_weights(model, str(checkpoint), assign=assign)
