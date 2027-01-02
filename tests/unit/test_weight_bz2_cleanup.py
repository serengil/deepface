# built-in dependencies
import bz2
from pathlib import Path

# project dependencies
from deepface.commons import weight_utils


def test_bz2_decompression_closes_file_handle(monkeypatch, tmp_path):
    weights_dir = tmp_path / ".deepface" / "weights"
    weights_dir.mkdir(parents=True)
    target_file = weights_dir / "sample.bin"
    archive_path = weights_dir / "sample.bin.bz2"
    payload = b"compressed weights payload"
    archive_path.write_bytes(bz2.compress(payload))

    monkeypatch.setattr(weight_utils.folder_utils, "get_deepface_home", lambda: str(tmp_path))
    monkeypatch.setattr(weight_utils, "ensure_source_is_reachable", lambda url: None)

    def fake_download(url, output, quiet):
        assert Path(output) == archive_path
        return output

    monkeypatch.setattr(weight_utils.gdown, "download", fake_download)

    real_bz2_file = bz2.BZ2File
    opened = []

    def tracking_bz2_file(*args, **kwargs):
        handle = real_bz2_file(*args, **kwargs)
        opened.append(handle)
        return handle

    monkeypatch.setattr(weight_utils.bz2, "BZ2File", tracking_bz2_file)

    result = weight_utils.download_weights_if_necessary(
        "sample.bin", "https://example.com/sample.bin.bz2", compress_type="bz2"
    )

    assert Path(result) == target_file
    assert target_file.read_bytes() == payload
    assert len(opened) == 1
    assert opened[0].closed is True
