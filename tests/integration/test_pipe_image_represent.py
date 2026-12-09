"""Run real pipe input through Haar detection, alignment and the SFace model."""

from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from deepface import DeepFace


@pytest.mark.parametrize("buffering", [0, -1], ids=["raw", "buffered"])
def test_sface_pipe_input_matches_image_path(buffering):
    image_path = Path(__file__).resolve().parents[1] / "unit" / "dataset" / "img1.jpg"
    options = dict(model_name="SFace", detector_backend="opencv", enforce_detection=True)
    expected = DeepFace.represent(str(image_path), **options)
    assert len(expected) == 1
    assert len(expected[0]["embedding"]) == 128
    assert np.isfinite(expected[0]["embedding"]).all()

    # The separate writer lets images larger than the pipe buffer be streamed.
    command = [
        sys.executable,
        "-c",
        "import sys; from pathlib import Path; "
        "sys.stdout.buffer.write(Path(sys.argv[1]).read_bytes())",
        str(image_path),
    ]
    with subprocess.Popen(command, stdout=subprocess.PIPE, bufsize=buffering) as producer:
        assert producer.stdout is not None
        assert not producer.stdout.seekable()
        actual = DeepFace.represent(producer.stdout, **options)
        assert not producer.stdout.closed
        assert producer.wait(timeout=30) == 0

    assert actual == expected
