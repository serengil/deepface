"""Frame acquisition must preserve raw faces and frozen display/recording output."""

from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from deepface.modules import streaming


@pytest.mark.parametrize(
    "frame_count,no_face_frames,quit_at,expected_display,expected_recognition",
    [
        (10, set(), None, [1, 2, 2, 4, 5, 6, 6, 8, 9, 10], [2, 6, 10]),
        (10, {2}, None, [1, 2, 3, 4, 4, 6, 7, 8, 8, 10], [4, 8]),
        (10, set(), 3, [1, 2, 2], [2]),
        (1, set(), None, [1], []),
        (0, set(), None, [], []),
    ],
)
def test_raw_faces_and_recording_across_freeze_transitions(
    monkeypatch,
    tmp_path,
    frame_count,
    no_face_frames,
    quit_at,
    expected_display,
    expected_recognition,
):
    frame = 0
    displayed = []
    displayed_hashes = []
    recorded_hashes = []
    recognition_frames = []

    def read():
        nonlocal frame
        if frame == frame_count:
            return False, None
        frame += 1
        return True, np.full((320, 480, 3), frame, dtype=np.uint8)

    capture = Mock()
    capture.isOpened.return_value = True
    capture.get.side_effect = [480, 320, 1]
    capture.read.side_effect = read
    writer = Mock()
    writer.isOpened.return_value = True
    writer.write.side_effect = lambda img: recorded_hashes.append(sha256(img).hexdigest())

    def show(_, img):
        displayed.append(int(img[-1, -1, 0]))
        displayed_hashes.append(sha256(img).hexdigest())

    def recognize(detected_face, **kwargs):
        if frame:  # The initial dummy gallery search happens before capture starts.
            np.testing.assert_array_equal(
                detected_face, np.full((160, 160, 3), frame, dtype=np.uint8)
            )
            recognition_frames.append(frame)
        return None, None, 0

    monkeypatch.setattr(streaming, "__validate_opencv_gui", lambda: None)
    monkeypatch.setattr(streaming, "build_demography_models", lambda **kwargs: None)
    monkeypatch.setattr(streaming, "build_facial_recognition_model", lambda **kwargs: None)
    monkeypatch.setattr(streaming, "search_identity", recognize)
    monkeypatch.setattr(
        streaming,
        "grab_facial_areas",
        lambda **kwargs: [] if frame in no_face_frames else [(120, 100, 160, 160, True, 1)],
    )
    monkeypatch.setattr(streaming, "time", SimpleNamespace(time=lambda: float(frame)))
    monkeypatch.setattr(streaming.cv2, "VideoCapture", lambda source: capture)
    monkeypatch.setattr(streaming.cv2, "VideoWriter", lambda *args: writer)
    monkeypatch.setattr(streaming.cv2, "imshow", show)
    monkeypatch.setattr(streaming.cv2, "waitKey", lambda _: ord("q") if frame == quit_at else -1)
    destroy_windows = Mock()
    monkeypatch.setattr(streaming.cv2, "destroyAllWindows", destroy_windows)

    streaming.analysis(
        "gallery",
        enable_face_analysis=False,
        time_threshold=1,
        frame_threshold=2,
        output_path=str(tmp_path / "recording.mp4"),
    )

    assert displayed == expected_display
    assert recognition_frames == expected_recognition
    assert recorded_hashes == displayed_hashes
    capture.release.assert_called_once()
    writer.release.assert_called_once()
    destroy_windows.assert_called_once()
