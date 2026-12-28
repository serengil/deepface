# built-in dependencies
import os
import shutil

# 3rd party dependencies
import pytest

# project dependencies
from deepface.commons import image_utils

IMG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset", "img1.jpg")


def make_gallery(tmp_path):
    gallery = tmp_path / "gallery"
    gallery.mkdir()
    shutil.copy(IMG, gallery / "alice.jpg")
    try:
        (gallery / "bob.jpg").symlink_to(tmp_path / "moved_away.jpg")
    except OSError:
        pytest.skip("symlinks are not supported here")
    return gallery


@pytest.mark.parametrize("lister", [image_utils.list_images, image_utils.yield_images])
def test_broken_symlink_is_skipped(lister, tmp_path):
    gallery = make_gallery(tmp_path)

    assert list(lister(str(gallery))) == [str(gallery / "alice.jpg")]


@pytest.mark.parametrize("lister", [image_utils.list_images, image_utils.yield_images])
def test_working_symlink_is_still_listed(lister, tmp_path):
    gallery = make_gallery(tmp_path)
    (gallery / "carol.jpg").symlink_to(IMG)

    assert sorted(lister(str(gallery))) == [
        str(gallery / "alice.jpg"),
        str(gallery / "carol.jpg"),
    ]
