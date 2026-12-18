import base64

import cv2
import numpy as np
import pytest

from deepface.commons import image_utils


@pytest.mark.parametrize("image_type", ["jpeg", "png"])
def test_base64_image_with_only_a_valid_header_raises_decode_error(image_type):
    pixels = np.array([[[12, 34, 56], [255, 0, 0]]], dtype=np.uint8)
    encoded, contents = cv2.imencode(f".{image_type}", pixels)
    assert encoded
    prefix = f"data:image/{image_type};base64,"
    header = base64.b64encode(contents[:8]).decode("ascii")

    with pytest.raises(ValueError, match="Failed to decode image"):
        image_utils.load_image(prefix + header)

    image, _ = image_utils.load_image(prefix + base64.b64encode(contents).decode("ascii"))
    np.testing.assert_array_equal(image, cv2.imdecode(contents, cv2.IMREAD_COLOR))
