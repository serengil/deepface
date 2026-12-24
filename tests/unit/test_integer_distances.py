import numpy as np

from deepface.modules import verification


def test_integer_euclidean_is_symmetric_for_unsigned_inputs():
    low = np.array([0, 0], dtype=np.uint8)
    high = np.array([255, 0], dtype=np.uint8)
    distance = verification.find_euclidean_distance
    assert distance(low, high) == distance(high, low) == 255
    np.testing.assert_allclose(distance(np.stack([low, high]), high[None, :]), [[255, 0]])


def test_signed_dot_products_match_float_distances():
    left = np.array([100, 100], dtype=np.int8)
    right = np.array([100, 0], dtype=np.int8)
    for distance in (verification.find_cosine_distance, verification.find_angular_distance):
        expected = distance(left.astype(float), right.astype(float))
        np.testing.assert_allclose(distance(left, right), expected)
        np.testing.assert_allclose(distance(left[None, :], right[None, :]), [[expected]])


def test_custom_distance_receives_original_integer_arrays():
    vector = np.array([1, 2], dtype=np.uint8)

    def custom(left, right):
        assert left is vector and right is vector
        return 0.0

    assert verification.find_distance(vector, vector, custom) == 0.0
