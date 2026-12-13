import pytest
import numpy as np
from deepface.modules import verification as target


@pytest.mark.parametrize("dim", [2, 7, 8, 128])
@pytest.mark.parametrize("sign", [1, -1])
def test_single_parallel_vectors(dim, sign):
    a = np.ones(dim, dtype=np.float32)
    with np.errstate(invalid="raise"):
        actual = target.find_angular_distance(a, sign * a)
    assert np.isfinite(actual)
    assert float(actual) == pytest.approx(0 if sign == 1 else 1, abs=2e-4)


@pytest.mark.parametrize("dim", [7, 31])
def test_batch_parallel_vectors(dim):
    a = np.ones((1, dim), dtype=np.float32)
    with np.errstate(invalid="raise"):
        actual = target.find_angular_distance(a, np.concatenate([a, -a]))
    np.testing.assert_allclose(actual, [[0], [1]], atol=2e-4)


@pytest.mark.parametrize(
    "a,b,expected",
    [
        ([1.0, 0.0], [0.0, 1.0], 0.5),
        ([1.0, 0.0], [-1.0, 0.0], 1),
        ([1.0, 0.0], [1.0, 0.0], 0),
    ],
)
def test_float64_controls(a, b, expected):
    assert target.find_angular_distance(a, b) == pytest.approx(expected)


def test_invalid_rank():
    with pytest.raises(ValueError):
        target.find_angular_distance(np.zeros((1, 1, 2)), np.zeros((1, 1, 2)))


@pytest.mark.parametrize("distance", [target.find_angular_distance, target.find_cosine_distance])
@pytest.mark.parametrize("other", [np.ones(2), np.zeros(2)])
def test_zero_vector_matches_batch(distance, other):
    zero = np.zeros(2)
    with np.errstate(invalid="raise", divide="raise"):
        expected = distance(zero[None], other[None])[0, 0]
        assert distance(zero, other) == pytest.approx(expected)
        assert distance(other, zero) == pytest.approx(expected)
