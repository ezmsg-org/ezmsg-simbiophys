import numpy as np
import pytest

from ezmsg.simbiophys.array_field import ArrayField


def test_block_invariance_and_array_assignment():
    gains = np.ones((3, 4))
    gains[:, :2] = 0
    a, b = [ArrayField(gains, [1, 0, 1], seed=5) for _ in range(2)]
    x = np.random.default_rng(2).standard_normal((600, 8))
    y = a.low(600)
    np.testing.assert_array_equal(y[:, 0], y[:, 2])
    assert not np.array_equal(y[:, 0], y[:, 1])
    np.testing.assert_allclose(y, np.vstack([b.low(15), b.low(0), b.low(585)]))
    np.testing.assert_allclose(a.highpass(x), np.vstack([b.highpass(x[:12]), b.highpass(x[12:])]))
    gains[:, :2] = 1
    z = ArrayField(gains, [1, 1], seed=5).low(600)
    assert not np.array_equal(z[:, 0], z[:, 1])


def test_invalid_field():
    for bad in (np.ones((2, 2)), np.ones((3, 3)), np.full((3, 2), np.nan), -np.ones((3, 2))):
        with pytest.raises(ValueError):
            ArrayField(bad, [0], seed=0)
    for bad in ([-1], [1], [0.5], []):
        with pytest.raises(ValueError):
            ArrayField(np.ones((3, 2)), bad, seed=0)
    with pytest.raises(ValueError):
        ArrayField(np.ones((3, 2)), [0], seed=0).low(44)


def test_output_order_keeps_each_electrodes_noise_and_filter_history():
    args = (np.arange(12).reshape(3, 4), [1, 1, 0])
    order = [2, 0, 1]
    native = ArrayField(*args, seed=97)
    mapped = ArrayField(*args, seed=97, output_order=order)
    for rows in (600, 15, 30, 600):
        np.testing.assert_array_equal(mapped.low(rows), native.low(rows)[:, order])
    with pytest.raises(ValueError, match="permutation"):
        ArrayField(*args, seed=97, output_order=[0, 0, 1])
