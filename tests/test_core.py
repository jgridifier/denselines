"""Core API tests: compute(), pixel_range(), Result."""
import numpy as np
import pytest

import denselines as dl


def test_compute_shape():
    Y = np.random.default_rng(1).normal(0, 1, (20, 12)).astype(np.float32)
    res = dl.compute(Y, width=12, height=50)
    assert res.grid.shape == (50, 12)
    assert res.live.shape == (12,)
    assert res.wmass.shape == (12,)
    assert res.width == 12
    assert res.height == 50


def test_compute_normalised_flag():
    Y = np.ones((5, 10), dtype=np.float32) * 5
    n = dl.compute(Y, width=10, height=20, normalise=True)
    u = dl.compute(Y, width=10, height=20, normalise=False)
    assert n.normalised is True
    assert u.normalised is False


def test_pixel_range_no_nan():
    Y = np.random.default_rng(2).normal(0, 1, (10, 12))
    px, lo, hi = dl.pixel_range(Y, 100)
    assert px.dtype == np.float32
    assert px.shape == Y.shape
    assert hi > lo


def test_pixel_range_preserves_nan():
    Y = np.ones((5, 6))
    Y[0, 0] = np.nan
    px, _, _ = dl.pixel_range(Y, 100)
    assert np.isnan(px[0, 0])
    assert np.isfinite(px[1, 1])


def test_compute_with_weights():
    # Constant-valued series → pixel at same row in every column; all columns covered
    Y = np.ones((10, 12), dtype=np.float32) * 10.0
    w = np.ones(10, dtype=np.float64) * 2.0
    res = dl.compute(Y, width=12, height=50, weights=w)
    # column sums should equal total weight (all series cover all columns)
    np.testing.assert_allclose(res.grid.sum(0), 20.0, atol=1e-5)


def test_compute_with_xs():
    Y = np.ones((5, 3), dtype=np.float32) * 10
    xs = np.array([0.0, 5.0, 9.0], dtype=np.float32)
    res = dl.compute(Y, width=10, height=20, xs=xs)
    assert res.grid.shape == (20, 10)


def test_compute_bad_weights_shape():
    Y = np.ones((5, 10), dtype=np.float32)
    with pytest.raises(ValueError, match="weights must have shape"):
        dl.compute(Y, width=10, height=20, weights=np.ones(3))


def test_compute_bad_xs_shape():
    Y = np.ones((5, 10), dtype=np.float32)
    with pytest.raises(ValueError, match="xs must have shape"):
        dl.compute(Y, width=10, height=20, xs=np.ones(5, dtype=np.float32))


def test_compute_1d_series():
    """A 1-D input is treated as a single series."""
    Y = np.ones(10, dtype=np.float32) * 5
    res = dl.compute(Y, width=10, height=20)
    assert res.grid.shape == (20, 10)


def test_live_counts():
    """live[c] = number of series with at least one pixel in column c."""
    Y = np.ones((10, 5), dtype=np.float32) * 10  # all fully covered
    res = dl.compute(Y, width=5, height=20)
    assert (res.live == 10).all()


def test_wmass_sums():
    """wmass[c] = sum of weights of live series in column c."""
    Y = np.ones((5, 5), dtype=np.float32) * 10
    w = np.arange(1, 6, dtype=np.float64)
    res = dl.compute(Y, width=5, height=20, weights=w)
    np.testing.assert_allclose(res.wmass, w.sum(), atol=1e-10)


def test_all_nan_series_ignored():
    """An entirely-NaN series contributes nothing."""
    Y = np.ones((3, 5), dtype=np.float32) * 10
    Y[2, :] = np.nan
    res = dl.compute(Y, width=5, height=20)
    # only 2 live series; column sum = 2
    np.testing.assert_allclose(res.grid.sum(0), 2.0, atol=1e-5)


def test_version():
    assert dl.__version__ == "0.1.0"
