"""Low-level Python wrapper around the Rust `_core` extension."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import _core


@dataclass(frozen=True)
class Result:
    """DenseLines density grid with auxiliary channels.

    Attributes
    ----------
    grid : ndarray, shape (height, width), float64
        Column-normalised density (or summed binary images if normalise=False).
    live : ndarray, shape (width,), uint64
        Number of series with at least one pixel in each column.
    wmass : ndarray, shape (width,), float64
        Total weight of live series in each column.
    width, height : int
        Canvas dimensions.
    normalised : bool
        True for DenseLines normalisation, False for the unnormalised sum.
    """

    grid: np.ndarray
    live: np.ndarray
    wmass: np.ndarray
    width: int
    height: int
    normalised: bool


def compute(
    series,
    *,
    width: int = 200,
    height: int = 100,
    weights=None,
    xs=None,
    normalise: bool = True,
) -> Result:
    """Compute the DenseLines density of a panel of time series.

    Parameters
    ----------
    series : array-like, shape (N, T) or list of 1-D arrays
        Series values, NaN marks absent entries. Values should be mapped to
        pixel space (0 … height-1) before calling; use ``pixel_range`` or
        map manually. Vertices are spaced at columns 0, 1, …, T-1 unless
        *xs* is given.
    width : int, default 200
        Canvas width in pixels (should equal T for per-column resolution).
    height : int, default 100
        Canvas height in pixels.
    weights : array-like of float, shape (N,), optional
        Per-series weights; default = 1.0 for every series.
    xs : array-like of float, shape (T,), optional
        Pixel x-positions of vertices (shared by all series); default
        vertex j at column j (integer spacing).
    normalise : bool, default True
        DenseLines normalisation (True) or unnormalised binary sum (False).

    Returns
    -------
    Result
    """
    Y = np.asarray(series, dtype=np.float32)
    if Y.ndim == 1:
        Y = Y[np.newaxis, :]
    if Y.ndim != 2:
        raise ValueError("series must be 2-D (N, T)")
    n, t = Y.shape
    Y = np.ascontiguousarray(Y)

    w_arr: np.ndarray | None = None
    w_ptr = 0
    if weights is not None:
        w_arr = np.ascontiguousarray(weights, dtype=np.float64)
        if w_arr.shape != (n,):
            raise ValueError(f"weights must have shape ({n},), got {w_arr.shape}")
        w_ptr = w_arr.ctypes.data

    xs_arr: np.ndarray | None = None
    xs_ptr = 0
    if xs is not None:
        xs_arr = np.ascontiguousarray(xs, dtype=np.float32)
        if xs_arr.shape != (t,):
            raise ValueError(f"xs must have shape ({t},), got {xs_arr.shape}")
        xs_ptr = xs_arr.ctypes.data

    grid_b, live_b, wmass_b = _core.density(
        Y.ctypes.data, n, t, w_ptr, xs_ptr, width, height, normalise
    )
    # keep arrays alive past the call; frombuffer does not copy
    _ = (Y, w_arr, xs_arr)

    grid = np.frombuffer(grid_b, dtype=np.float64).reshape(height, width).copy()
    live = np.frombuffer(live_b, dtype=np.uint64).copy()
    wmass = np.frombuffer(wmass_b, dtype=np.float64).copy()

    return Result(grid=grid, live=live, wmass=wmass, width=width, height=height, normalised=normalise)


def pixel_range(series, height: int, *, lo_q: float = 0.005, hi_q: float = 0.995, pad: float = 0.02):
    """Return (lo, hi) value range and a mapped pixel array.

    Maps *series* values to [0, height-1] using the data's own quantile range.
    Clamps out-of-range values (they become out-of-canvas and are dropped by the Rust core).

    Parameters
    ----------
    series : array-like, shape (N, T)
    height : int
    lo_q, hi_q : float
        Quantile bounds for the y-range (applied to all finite values).
    pad : float
        Fractional padding beyond the quantile bounds.

    Returns
    -------
    px : ndarray, float32, shape (N, T)
        Values mapped to pixel space (NaN preserved).
    lo, hi : float
        Data-space range that maps to [0, height].
    """
    Y = np.asarray(series, dtype=np.float64)
    finite = Y[np.isfinite(Y)]
    if finite.size == 0:
        raise ValueError("series contains no finite values")
    q_lo = float(np.quantile(finite, lo_q))
    q_hi = float(np.quantile(finite, hi_q))
    rng = (q_hi - q_lo) or 1.0
    lo = q_lo - pad * rng
    hi = q_hi + pad * rng
    px = (Y - lo) / (hi - lo) * height
    return px.astype(np.float32), lo, hi
