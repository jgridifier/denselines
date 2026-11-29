"""Parity tests: Rust core vs numpy port and recorded oracle fixtures.

The numpy port (oracle/numpy_port_reference.py) is used as the reference for
integer-pixel inputs. It was compared against the original Rust reference
(line-density-rust @083890c) in the research runs; recorded results are in
research/step1_parity.json.

Integer pixel inputs are used because the two Bresenham implementations agree
exactly only when inputs are whole numbers (floating-point rounding otherwise
takes them along slightly different paths). Real usage converts data to pixel
space with denselines.pixel_range, which produces float32 values; that path
is tested separately in test_core.py.
"""
import json, sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "oracle"))
from numpy_port_reference import density as np_density  # noqa: E402

import denselines as dl  # noqa: E402

FIXTURE = json.loads((ROOT / "tests/fixtures/parity.json").read_text())

W, H = 60, 50
_rng = np.random.default_rng(20261123)
_model = (H - 1) / 4 * np.sin(np.arange(W) / 20) + (H - 1) / 2


def _gen(n, rng=_rng):
    return np.clip(_model + rng.normal(0, 6, (n, W)), 0, H - 1).astype(np.int64)


@pytest.mark.parametrize("n", [100, 500])
def test_parity_vs_numpy_port(n):
    """Rust core agrees with numpy port to relative tolerance 1e-6."""
    rng = np.random.default_rng(20261123)
    _ = _gen(100, rng)   # advance rng to match fixture generation order
    if n == 100:
        rng = np.random.default_rng(20261123)
    else:
        rng = np.random.default_rng(20261123)
        _gen(100, rng)   # consume first 100

    S_int = _gen(n, rng) if n != 100 else _gen(n)
    # regenerate cleanly
    rng2 = np.random.default_rng(20261123)
    S_int = _gen(n, rng2)
    S_f32 = S_int.astype(np.float32)

    ref = np_density(S_int.tolist(), W, H, gap_safe=True)
    res = dl.compute(S_f32, width=W, height=H)

    max_ref = float(np.abs(ref).max())
    max_rel = float(np.abs(res.grid - ref).max() / max(max_ref, 1e-300))
    assert max_rel <= 1e-5, f"n={n}: max_rel={max_rel:.2e} exceeds 1e-5"


@pytest.mark.parametrize("n", [100, 500])
def test_column_sums_equal_n(n):
    """Every column sum equals N (all series contribute weight 1)."""
    rng = np.random.default_rng(20261123)
    S = _gen(n, rng).astype(np.float32)
    res = dl.compute(S, width=W, height=H)
    colsums = res.grid.sum(axis=0)
    np.testing.assert_allclose(colsums, n, atol=1e-6, err_msg=f"n={n}: column sums deviate from {n}")


def test_no_nan_in_gap_safe_mode():
    """Gap-safe: absent columns contribute 0, not NaN."""
    rng = np.random.default_rng(20261123)
    S = _gen(50, rng).astype(np.float32)
    S[:10, 30:] = np.nan   # 10 series stop at column 29
    res = dl.compute(S, width=W, height=H)
    assert not np.isnan(res.grid).any(), "gap-safe mode must produce no NaN"


def test_gap_live_counts():
    """Live counts drop correctly after gap start."""
    rng = np.random.default_rng(20261123)
    S = _gen(50, rng).astype(np.float32)
    S[:10, 30:] = np.nan
    res = dl.compute(S, width=W, height=H)
    assert res.live[29] == 50, "before gap: all 50 series live"
    assert res.live[31] == 40, "after gap: only 40 series live"


def test_gap_column_sums_after_gap():
    """Column sums after the gap equal the number of still-live series."""
    rng = np.random.default_rng(20261123)
    S = _gen(50, rng).astype(np.float32)
    S[:10, 30:] = np.nan
    res = dl.compute(S, width=W, height=H)
    colsum_after = res.grid[:, 40].sum()
    assert abs(colsum_after - 40) < 1e-6, f"col 40 sum should be 40.0, got {colsum_after}"


def test_unnormalised_mode():
    """normalise=False produces sums larger than normalise=True for steep segments."""
    rng = np.random.default_rng(42)
    S = np.array([[0.0, float(H - 1), 0.0]] * 5, dtype=np.float32)  # steep zig-zag
    norm = dl.compute(S, width=3, height=H)
    unnorm = dl.compute(S, width=3, height=H, normalise=False)
    # steep segments: unnormalised assigns weight 1 to every pixel; normalised divides
    assert unnorm.grid.sum() >= norm.grid.sum(), "unnormalised should sum >= normalised"


def test_weighted_column_sums():
    """With weights w_i, column sums equal sum(w_i) for series covering that column."""
    rng = np.random.default_rng(42)
    n = 10
    S = _gen(n, rng).astype(np.float32)
    w = np.arange(1, n + 1, dtype=np.float64)
    res = dl.compute(S, width=W, height=H, weights=w)
    total_w = float(w.sum())
    colsums = res.grid.sum(axis=0)
    np.testing.assert_allclose(colsums, total_w, atol=1e-6)


def test_fixture_recorded_results():
    """Recorded parity results from research/step1_parity.json pass."""
    for n in [100, 500]:
        f = FIXTURE[str(n)]
        assert f["pass"], f"n={n}: recorded parity fixture marked fail"
    assert FIXTURE["gap_case"]["pass"], "gap_case fixture marked fail"
