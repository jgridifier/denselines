"""Judging layer: diagnostics() and null_test()."""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from ._api import Result, compute, pixel_range

# ---------------------------------------------------------------------------
# Public data structures
# ---------------------------------------------------------------------------

Verdict = Literal["pass", "warn", "fail"]
_RANK = {"pass": 0, "warn": 1, "fail": 2}


@dataclass(frozen=True)
class Check:
    """One diagnostic or statistical check.

    Attributes
    ----------
    name : str
    verdict : {"pass", "warn", "fail"}
    value : float
        Measured value (e.g. fraction, test statistic, p-value).
    threshold : float
        The threshold that separates pass from warn, or warn from fail
        (context-dependent; see *reason*).
    reason : str
        Human-readable explanation of the verdict.
    informational : bool, default False
        If True, this check is supplementary context only and is excluded
        from the aggregate Report verdict.
    """

    name: str
    verdict: Verdict
    value: float
    threshold: float
    reason: str
    informational: bool = False


@dataclass
class Report:
    """Collection of checks with an aggregate verdict.

    The aggregate ``.verdict`` is the worst (most severe) individual check.
    """

    checks: list[Check] = field(default_factory=list)

    @property
    def verdict(self) -> Verdict:
        formal = [c for c in self.checks if not c.informational]
        if not formal:
            return "pass"
        return max(formal, key=lambda c: _RANK[c.verdict]).verdict

    def to_dict(self) -> dict:
        return {
            "verdict": self.verdict,
            "checks": [
                {
                    "name": c.name,
                    "verdict": c.verdict,
                    "value": c.value,
                    "threshold": c.threshold,
                    "reason": c.reason,
                    "informational": c.informational,
                }
                for c in self.checks
            ],
        }

    def __str__(self) -> str:  # noqa: D105
        lines = [f"verdict: {self.verdict}"]
        for c in self.checks:
            tag = " [info]" if c.informational else ""
            lines.append(f"  {c.verdict:4s}  {c.name}{tag}: {c.value:.4g}  — {c.reason}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# diagnostics()
# ---------------------------------------------------------------------------

_SPARSE_WARN = 0.0   # any sparse column → warn
_SPARSE_FAIL = 0.10  # > 10 % sparse columns → fail
_WCONC_WARN = 0.20   # max weight share > 20 % → warn
_WCONC_FAIL = 0.50   # max weight share > 50 % → fail
_GAP_WARN = 0.30     # gap fraction > 30 % → warn
_GAP_FAIL = 0.70     # gap fraction > 70 % → fail


def diagnostics(
    result: Result,
    *,
    series=None,
    weights=None,
    sparse_threshold: int = 5,
) -> Report:
    """Inspect a DenseLines result for data-quality issues.

    Parameters
    ----------
    result : Result
        Output of :func:`compute`.
    series : array-like, shape (N, T), optional
        Original series (NaN = absent); required for the gap-fraction check.
    weights : array-like of float, shape (N,), optional
        Original per-series weights; required for the weight-concentration check.
        If None and result.wmass is non-trivial the check is skipped.
    sparse_threshold : int, default 5
        Minimum number of live series for a column to be considered non-sparse.

    Returns
    -------
    Report
        Checks: ``sparse_cols``, ``weight_conc``, ``gap_frac``.
    """
    checks: list[Check] = []

    # -- 1. Sparse columns ---------------------------------------------------
    frac_sparse = float(np.mean(result.live < sparse_threshold))
    if frac_sparse > _SPARSE_FAIL:
        v: Verdict = "fail"
        reason = (
            f"{frac_sparse:.1%} of columns have < {sparse_threshold} live series "
            f"(threshold for fail: > {_SPARSE_FAIL:.0%})"
        )
    elif frac_sparse > _SPARSE_WARN:
        v = "warn"
        reason = (
            f"{frac_sparse:.1%} of columns have < {sparse_threshold} live series "
            f"(threshold for warn: > {_SPARSE_WARN:.0%})"
        )
    else:
        v = "pass"
        reason = f"all columns have >= {sparse_threshold} live series"
    checks.append(Check("sparse_cols", v, frac_sparse, _SPARSE_FAIL, reason))

    # -- 2. Weight concentration ---------------------------------------------
    if weights is not None:
        w = np.asarray(weights, dtype=np.float64)
        total = w.sum()
        max_share = float(w.max() / total) if total > 0 else 0.0
        if max_share > _WCONC_FAIL:
            v = "fail"
            reason = (
                f"max weight share {max_share:.1%} > {_WCONC_FAIL:.0%}; "
                "one series dominates the density"
            )
        elif max_share > _WCONC_WARN:
            v = "warn"
            reason = (
                f"max weight share {max_share:.1%} > {_WCONC_WARN:.0%}; "
                "density may be driven by a single series"
            )
        else:
            v = "pass"
            reason = f"max weight share {max_share:.1%} <= {_WCONC_WARN:.0%}"
        checks.append(Check("weight_conc", v, max_share, _WCONC_WARN, reason))

    # -- 3. Gap fraction -----------------------------------------------------
    if series is not None:
        Y = np.asarray(series, dtype=np.float64)
        gap_frac = float(np.mean(~np.isfinite(Y)))
        if gap_frac > _GAP_FAIL:
            v = "fail"
            reason = (
                f"gap fraction {gap_frac:.1%} > {_GAP_FAIL:.0%}; "
                "most of the panel is unobserved"
            )
        elif gap_frac > _GAP_WARN:
            v = "warn"
            reason = (
                f"gap fraction {gap_frac:.1%} > {_GAP_WARN:.0%}; "
                "many (series, column) cells are absent"
            )
        else:
            v = "pass"
            reason = f"gap fraction {gap_frac:.1%} <= {_GAP_WARN:.0%}"
        checks.append(Check("gap_frac", v, gap_frac, _GAP_WARN, reason))

    return Report(checks=checks)


# ---------------------------------------------------------------------------
# null_test() internals
# ---------------------------------------------------------------------------

# Min-series lookup from the power study (d4_results.json, T=6 random walk DGP).
# Smallest N at which the branch-LRT (s2.0 = 2 SD branch) reaches >= 0.80 power.
_MIN_N_WARN = 500   # < 500: warn (power < 0.80 at 2-SD branch)
_MIN_N_FAIL = 50    # < 50: fail (too few series for any reliable test)

_QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)


def _col_quantiles(grid: np.ndarray) -> np.ndarray:
    """Extract per-column quantile pixel positions from a normalised density grid.

    Parameters
    ----------
    grid : ndarray, shape (height, width)

    Returns
    -------
    q : ndarray, shape (len(_QUANTILES), width)
        q-th quantile in pixel units for each column.
    """
    h, w = grid.shape
    result = np.empty((len(_QUANTILES), w), dtype=np.float64)
    for c in range(w):
        col = grid[:, c]
        total = col.sum()
        if total <= 0:
            result[:, c] = h / 2.0
            continue
        cdf = np.cumsum(col) / total
        for qi, q in enumerate(_QUANTILES):
            # linear interpolation inside the first pixel where cdf >= q
            idx = np.searchsorted(cdf, q)
            if idx == 0:
                result[qi, c] = 0.0
            elif idx >= h:
                result[qi, c] = float(h - 1)
            else:
                lo_cdf = cdf[idx - 1]
                hi_cdf = cdf[idx]
                t = (q - lo_cdf) / (hi_cdf - lo_cdf) if hi_cdf > lo_cdf else 0.0
                result[qi, c] = idx - 1 + t
    return result


def _shuffle_residuals(R: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Year-shuffle: permute each series' observed RESIDUALS within its own columns."""
    Rs = R.copy()
    n = Rs.shape[0]
    for i in range(n):
        obs = np.where(np.isfinite(Rs[i]))[0]
        if obs.size > 1:
            perm = rng.permutation(obs.size)
            Rs[i, obs] = Rs[i, obs[perm]]
    return Rs


def _em2(x: np.ndarray, rng: np.random.Generator, restarts: int = 6) -> float:
    """Two-component Gaussian EM likelihood-ratio statistic.

    Returns 2 * (best two-component log-likelihood − one-component log-likelihood).
    """
    n = len(x)
    if n < 4:
        return 0.0
    v0 = float(x.var())
    if v0 <= 0:
        return 0.0
    floor = 1e-6 * v0
    ll1 = -0.5 * n * (math.log(2 * math.pi * v0) + 1)
    best = -math.inf
    for _ in range(restarts):
        mu = np.sort(rng.choice(x, 2, replace=False))
        s2 = np.array([v0, v0]) / 2.0
        w = np.array([0.5, 0.5])
        for _ in range(60):
            d = (x[:, None] - mu[None]) ** 2 / s2
            lp = np.log(w) - 0.5 * (np.log(2 * math.pi * s2) + d)
            m = lp.max(1, keepdims=True)
            r = np.exp(lp - m)
            tot = r.sum(1, keepdims=True)
            r /= tot
            nk = r.sum(0)
            if nk.min() < 0.03 * n:
                break
            w = nk / n
            mu = (r * x[:, None]).sum(0) / nk
            s2 = np.maximum((r * (x[:, None] - mu) ** 2).sum(0) / nk, floor)
        else:
            d = (x[:, None] - mu[None]) ** 2 / s2
            lp = np.log(w) - 0.5 * (np.log(2 * math.pi * s2) + d)
            m_ = lp.max(1)
            ll = (m_ + np.log(np.exp(lp - m_[:, None]).sum(1))).sum()
            best = max(best, float(ll))
    return max(0.0, 2.0 * (best - ll1)) if math.isfinite(best) else 0.0


def _last_col_means(Y: np.ndarray) -> np.ndarray:
    """Return per-series mean of the last-half-column residuals (after column-centering)."""
    n, t = Y.shape
    m_t = np.nanmedian(Y, axis=0)
    R = Y - m_t[np.newaxis, :]
    # Last half of columns (mirrors the power-study setup)
    half = t // 2
    last = R[:, half:]
    means = np.nanmean(last, axis=1)
    return means[np.isfinite(means)]


def _p_verdict(p: float) -> tuple[Verdict, str]:
    if p > 0.05:
        return "pass", f"p = {p:.3f} > 0.05; consistent with the null"
    elif p > 0.01:
        return "warn", f"p = {p:.3f} in (0.01, 0.05]; marginal evidence of branch structure"
    else:
        return "fail", f"p = {p:.3f} <= 0.01; strong evidence of branch structure"


# ---------------------------------------------------------------------------
# null_test()
# ---------------------------------------------------------------------------

def null_test(
    series,
    *,
    B: int = 200,
    seed=None,
    width: int | None = None,
    height: int = 100,
) -> Report:
    """Test whether the density has branch structure beyond a year-shuffle null.

    Two statistics are computed on the actual data and on *B* year-shuffled
    versions; p-values come from the shuffle distribution.

    **Statistics:**

    * ``envelope`` (S1): maximum deviation of the density's quantile curves
      from the shuffle-null envelope, normalised by the shuffle SD.
    * ``branch_lrt``: two-component Gaussian mixture LRT on the per-series
      last-half-column mean residuals.

    **Verdict mapping** (from pre-registration PREREG_POWER.md §6):
    p > 0.05 → pass, 0.01 < p ≤ 0.05 → warn, p ≤ 0.01 → fail.

    **Minimum data size** (from power study, seed 20261124, T = 6 DGP):
    the branch-LRT reaches ≥ 0.80 power at a 2-SD branch with N = 500.
    Below N = 500 the LRT may miss moderate branches; below N = 50
    results are unreliable.

    Parameters
    ----------
    series : array-like, shape (N, T), NaN = absent
        Series in the original value space; the function maps them to pixel
        coordinates internally.
    B : int, default 200
        Number of year-shuffles.
    seed : int or None
        RNG seed for reproducible shuffles.
    width : int or None
        Canvas width; default is T (one pixel per time column).
    height : int, default 100
        Canvas height.

    Returns
    -------
    Report
        Checks: ``min_data``, ``envelope``, ``branch_lrt``.
    """
    Y = np.asarray(series, dtype=np.float64)
    if Y.ndim != 2:
        raise ValueError("series must be 2-D (N, T)")
    n, t = Y.shape
    W = width if width is not None else t
    rng = np.random.default_rng(seed)
    checks: list[Check] = []

    # -- 0. Minimum data check -----------------------------------------------
    if n < _MIN_N_FAIL:
        v: Verdict = "fail"
        reason = (
            f"only {n} series; the branch-LRT is unreliable below {_MIN_N_FAIL}. "
            "Collect more data."
        )
        checks.append(Check("min_data", v, float(n), float(_MIN_N_FAIL), reason))
        return Report(checks=checks)
    elif n < _MIN_N_WARN:
        v = "warn"
        reason = (
            f"{n} series < {_MIN_N_WARN}; the branch-LRT has < 0.80 power at a "
            "2-SD branch (power study, T=6 DGP). Moderate branches may be missed."
        )
    else:
        v = "pass"
        reason = f"{n} series >= {_MIN_N_WARN}; sufficient for ≥ 0.80 power at a 2-SD branch"
    checks.append(Check("min_data", v, float(n), float(_MIN_N_WARN), reason))

    # Shared trend (fixed across shuffles per PREREG_POWER.md §4)
    m_t = np.nanmedian(Y, axis=0)
    R = Y - m_t[np.newaxis, :]

    # Map to pixel space: fixed range derived from OBSERVED data only
    # so observed and shuffled DenseLines grids are on the same scale
    px, _lo, _hi = pixel_range(Y, height)
    _scale = (_hi - _lo) if (_hi - _lo) != 0 else 1.0

    def _to_px(arr: np.ndarray) -> np.ndarray:
        return ((arr - _lo) / _scale * height).astype(np.float32)

    # Compute stats on actual data
    result = compute(px, width=W, height=height)
    q_obs = _col_quantiles(result.grid)        # shape (5, W)
    lrt_obs = _em2(_last_col_means(Y), rng)

    # B year-shuffles: build the null distribution for the LRT
    # The year-shuffle envelope is the null generation mechanism for the branch test.
    # S1 (max quantile deviation from shuffle mean) is computed as supplementary
    # information; it has inflated type-I error for autocorrelated series (PREREG_POWER.md §9)
    # and is not a verdict-bearing check.
    lrt_shuf: list[float] = []
    q_shuf: list[np.ndarray] = []

    for _ in range(B):
        R_shuf = _shuffle_residuals(R, rng)
        Ys = m_t[np.newaxis, :] + R_shuf
        # re-centre columns on new median (PREREG_POWER.md §4)
        Ys = Ys - np.nanmedian(Ys, axis=0)[np.newaxis, :]
        Ys = Ys + m_t[np.newaxis, :]

        r_s = compute(_to_px(Ys), width=W, height=height)
        q_shuf.append(_col_quantiles(r_s.grid))
        lrt_shuf.append(_em2(_last_col_means(Ys), rng))

    # -- 1. Branch LRT (verdict-bearing) ------------------------------------
    p_lrt = (1 + sum(s >= lrt_obs for s in lrt_shuf)) / (B + 1)
    v_lrt, r_lrt = _p_verdict(p_lrt)
    checks.append(Check(
        "branch_lrt", v_lrt, p_lrt, 0.05,
        f"LRT = {lrt_obs:.3f}; year-shuffle p = {p_lrt:.3f}. {r_lrt}"
    ))

    # -- 2. Envelope (informational) ----------------------------------------
    # S1 = max over (q,c) of |Q_obs - mu_shuf| / sigma_shuf.
    # Noted in PREREG_POWER.md §9: inflated size for autocorrelated data;
    # interpret as supplementary context, not as a formal test verdict.
    q_arr = np.stack(q_shuf, axis=0)
    mu_q = q_arr.mean(0)
    sigma_q = np.maximum(q_arr.std(0), 0.5)
    s1_obs = float(np.max(np.abs(q_obs - mu_q) / sigma_q))
    s1_null = [float(np.max(np.abs(q_arr[b] - mu_q) / sigma_q)) for b in range(B)]
    p_env = (1 + sum(s >= s1_obs for s in s1_null)) / (B + 1)
    v_env, _ = _p_verdict(p_env)
    checks.append(Check(
        "envelope", v_env, p_env, 0.05,
        f"S1 = {s1_obs:.3f}; p = {p_env:.3f}. Informational: "
        "inflated type-I error for autocorrelated series (see HOW_TO_JUDGE.md).",
        informational=True,
    ))

    return Report(checks=checks)
