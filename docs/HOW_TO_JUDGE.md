# HOW_TO_JUDGE.md — judging denselines output

This page is for people **and** coding agents. Machine-readable summary: `llms.txt` and `docs/api.md`.

---

## What you get

Every call to `diagnostics()` and `null_test()` returns a `Report` with individual `Check` objects
and an aggregate `verdict` (`"pass"` | `"warn"` | `"fail"`). The aggregate is the worst of the
**formal** checks (checks with `informational=False`).

```python
import denselines as dl
import numpy as np

rng = np.random.default_rng(42)
Y = np.cumsum(rng.normal(0, 0.15, (500, 24)), axis=1)
px, lo, hi = dl.pixel_range(Y, height=100)
result = dl.compute(px, width=24, height=100)

diag = dl.diagnostics(result, series=Y)
print(diag)             # verdict: pass / warn / fail + per-check detail
test = dl.null_test(Y, B=200, seed=0)
print(test)
```

---

## diagnostics() checks

| Check | What it measures | Pass | Warn | Fail |
|-------|-----------------|------|------|------|
| `sparse_cols` | Fraction of columns with fewer than 5 live series | 0 % | 0–10 % | > 10 % |
| `weight_conc` | Max weight share (single series / total weight) | ≤ 20 % | 20–50 % | > 50 % |
| `gap_frac` | Fraction of (series, column) cells that are absent (NaN) | ≤ 30 % | 30–70 % | > 70 % |

`sparse_cols` and `gap_frac` need the `series` argument; `weight_conc` needs `weights`.

---

## null_test() checks

### branch_lrt (formal, verdict-bearing)

The two-component Gaussian mixture LRT applied to per-series mean residuals in the second half
of the time columns. Null distribution: **year-shuffle** (each series' residuals are permuted
within its own observed columns, then the column medians are recentred).

**p-value → verdict** (pre-registered, `research/power/PREREG_POWER.md` §6):

| p-value | verdict | meaning |
|---------|---------|---------|
| > 0.05 | **pass** | consistent with the shuffle null; no detectable branch |
| 0.01 – 0.05 | **warn** | marginal evidence of branch structure |
| ≤ 0.01 | **fail** | strong evidence of a branch (a minority of series shifting away) |

### envelope (informational only)

The S1 max-deviation statistic (maximum standardised deviation of the DenseLines quantile
curves from the shuffle-null mean). Reported for context. **Does not contribute to the
aggregate verdict** (`informational=True`).

**Known limitation:** S1 has inflated type-I error for autocorrelated series. The year-shuffle
destroys within-series temporal structure, so autocorrelated data looks systematically different
from its own shuffle null even when no branch is present (`research/power/PREREG_POWER.md` §9).
Treat the envelope p-value as a rough visual guide, not a calibrated test.

---

## Power study results (from `research/power/d4_results.json`)

Pre-registered in `research/power/PREREG_POWER.md`. SYNTHETIC data, 2026-11-24.
DGP: T = 6, AR random walk, branch fraction 10 %, seed 20261124.

### branch_lrt power (year-shuffle p-value, B = 99)

| N    | 1.5-SD branch | 2-SD branch | 3-SD branch |
|------|--------------|-------------|-------------|
| 50   | 0.07          | 0.10        | 0.42        |
| 100  | 0.08          | 0.18        | 0.77        |
| 200  | 0.13          | 0.36        | **0.99**    |
| 500  | 0.24          | **0.82**    | 1.00        |
| 1000 | 0.54          | **0.99**    | 1.00        |
| 2000 | **0.82**      | 1.00        | 1.00        |

**Minimum series for ≥ 0.80 power (pre-registered bar):**

- 2-SD branch: **500 series** (power 0.82)
- 3-SD branch: **200 series** (power 0.99)
- 1.5-SD branch: **2,000 series** (power 0.82)

`null_test()` warns when N < 500 and fails (early return) when N < 50.

### Independent size check (`research/PREREG-D4b.md`)

Pre-registered 2026-11-29, run on 1,000 fresh null panels (seed 20261129).
Calibrated critical values from the power study (95th percentile of the LRT null distribution):

| N   | crit₉₅  | rejection rate | Wilson 95 % CI | pass? |
|-----|---------|---------------|----------------|-------|
| 200 | 8.338   | 5.0 %         | [3.8 %, 6.5 %] | ✓    |
| 500 | 7.359   | 4.7 %         | [3.6 %, 6.2 %] | ✓    |

Both N values fall in [0.03, 0.07]: the calibrated critical values have proper size on fresh data
from the same DGP family.

**Caveat:** power and size results apply to the specific DGP (T ≈ 6, random walk, Gaussian noise).
They do not transfer automatically to heavy tails, strong seasonality, or heavily gapped data.

---

## Failure modes

- **Too few series.** The LRT has low power below 500 series (< 80 % at 2 SD). `null_test()`
  returns `warn` or early-`fail` for small panels; use `diagnostics()` and visual inspection.
- **Heavy gaps.** If `gap_frac > 0.70`, the density is unreliable. The power study used no gaps.
- **Dominant weight.** If a single series has > 50 % of total weight, the density reflects that
  series rather than the ensemble; `diagnostics()` returns `fail` on `weight_conc`.
- **Weak branches.** A 1.5-SD branch requires 2,000 series for 80 % power. If you expect subtle
  divergence, the test will likely miss it.

---

## When NOT to use it

- Fewer than 50 series (too little data; `null_test()` returns `fail` immediately).
- When the branch is not in the second half of the time range (the LRT is designed for
  level shifts that persist through the final columns; a branch only in the first half is
  invisible to the contrast-based residuals).
- When the goal is to compare DenseLines across two groups: `null_test()` tests for internal
  branch structure, not cross-group differences.
- Strongly non-Gaussian series (heavy tails, counts, proportions) where the Gaussian mixture
  LRT may be misspecified; size is not guaranteed outside the DGP family of the power study.
