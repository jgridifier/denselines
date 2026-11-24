# Pre-registration: power and size study for the `denselines` judging layer

Written 2026-11-24, **before any part of this study was run**; committed before the run. Results go in an
addendum at the bottom of this file (`## Addendum`); the text above it is not edited afterwards.
All data are **SYNTHETIC**.

## 1. Question

`DenseLines.null_test()` must say "this density has structure that a shuffle null does not produce" without
crying wolf. Which test statistic (a) has proper size (at most 5% false positives under no branch) and
(b) the most power to see a **branch**: a minority of series that shift away from the rest? From the answer we
define `MIN_SERIES[T]`, the smallest number of series at which the shipped test reaches power >= 0.8.

Background: the earlier last-year Hartigan dip test on residuals had no power for a planted branch
(`research/PREREG-D3.md`, Addendum 1). It is not a candidate unless it is in the list below.

## 2. Generator (`research/power/generate.py`)

For n series and T columns (columns are equally spaced, shared x):

    y[i,t] = m_i + s_t + e[i,t]  (+ delta * 1[series i in branch and t >= T // 2])

* program-level mean `m_i ~ N(0, 1)` (SD 1 = the residual SD)
* smooth shared trend `s_t = 1.5 * sin(2 pi t / T)`
* `e[i,.]` AR(1), phi = 0.5, stationary SD 1 (innovation SD sqrt(1 - phi^2)), stationary start
* branch: the first `k = max(1, round(f * n))` series after a random permutation get the shift; `f = 0.10`
* `delta` in units of the residual SD: {0.5, 1, 1.5, 2, 3}; null (no branch) = delta 0
* no missing cells in the primary study (gaps are a secondary check, section 8)

## 3. Grid and replicates

* n in {20, 50, 100, 200, 500, 1000}; T in {12, 24, 48}
* **power**: every (n, T, delta) with delta > 0 (90 cells), **200 replicates** each
* **size**: every (n, T) with no branch (18 cells), **500 replicates** each
* each replicate runs the full shipped procedure of section 4 with **B = 99 shuffles** (the library default is
  200; B = 99 is used here only for run time. Smallest attainable p = 0.01.)
* replicate seed: `numpy.random.default_rng([20261124, n, T, round(10*delta), replicate])`; the shuffle
  stream is a child of that seed. Seeds are fixed so the study is re-runnable exactly.
* a test "rejects" when its Monte-Carlo p-value <= 0.05. Rates carry Wilson 95% intervals.

## 4. The test procedure (shared by all statistics)

Input Y (n x T, NaN = absent).

1. Shared trend: `m_t = nanmedian(Y[:, t])`; residual `R = Y - m_t`.
2. Series-level summaries, on the observed cells of each series (the first half of the columns is
   `t < T // 2`, the second half `t >= T // 2`; a series needs >= 2 observed cells in each half to enter the
   contrast statistics, and >= 2 in total for the pooled ones):
   * pooled mean `M_i = mean(R[i, observed])`
   * contrast `d_i = mean(R[i, second half]) - mean(R[i, first half])`
3. **Year-shuffle null**: permute each series' observed residuals across its own observed columns (gap
   pattern and each series' marginal preserved; the shared trend `m_t` is **kept**, otherwise any shared
   trend would make every test fail). After the permutation, each column is re-centred on its median, as in
   step 1, so the statistic is computed by the same pipeline on observed and shuffled data.
4. p-value `p = (1 + #{b : S_b >= S_obs}) / (B + 1)` (one-sided, large statistic = more structure).

## 5. Candidate statistics

* **S1 envelope max-deviation.** Density-derived per-column quantile curves `Q_q(c)` for
  q in {0.1, 0.25, 0.5, 0.75, 0.9} (DenseLines of `m_t + R`, gap-safe, width = T, height 100, quantile read
  from the column's normalised mass with linear interpolation inside the pixel). Across the B shuffles take the
  per-(q, c) mean `mu` and SD `sigma` (floored at half a pixel of data height). `S1 = max_{q,c} |Q - mu| / sigma`.
* **S2 dip of pooled means.** Hartigan dip statistic (`diptest.dipstat`) of `{M_i}`.
* **S3 largest gap of pooled means.** Sort `{M_i}`; `S3 = max over j in [m, n-m]` of
  `(v_(j+1) - v_(j)) / s`, with `m = max(2, ceil(0.05 n))` points required on each side and
  `s = 1.4826 * MAD(v)` (floored at 1e-12).
* **S2c, S3c**: the same two statistics on the contrast `{d_i}` instead of `{M_i}`.
* **S4c outlier share.** Number of series with `|d_i - median(d)| / (1.4826 MAD(d)) > 2.5`.

Because shuffling leaves each series' pooled mean essentially unchanged, S2 and S3 are expected to have little
power (the null cannot move them). They are pre-registered because they are the natural first guesses.
The contrast statistics assume the change happens around the middle of the columns; a shift at another time is
only partly seen (section 8 measures this).

## 6. Decision rule (fixed in advance)

1. **Size-eligible**: pooled rejection rate over the 18 null cells <= 0.060 **and** no single null cell > 0.080.
2. Among size-eligible statistics, the shipped branch test is the one with the **largest number of (n, T)
   cells with power >= 0.8 at delta = 2**; ties are broken by mean power at delta = 2 over the 18 cells.
3. If no statistic is size-eligible, **no branch test ships**: `null_test()` returns the envelope only, says so,
   and the docs say so.
4. The envelope check (S1) counts toward the overall null-test verdict only if S1 is size-eligible; otherwise it is
   drawn for inspection and reported as information.
5. Verdict mapping for the shipped procedure: p > 0.05 pass ("consistent with the null"), 0.01 < p <= 0.05 warn,
   p <= 0.01 fail.

## 7. Minimum series count

`MIN_SERIES[T]` = smallest n in the grid at which the **shipped** statistic has power >= 0.8 at delta = 2 for
that T (None if no grid n reaches it; the library then treats it as "above 1000"). The library uses the entry
for the nearest tabulated T (12, 24, 48) and `diagnostics()` fails below it, warns below twice it.

## 8. Secondary analyses (reported, not used in the decision rule)

* **gappy size**: no branch, 15% of cells removed completely at random (series keep >= 2 observed cells),
  n in {50, 200, 1000}, T in {12, 24, 48}, 300 replicates.
* **misaligned shift**: branch only in the last third of columns (`t >= 2T/3`), delta = 2, same cells as above,
  100 replicates.
* **branch fraction**: f in {0.05, 0.20}, delta = 2, same cells, 100 replicates.

## 9. What would make the study misleading

One generator family (AR(1) + sinusoid + normal program means); results do not transfer automatically to heavy
tails, strong seasonality, trending variance, or heavily gapped data. The shift is placed exactly at the split
used by the contrast statistics (the misaligned secondary analysis probes this). The shuffle null breaks within-series
time structure, so it tests "no series-specific level change", not "no autocorrelation".
