# Pre-registration: Independent size check for the mixture-LRT branch test

Written 2026-11-29, **before this study was run**; committed and pushed before the run.
Results go in `## Addendum` at the bottom; the text above it is not edited afterwards.
All data are **SYNTHETIC**.

## 1. Purpose

The power study (see `research/power/PREREG_POWER.md` and `research/power/d4_power.py`) calibrated
a 95th-percentile critical value for the mixture-LRT (two-component Gaussian EM) on the same null
replicates used to measure power. The study itself notes:
> "its 5% size was calibrated on the same null runs, so it is not an independent size check."

This study checks the calibrated critical values on **fresh null panels** (different seeds) to verify
that the stated 5% size holds.

## 2. Test statistic and critical values

The LRT function `em2(x)` returns `2 * (best_ll_2comp - ll_1comp)` for a sample `x`. It is defined
in `research/power/d4_power.py` and reproduced verbatim in this study for reproducibility.

Calibrated critical values from `research/power/d4_results.json` (key `lrt_crit95`):

| N    | crit95   |
|------|----------|
| 200  | 8.3383   |
| 500  | 7.3587   |

A null panel "rejects" when `em2(x) > crit95[N]`.

## 3. Data-generating process

Identical to the power study (`research/power/d4_power.py`), with `T = 6` and `drift = 0` (null, no branch):

```python
def sim_resid(N, rng):
    Y = np.cumsum(rng.normal(0, .15, (N, T)), 1)
    V = Y - Y.mean(1, keepdims=True)
    R = V - np.median(V, 0, keepdims=True)
    return R[:, -1]
```

`T = 6` (fixed). No branch (drift = 0).

## 4. Grid and replicates

- N in {200, 500}
- **1,000 null replicates** per N
- Seed sequence: `numpy.random.SeedSequence(20261129)`, one child per N

## 5. Acceptance bar

Rejection rate in **[0.03, 0.07]** at each N (Wilson 95% CI reported).

If either N fails [0.03, 0.07], this is a failed size check; note it in the library docs and on the
judging page. Do not re-run to try to fix it; report the result honestly.

## 6. What the result means

- **Pass ([0.03, 0.07])**: the calibrated critical value gives proper size on the same DGP family;
  the branch-LRT verdict in `null_test()` is reliable for data that resembles this DGP.
- **Fail**: the critical value does not hold up on fresh data; the branch-LRT verdict should be
  interpreted with caution; note the failure in `docs/HOW_TO_JUDGE.md` and on the judging page.

---

## Addendum — results (added 2026-11-29; text above unchanged)

Ran as written with `research/size_check_D4b.json` as the results file (seed 20261129, 1,000 null
replicates per N, same `em2`/`sim_resid` as the power study).

| N   | rejects / 1000 | rate  | Wilson 95% CI      | pass?   |
|-----|---------------|-------|--------------------|---------|
| 200 | 50 / 1000     | 0.050 | [0.038, 0.065]     | **yes** |
| 500 | 47 / 1000     | 0.047 | [0.036, 0.062]     | **yes** |

Both N values fall in [0.03, 0.07]; the calibrated critical values have proper size on fresh null
data from the same DGP. The branch-LRT verdict in `null_test()` is reliable for data that resembles
this DGP (T ≈ 6, AR-like time structure, Gaussian noise).

**Caveat (unchanged from power study):** the DGP used here (T=6 random walk, Gaussian increments)
may not match every real dataset. The shuffle-null p-value in `null_test()` self-calibrates for any
DGP, but the power table in `docs/HOW_TO_JUDGE.md` applies only to this family.
