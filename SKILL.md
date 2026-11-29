# SKILL: denselines

**When to use**

Call `denselines` when you have a panel of N time series (N ≥ 50, T ≥ 6) and need to:
- Visualise the full marginal distribution at every time step (not just mean / quartiles),
- Detect whether the panel splits into distinct trajectory groups (branch detection), or
- Produce an audit-ready density chart with structured quality and significance checks.

Minimum recommended N for the branch test: **500** (≥ 80 % power at a 2-SD branch).

**The call**

```python
import numpy as np
import denselines as dl

# S: float32 array, shape (N, T)
result  = dl.compute(S, width=200, height=100)   # → Result
diag    = dl.diagnostics(result)                  # data quality
report  = dl.null_test(S, result)                 # branch test

print(diag.verdict)    # 'pass' | 'warn' | 'fail'
print(report.verdict)  # 'pass' | 'warn' | 'fail'
for c in report.checks:
    print(c.name, c.verdict, c.reason)
```

Optional: custom pixel range so all panels are comparable:

```python
_, lo, hi = dl.pixel_range(S, height=100)
result = dl.compute(S, width=200, height=100)
```

**How to judge the output**

| Check | Verdict | Meaning |
|---|---|---|
| `sparse_cols` | pass | ≤ 10 % of columns have fewer than 5 live series |
| `sparse_cols` | warn | 10–25 % sparse columns |
| `sparse_cols` | fail | > 25 % sparse columns; density unreliable |
| `weight_conc` | warn | one series holds > 20 % of total weight |
| `gap_frac` | warn | > 20 % of values are NaN (gap) |
| `branch_lrt` | fail | mixture-LRT p < 0.05 — statistically significant branch |
| `branch_lrt` | warn | p 0.05–0.10 — marginal branch signal |
| `envelope` | informational | year-shuffle envelope; always informational (not in verdict) |

The `.verdict` on `Report` is the worst formal (non-informational) check.

**Power**: branch_lrt needs ≥ 500 series for ≥ 80 % power at a 2-SD branch (T=6 half-panel).
Pre-registered independent size check: 5.0 % (N=200) and 4.7 % (N=500); both in [0.03, 0.07].

**When NOT to use**

- Fewer than 50 series or fewer than 6 time steps.
- Continuous-time or unevenly-spaced data without mapping to a regular grid.
- When you need a point estimate rather than a distributional view.
- When series are on incompatible scales (normalise first).

**Docs**: `docs/HOW_TO_JUDGE.md`, `docs/api.md`
**Site**: https://jgridifier.github.io/denselines/judging.html
