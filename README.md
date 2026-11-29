# denselines

**DenseLines density chart for many time series, with a built-in judging layer.**

denselines is an independent Python + Rust implementation of the DenseLines method
(Moritz & Fisher 2018, [arXiv:1808.06019](https://arxiv.org/abs/1808.06019)).
It rasterises every series as a line, accumulates pixel-level densities, and returns
a smooth heatmap that shows the full marginal distribution at every time step.
A companion judging layer (`diagnostics()` and `null_test()`) gives structured
pass/warn/fail results so an analytical coding agent can decide in one call whether
the chart is interpretable and whether the panel contains a statistically significant branch.

**Site**: https://jgridifier.github.io/denselines/  
**Repo**: https://github.com/jgridifier/denselines

---

## Install

```bash
pip install git+https://github.com/jgridifier/denselines.git
```

Requires Python ≥ 3.9. The package ships a pre-built abi3 wheel (Linux x86-64 and macOS arm64/x86-64).

---

## Quickstart

```python
import numpy as np
import denselines as dl

rng = np.random.default_rng(42)
S = rng.standard_normal((500, 24)).cumsum(axis=1).astype(np.float32)

# Compute the density grid (height x width float64 array)
result = dl.compute(S, width=200, height=100)
print(result.grid.shape)   # (100, 200)

# Data-quality checks
diag = dl.diagnostics(result)
print(diag)                # Report(verdict='pass', n_checks=3, formal_checks=1)

# Statistical branch test (year-shuffle + mixture-LRT)
report = dl.null_test(S)
print(report.verdict)      # 'pass' | 'warn' | 'fail'
for c in report.checks:
    print(f"  {c.name:12s}  {c.verdict:4s}  {c.reason}")
```

---

## API summary

| Function | Returns | Purpose |
|---|---|---|
| `compute(series, *, width, height, weights, xs, normalise)` | `Result` | Density grid |
| `pixel_range(series, height, *, lo_q, hi_q, pad)` | `(px, lo, hi)` | Map data→pixel space |
| `diagnostics(result)` | `Report` | Data-quality checks |
| `null_test(series, result, *, n_shuffle, seed)` | `Report` | Branch significance test |

Full API: [`docs/api.md`](docs/api.md) — Judging guide: [`docs/HOW_TO_JUDGE.md`](docs/HOW_TO_JUDGE.md)

---

## Performance

| Configuration | Time | Notes |
|---|---|---|
| 10,000 × 1,000 (Rust core) | 0.395 s | 8 threads |
| 10,000 × 1,000 (NumPy port) | ~62 s | extrapolated |

**157× speedup** vs the NumPy oracle. Parity ≤ 1.15 × 10⁻⁷ relative error at N = 100, 1,000, 5,000.

---

## Branch detection power

| N series | 2-SD branch | 3-SD branch |
|---|---|---|
| 200 | 36 % | 99 % |
| 500 | 82 % | 100 % |
| 1,000 | — | — |

Minimum recommended N: **500** (≥ 80 % power at a 2-SD branch, T = 6 half-panel).  
Independent size check (seed 20261129, 1,000 fresh null panels): 5.0 % at N=200, 4.7 % at N=500,
both in the pre-registered [0.03, 0.07] bar.

---

## Citation

If you use denselines, please cite both the paper and the software:

```
Moritz D & Fisher D (2018). Visualizing a Million Time Series with the Density
Line Chart. arXiv:1808.06019.
```

See [`CITATION.cff`](CITATION.cff) for BibTeX and software citation.

---

## License

MIT. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).  
denselines is an independent implementation; no source code from `line-density-rust` was copied.
