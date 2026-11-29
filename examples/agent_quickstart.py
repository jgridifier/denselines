"""Quickstart: DenseLines density chart with diagnostics and null test.

Run with: python examples/agent_quickstart.py
"""
import numpy as np
import denselines as dl

rng = np.random.default_rng(42)
# 500 series × 24 time points, random walk + shared trend
trend = np.sin(np.linspace(0, 2 * np.pi, 24))
Y = trend + np.cumsum(rng.normal(0, 0.15, (500, 24)), axis=1)

# Map to pixel space and compute density
px, lo, hi = dl.pixel_range(Y, height=100)
result = dl.compute(px, width=24, height=100)
print(f"Grid shape: {result.grid.shape}, column-0 sum: {result.grid[:, 0].sum():.1f}")

# Diagnostics
diag = dl.diagnostics(result, series=Y)
print(diag)

# Null test
test = dl.null_test(Y, B=200, seed=0)
print(test)
