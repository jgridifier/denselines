import numpy as np
import denselines as dl

rng = np.random.default_rng(42)
Y = np.sin(np.linspace(0, 2 * np.pi, 24)) + np.cumsum(rng.normal(0, 0.15, (500, 24)), axis=1)

px, lo, hi = dl.pixel_range(Y, height=100)       # map values to pixel rows
result = dl.compute(px, width=24, height=100)    # the density grid
print(f"Grid shape: {result.grid.shape}, column-0 sum: {result.grid[:, 0].sum():.1f}")
print(dl.diagnostics(result, series=Y))          # is the chart interpretable?
print(dl.null_test(Y, B=200, seed=0))            # is any branching real?
