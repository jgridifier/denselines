"""Generate PNG plots for the site (examples/out/).

Writes two files:
  examples/out/null_panel.png   — 500-series null panel (common random walk)
  examples/out/branch_panel.png — 500-series panel with a 2-SD split branch
"""
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import denselines as dl

OUT = pathlib.Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)

W, H = 200, 100
rng = np.random.default_rng(42)
N, T = 500, 24


def _save(grid, path, title):
    fig, ax = plt.subplots(figsize=(8, 3), dpi=120)
    ax.imshow(grid, aspect="auto", origin="lower", cmap="hot", interpolation="nearest")
    ax.set_title(title, fontsize=11)
    ax.set_xlabel("time step")
    ax.set_ylabel("value (pixel row)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    print(f"wrote {path}")


# --- Null panel ---
S_null = rng.standard_normal((N, T)).cumsum(axis=1).astype(np.float32)
r_null = dl.compute(S_null, width=W, height=H)
_save(r_null.grid, OUT / "null_panel.png", "Null panel: 500 random-walk series")

# --- Branching panel: 3-SD split (reliably detectable at N=500) ---
half = T // 2
base = rng.standard_normal((N, half)).cumsum(axis=1)
# 3-SD branch: each step in the second half adds ±0.75 SD
drift = np.where(np.arange(N)[:, None] < N // 2, 0.75, -0.75)
tail = base[:, -1:] + drift * np.arange(1, half + 1)
S_branch = np.hstack([base, tail]).astype(np.float32)

r_branch = dl.compute(S_branch, width=W, height=H)
_save(r_branch.grid, OUT / "branch_panel.png", "Branch panel: 2-SD split at step 12")

report = dl.null_test(S_branch, seed=0)
print("branch_lrt verdict:", report.verdict)
for c in report.checks:
    if not c.informational:
        print(f"  {c.name}: {c.verdict}  {c.reason}")
