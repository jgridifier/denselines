"""Generate the PNG figures used on the Pages site (docs/assets/).

SYNTHETIC data only. The null histogram re-runs the year-shuffle LRT with the
package's own helpers; the power curve reads research/power/d4_results.json.
Run:  python examples/plot_site.py
"""
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import denselines as dl
from denselines import _judge as J

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "assets"
N, T, B = 500, 24, 200


def panel_branch(rng):
    half = T // 2
    base = rng.standard_normal((N, half)).cumsum(axis=1)
    drift = np.where(np.arange(N)[:, None] < N // 2, 0.5, -0.5)
    tail = base[:, -1:] + drift * np.arange(1, half + 1)
    return np.hstack([base, tail])


def show(ax, grid, title):
    ax.imshow(grid, aspect="auto", origin="lower", cmap="magma", interpolation="nearest")
    ax.set_title(title, fontsize=11, loc="left")
    ax.set_xlabel("time step")
    ax.set_ylabel("value (pixel row)")


Y_null = np.random.default_rng(7).standard_normal((N, T)).cumsum(axis=1)
Y_br = panel_branch(np.random.default_rng(42))  # same panel as docs/example.html
res_null = dl.compute(dl.pixel_range(Y_null, height=100)[0], width=T, height=100)
res_br = dl.compute(dl.pixel_range(Y_br, height=100)[0], width=T, height=100)

fig, ax = plt.subplots(figsize=(8, 3.2), dpi=130)
show(ax, res_br.grid, "Branching panel: 500 series, split into two drifts at step 12")
fig.tight_layout(); fig.savefig(OUT / "example-fit.png"); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 3.2), dpi=130)
show(ax, res_null.grid, "Null panel: 500 random-walk series (no branch)")
fig.tight_layout(); fig.savefig(OUT / "concept.png"); plt.close(fig)

# --- year-shuffle LRT null vs observed, using the package's helpers ----------
r2 = np.random.default_rng(0)
m_t = np.nanmedian(Y_br, axis=0)
R = Y_br - m_t[None, :]
obs = J._em2(J._last_col_means(Y_br), r2)
null = []
for _ in range(B):
    Ys = m_t[None, :] + J._shuffle_residuals(R, r2)
    Ys = Ys - np.nanmedian(Ys, axis=0)[None, :] + m_t[None, :]
    null.append(J._em2(J._last_col_means(Ys), r2))
null = np.array(null)
p = (1 + (null >= obs).sum()) / (B + 1)
fig, ax = plt.subplots(figsize=(8, 3.2), dpi=130)
ax.hist(null, bins=25, color="#9aa0a6")
ax.axvline(obs, color="#d93025", lw=2, label=f"observed LRT = {obs:.1f} (p = {p:.3f})")
ax.set_xlabel(f"branch LRT under {B} year-shuffles"); ax.set_ylabel("count")
ax.legend(frameon=False); ax.set_title("Observed statistic against the shuffle null", loc="left", fontsize=11)
fig.tight_layout(); fig.savefig(OUT / "example-null.png"); plt.close(fig)
print(f"observed LRT {obs:.3f}, null 95th pct {np.quantile(null, .95):.3f}, p {p:.4f}")

# --- power curve from the pre-registered study ---------------------------------
d = json.loads((ROOT / "research" / "power" / "d4_results.json").read_text())
Ns = [n for n in (50, 100, 200, 500, 1000, 2000) if str(n) in d]
fig, ax = plt.subplots(figsize=(8, 3.4), dpi=130)
for key, lab in (("s1.5", "1.5-SD branch"), ("s2.0", "2-SD branch"), ("s3.0", "3-SD branch")):
    ax.plot(Ns, [d[str(n)][key]["lrt_power"] for n in Ns], marker="o", label=lab)
ax.axhline(0.8, color="#5f6368", ls="--", lw=1)
ax.set_xscale("log"); ax.set_xticks(Ns); ax.set_xticklabels(Ns)
ax.set_xlabel("number of series N"); ax.set_ylabel("power (branch LRT)")
ax.set_title("Pre-registered power study (seed 20261124, 500 null / 2000 truth panels)", loc="left", fontsize=10)
ax.legend(frameon=False); fig.tight_layout(); fig.savefig(OUT / "power-curve.png"); plt.close(fig)
