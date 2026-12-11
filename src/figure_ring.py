"""Ring scenario: true vs FSNM conditional density over the (x, y) plane, and the
90% HPD set vs the central interval, both read from the same FSNM fit.

Usage: uv run python src/figure_ring.py     (fit cached in results/models/ring_s0_fsnm.joblib)
Writes slides/figures/ring.pdf
"""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 12, "axes.titlesize": 13})

from methods import FSNM, fit_cached  # noqa: E402
from run_synthetic import N_TRAIN, N_VAL, hpd_scores, quantile  # noqa: E402
from synthetic import SCENARIOS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ALPHA = 0.1
BLUE, ORANGE, INK = "#257de0", "#e07b25", "#333333"
X_EDGES = np.linspace(-1, 1, 121)
X_GRID = (X_EDGES[:-1] + X_EDGES[1:]) / 2
EDGES = np.linspace(-1.8, 1.8, 91)


def true_density(scenario, x):
    F = np.stack([scenario.cdf(np.full(len(x), e), x[:, None]) for e in EDGES], axis=1)
    return np.diff(F, axis=1) / np.diff(EDGES)


def binned(cdf, grid):
    idx = np.clip(np.searchsorted(grid, EDGES, side="right") - 1, 0, None)
    F = np.where(EDGES[None, :] >= grid[0], cdf[:, idx], 0.0)
    return np.clip(np.diff(F, axis=1), 0, None) / np.diff(EDGES)


def panel(ax, dens, title, vmax):
    ax.pcolormesh(X_EDGES, EDGES, dens.T, cmap="Blues", vmin=0, vmax=vmax, shading="flat", rasterized=True)
    ax.set_title(title, fontsize=13)
    ax.set_xlabel("$x$")
    ax.set_xticks([-1, 0, 1])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main():
    scenario = SCENARIOS["ring"]
    rng = np.random.default_rng(0)
    x, y = scenario.sample(N_TRAIN, rng)
    xv, yv = scenario.sample(N_VAL, rng)
    model = fit_cached(FSNM(), "ring_s0_fsnm", x, y, xv, yv)

    xg = X_GRID[:, None]
    cdf, grid = model.cdf(xg), model.y_grid
    true, est = true_density(scenario, X_GRID), binned(cdf, grid)
    lo, hi = quantile(cdf, grid, ALPHA / 2), quantile(cdf, grid, 1 - ALPHA / 2)
    hpd_edges = EDGES
    hpd = hpd_scores(cdf, grid, hpd_edges) <= 1 - ALPHA

    # exact conditional coverage of each set, averaged over x
    F_true = np.stack([scenario.cdf(np.full(len(xg), e), xg) for e in EDGES], axis=1)
    cov_hpd = np.sum(np.diff(F_true, axis=1) * hpd, axis=1)
    cov_int = scenario.cdf(hi, xg) - scenario.cdf(lo, xg)
    size_hpd = hpd.sum(axis=1) * (EDGES[1] - EDGES[0])
    print(f"interval: coverage {cov_int.mean():.3f}, size {np.mean(hi - lo):.2f}")
    print(f"HPD:      coverage {cov_hpd.mean():.3f}, size {size_hpd.mean():.2f}")

    vmax = np.quantile(true, 0.995)
    fig, axes = plt.subplots(1, 3, figsize=(9, 3.3), sharey=True, constrained_layout=True)
    panel(axes[0], true, r"true $p(y\mid x)$", vmax)
    panel(axes[1], est, r"FSNM $\hat p(y\mid x)$", vmax)
    axes[0].set_ylabel("$y$")

    ax = axes[2]
    ax.pcolormesh(X_EDGES, EDGES, true.T, cmap="Greys", vmin=0, vmax=vmax * 1.6, shading="flat", rasterized=True)
    ax.pcolormesh(X_EDGES, EDGES, np.where(hpd, 1.0, np.nan).T, cmap=matplotlib.colors.ListedColormap([BLUE]),
                  alpha=0.45, shading="flat", rasterized=True)
    ax.plot(X_GRID, lo, color=ORANGE, lw=2)
    ax.plot(X_GRID, hi, color=ORANGE, lw=2)
    ax.set_title("90% sets from the same fit", fontsize=13)
    ax.set_xlabel("$x$")
    ax.set_xticks([-1, 0, 1])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    handles = [matplotlib.patches.Patch(color=BLUE, alpha=0.45, label="HPD set"),
               matplotlib.lines.Line2D([], [], color=ORANGE, lw=2, label="central interval")]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=11)

    out = ROOT / "slides" / "figures" / "ring.pdf"
    fig.savefig(out, dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main()
