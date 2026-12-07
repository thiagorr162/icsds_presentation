"""Diagnostic figures on one seed: prediction sets over x, and estimated vs true densities.

Usage: uv run python src/diagnostics.py --scenario bimodal --seed 0
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from methods import FSNM, fit_cached  # noqa: E402
from run_synthetic import (N_CAL, N_TEST, N_TRAIN, N_VAL, cdf_at, dcp_threshold,  # noqa: E402
                           hpd_bin, hpd_scores, quantile)
from synthetic import SCENARIOS  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "synthetic"
FIGURES = Path(__file__).resolve().parents[1] / "slides" / "figures"
BLUE, ORANGE, AQUA, YELLOW, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#555555"
ALPHA = 0.1


def true_density(scenario, x_value, y):
    eps = 1e-4
    x = np.full((len(y), scenario.dim), 0.0)
    x[:, 0] = x_value
    return (scenario.cdf(y + eps, x) - scenario.cdf(y - eps, x)) / (2 * eps)


def hpd_threshold(cal_cdf, grid, edges, yc):
    H = hpd_scores(cal_cdf, grid, edges)
    j, inside = hpd_bin(edges, yc)
    scores = np.full(len(yc), np.inf)
    scores[inside] = H[np.arange(len(yc))[inside], j[inside]]
    k = int(np.ceil((1 - ALPHA) * (len(scores) + 1)))
    return np.sort(scores)[min(k, len(scores)) - 1]


def style(ax):
    ax.grid(alpha=0.25, lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="bimodal")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    scenario = SCENARIOS[args.scenario]
    rng = np.random.default_rng(args.seed)
    x, y = scenario.sample(N_TRAIN, rng)
    xv, yv = scenario.sample(N_VAL, rng)
    xc, yc = scenario.sample(N_CAL, rng)
    xt, yt = scenario.sample(N_TEST, rng)

    fsnm = fit_cached(FSNM(), f"{args.scenario}_s{args.seed}_fsnm", x, y, xv, yv)  # same fit as the benchmark
    grid = fsnm.y_grid
    edges = np.linspace(grid[0], grid[-1], 61)  # coarser bins: illustration only
    centres = (edges[:-1] + edges[1:]) / 2
    width = edges[1] - edges[0]

    x_curve = np.linspace(-1, 1, 161)[:, None] * np.ones((1, scenario.dim))
    x_curve[:, 1:] = 0

    # --- figure 1: sets over x -------------------------------------------------
    # sets read directly from the estimated CDF at level 1 - alpha (no calibration)
    fsnm_curve = fsnm.cdf(x_curve)
    hpd_mask = hpd_scores(fsnm_curve, grid, edges) <= 1 - ALPHA
    lo_c, hi_c = quantile(fsnm_curve, grid, ALPHA / 2), quantile(fsnm_curve, grid, 1 - ALPHA / 2)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax in axes:
        ax.scatter(xt[:, 0], yt, s=3, color="#b8b8b8", alpha=0.6, lw=0, zorder=1)
        style(ax)
    shade = np.ma.masked_where(~hpd_mask.T, np.ones(hpd_mask.T.shape))
    axes[0].pcolormesh(x_curve[:, 0], centres, shade, cmap=matplotlib.colors.ListedColormap([BLUE]),
                       alpha=0.35, shading="nearest", zorder=2)
    axes[0].set_title("FSNM: 90% HPD set")
    axes[1].fill_between(x_curve[:, 0], lo_c, hi_c, color=BLUE, alpha=0.3, lw=0, zorder=2)
    axes[1].set_title("FSNM: 90% central interval")
    for ax in axes:
        ax.set_xlabel("x")
    axes[0].set_ylabel("y")
    fig.tight_layout()
    fig.savefig(OUT / f"diag_sets_{args.scenario}.png", dpi=150)
    fig.savefig(FIGURES / f"diag_sets_{args.scenario}.pdf")

    # --- figure 2: densities at a few x ----------------------------------------
    x_values = [-0.6, 0.0, 0.6]
    probe = np.zeros((len(x_values), scenario.dim))
    probe[:, 0] = x_values
    fsnm_probe = fsnm.cdf(probe)

    def dens(cdf_rows, g):
        idx = np.clip(np.searchsorted(g, edges, side="right") - 1, 0, None)
        F = np.where(edges[None, :] >= g[0], cdf_rows[:, idx], 0.0)
        return np.clip(np.diff(F, axis=1), 0, None) / width

    d_fsnm = dens(fsnm_probe, grid)
    m_fsnm = hpd_scores(fsnm_probe, grid, edges) <= 1 - ALPHA
    true_mass = np.diff(np.stack([scenario.cdf(np.full(len(probe), e), probe) for e in edges], axis=1), axis=1)
    order = np.argsort(-true_mass, axis=1, kind="stable")
    H_true = np.empty_like(true_mass)
    np.put_along_axis(H_true, order, np.cumsum(np.take_along_axis(true_mass, order, axis=1), axis=1), axis=1)
    m_true = H_true <= 1 - ALPHA

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
    for k, (ax, xv0) in enumerate(zip(axes, x_values)):
        y_fine = np.linspace(edges[0], edges[-1], 400)
        dt = true_density(scenario, xv0, y_fine)
        ax.fill_between(y_fine, dt, color="#8a8a8a", alpha=0.3, lw=0)
        ax.plot(y_fine, dt, color="#8a8a8a", lw=1.5, label="true")
        ax.step(centres, d_fsnm[k], where="mid", color=BLUE, lw=1.8, label="FSNM")
        top = ax.get_ylim()[1]
        for row, (mask, color, label) in enumerate([(m_true[k], "#8a8a8a", "true 90% HPD set"),
                                                     (m_fsnm[k], BLUE, "FSNM 90% HPD set")]):
            level = -0.08 * top * (row + 1)
            padded = np.concatenate([[False], mask, [False]]).astype(int)
            starts, ends = np.flatnonzero(np.diff(padded) == 1), np.flatnonzero(np.diff(padded) == -1)
            for n, (a, b) in enumerate(zip(starts, ends)):  # one segment per run of contiguous bins
                ax.plot([edges[a], edges[b]], [level, level], color=color, lw=4,
                        solid_capstyle="butt", label=label if n == 0 else None)
        ax.set_title(f"x = {xv0}")
        ax.set_xlabel("y")
        style(ax)
    axes[0].set_ylabel("conditional density")
    axes[-1].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / f"diag_density_{args.scenario}.png", dpi=150)
    fig.savefig(FIGURES / f"diag_density_{args.scenario}.pdf")
    print("saved", OUT / f"diag_sets_{args.scenario}.png", OUT / f"diag_density_{args.scenario}.png")


if __name__ == "__main__":
    main()
