"""True vs FSNM conditional densities in the 5-D bimodal scenario (x3..x5 are noise).

Usage: uv run python src/figure_density_5d.py            (trees, as in the benchmark)
       uv run python src/figure_density_5d.py --spline   (same FSNM trained with splines; densities only)
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from methods import FSNM, fit_cached  # noqa: E402
from run_synthetic import N_TRAIN, N_VAL, cdf_at, hpd_scores  # noqa: E402
from smoothing import SmoothedFSNM  # noqa: E402
from synthetic import SCENARIOS, _bimodal5_parts  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SPLINE = "--spline" in sys.argv
KDE = "--kde" in sys.argv  # same tree fit, kernel-smoothed (src/smoothing.py)
SUFFIX = "_spline" if SPLINE else "_kde" if KDE else ""
ROW = SPLINE or KDE  # one-row layout, densities only
SHOW_HPD = "--no-hpd" not in sys.argv  # bars with the true / estimated 90% HPD sets
BLUE, GRAY, INK = "#257de0", "#8a8a8a", "#333333"
POINTS = {"A": (-0.7, -0.7), "B": (0.7, 0.7), "C": (-0.5, 0.5), "D": (0.6, -0.6)}


def style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def plot_plane(fig, ax, scenario):
    """Weight of the upper mode over the (x1, x2) plane, with the probe points."""
    g = np.linspace(-1, 1, 200)
    g1, g2 = np.meshgrid(g, g)
    plane = np.zeros((g1.size, scenario.dim))
    plane[:, 0], plane[:, 1] = g1.ravel(), g2.ravel()
    weight = _bimodal5_parts(plane)[0].reshape(g1.shape)
    mesh = ax.pcolormesh(g1, g2, weight, cmap="Blues", vmin=0, vmax=1, shading="auto", rasterized=True)
    for name, (p1, p2) in POINTS.items():
        ax.scatter(p1, p2, s=70, color="white", edgecolor=INK, lw=1.5, zorder=3)
        ax.annotate(name, (p1, p2), xytext=(7, 7), textcoords="offset points", fontsize=12,
                    color=INK, weight="bold")
    ax.set_xlabel(r"$x_1$")
    ax.set_ylabel(r"$x_2$")
    ax.set_aspect("equal")
    ax.set_title(r"$X\in[-1,1]^5$, slice $x_3=x_4=x_5=0$", fontsize=10)
    bar = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.04, ticks=[0, 0.5, 1])
    bar.set_label("weight of the upper mode", fontsize=9)
    style(ax)


def main():
    scenario = SCENARIOS["bimodal5d"]
    rng = np.random.default_rng(0)
    x, y = scenario.sample(N_TRAIN, rng)
    xv, yv = scenario.sample(N_VAL, rng)
    if SPLINE:  # illustration only: same FSNM trained with splines instead of trees
        fsnm = fit_cached(FSNM(ranks=(5, 10), depths=(3,),
                               fit_kwargs={"learner_type": "linear_spline", "n_knots": 10}),
                          "bimodal5d_s0_fsnm_spline", x, y, xv, yv)
    else:
        fsnm = fit_cached(FSNM(), "bimodal5d_s0_fsnm", x, y, xv, yv)  # same fit as the benchmark
    print("config", fsnm.config)
    if KDE:
        fsnm = SmoothedFSNM(fsnm).tune(xv, yv)
        print("bandwidth", fsnm.h)

    probe = np.zeros((len(POINTS), scenario.dim))
    probe[:, :2] = list(POINTS.values())
    edges = np.linspace(-3.0, 3.0, 61)
    centres, width = (edges[:-1] + edges[1:]) / 2, edges[1] - edges[0]
    est_cdf = fsnm.cdf(probe)
    F_est = np.stack([cdf_at(est_cdf, fsnm.y_grid, np.full(len(probe), e)) for e in edges], axis=1)
    d_est = np.clip(np.diff(F_est, axis=1), 0, None) / width
    m_est = hpd_scores(est_cdf, fsnm.y_grid, edges) <= 0.9
    true_mass = np.diff(np.stack([scenario.cdf(np.full(len(probe), e), probe) for e in edges], axis=1), axis=1)
    order = np.argsort(-true_mass, axis=1, kind="stable")
    H_true = np.empty_like(true_mass)
    np.put_along_axis(H_true, order, np.cumsum(np.take_along_axis(true_mass, order, axis=1), axis=1), axis=1)
    m_true = H_true <= 0.9
    y_fine = np.linspace(edges[0], edges[-1], 400)
    if KDE:
        d_est = fsnm.density(probe, y_fine)
    d_true = [np.gradient(scenario.cdf(y_fine, np.repeat(p[None], len(y_fine), 0)), y_fine) for p in probe]

    if ROW:  # densities only, in one row (the plane is on the tree slide)
        fig = plt.figure(figsize=(13, 2.9))
        grid = fig.add_gridspec(1, 4, wspace=0.12)
        cells = [grid[0, k] for k in range(4)]
    else:
        fig = plt.figure(figsize=(11, 4.6))
        grid = fig.add_gridspec(2, 3, width_ratios=[1.15, 1, 1], wspace=0.28, hspace=0.45)
        plot_plane(fig, fig.add_subplot(grid[:, 0]), scenario)
        cells = [grid[k // 2, 1 + k % 2] for k in range(4)]

    for k, name in enumerate(POINTS):
        ax = fig.add_subplot(cells[k])
        ax.fill_between(y_fine, d_true[k], color=GRAY, alpha=0.3, lw=0)
        ax.plot(y_fine, d_true[k], color=GRAY, lw=1.5, label="true")
        label = "FSNM (splines)" if SPLINE else "FSNM (smoothed)" if KDE else "FSNM"
        if KDE:
            ax.plot(y_fine, d_est[k], color=BLUE, lw=1.8, label=label)
        else:
            ax.step(centres, d_est[k], where="mid", color=BLUE, lw=1.8, label=label)
        top = ax.get_ylim()[1]
        for row, (mask, color, label) in [] if not SHOW_HPD else enumerate([(m_true[k], GRAY, "true 90% HPD set"),
                                                     (m_est[k], BLUE, "FSNM 90% HPD set")]):
            level = -0.1 * top * (row + 1)
            padded = np.concatenate([[False], mask, [False]]).astype(int)
            starts, ends = np.flatnonzero(np.diff(padded) == 1), np.flatnonzero(np.diff(padded) == -1)
            for n, (a, b) in enumerate(zip(starts, ends)):  # one segment per run of contiguous bins
                ax.plot([edges[a], edges[b]], [level, level], color=color, lw=4,
                        solid_capstyle="butt", label=label if n == 0 else None)
        ax.set_title(name, fontsize=12, weight="bold", loc="left")
        ax.set_yticks([])
        ax.set_xlim(edges[0], edges[-1])
        if ROW or k >= 2:
            ax.set_xlabel("y")
        style(ax)
        ax.spines["left"].set_visible(False)
        if k == 1:
            ax.legend(frameon=False, fontsize=7.5, loc="upper left")

    fig.savefig(ROOT / "slides" / "figures" / f"density_5d{SUFFIX}.pdf", bbox_inches="tight")
    fig.savefig(ROOT / "results" / "synthetic" / f"density_5d{SUFFIX}.png", dpi=150, bbox_inches="tight")
    print("saved")


if __name__ == "__main__":
    main()
