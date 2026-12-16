"""Ring scenario, both directions from one cached FSNM fit, in a 2x2 grid:
top row the truth, p(y | x) and p(x | y); bottom row the FSNM estimates.

Usage: uv run python src/figure_ring_both.py     (fit cached in results/models/ring_s0_fsnm.joblib)
Writes slides/figures/ring_both.pdf
"""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 12, "axes.titlesize": 13})

import figure_reverse as rev  # noqa: E402
import figure_ring as fwd  # noqa: E402
from methods import FSNM, fit_cached  # noqa: E402
from run_synthetic import N_TRAIN, N_VAL  # noqa: E402
from synthetic import SCENARIOS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def style(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_xticks([-1, 0, 1])
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def main():
    scenario = SCENARIOS["ring"]
    rng = np.random.default_rng(0)
    x, y = scenario.sample(N_TRAIN, rng)
    xv, yv = scenario.sample(N_VAL, rng)
    model = fit_cached(FSNM(), "ring_s0_fsnm", x, y, xv, yv)

    # Y | X: densities over the (x, y) plane
    cdf = model.cdf(fwd.X_GRID[:, None])
    yx_true, yx_est = fwd.true_density(scenario, fwd.X_GRID), fwd.binned(cdf, model.y_grid)
    vmax_yx = np.quantile(yx_true, 0.995)

    # X | Y: densities over the (y, x) plane
    xy_true = rev.true_x_given_y(scenario)
    xy_est = rev.x_bin_mass(model, x, rev.Y_GRID) / rev.DX
    vmax_xy = np.quantile(xy_true, 0.99)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.4), constrained_layout=True)
    for row, (d_yx, d_xy, who) in enumerate([(yx_true, xy_true, "true"), (yx_est, xy_est, "FSNM")]):
        hat = r"\hat p" if who == "FSNM" else "p"
        ax = axes[row, 0]
        ax.pcolormesh(fwd.X_EDGES, fwd.EDGES, d_yx.T, cmap="Blues", vmin=0, vmax=vmax_yx, rasterized=True)
        ax.set_title(rf"{who} ${hat}(y\mid x)$")
        style(ax, "$x$", "$y$")
        ax = axes[row, 1]
        ax.pcolormesh(rev.Y_EDGES, rev.X_EDGES, d_xy.T, cmap="Blues", vmin=0, vmax=vmax_xy, rasterized=True)
        ax.set_title(rf"{who} ${hat}(x\mid y)$")
        style(ax, "$y$", "$x$")

    out = ROOT / "slides" / "figures" / "ring_both.pdf"
    fig.savefig(out, dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main()
