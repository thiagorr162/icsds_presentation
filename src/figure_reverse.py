"""Ring scenario, reverse direction: X | Y = y from the same cached FSNM fit.

    P(X in B | y) ~ (1/n) sum_i 1[X_i in B] kappa_hat(X_i, y)   (training X_i, 40 bins B in [-1, 1])

Panels over the (y, x) plane: true p(x | y), FSNM estimate, and the 90% HPD set of X | y
(HPD-split conformalized on a calibration sample; coverage reported on a test sample).

Usage: uv run python src/figure_reverse.py     (fit cached in results/models/ring_s0_fsnm.joblib)
Writes slides/figures/ring_reverse.pdf
"""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 12, "axes.titlesize": 13})

from methods import fit_cached  # noqa: E402
from run_synthetic import N_CAL, N_TEST, N_TRAIN, N_VAL  # noqa: E402
from synthetic import SCENARIOS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ALPHA = 0.1
BLUE = "#257de0"
X_EDGES = np.linspace(-1, 1, 41)
DX = X_EDGES[1] - X_EDGES[0]
Y_EDGES = np.linspace(-1.6, 1.6, 121)
Y_GRID = (Y_EDGES[:-1] + Y_EDGES[1:]) / 2


def x_bin_mass(model, x_train, y):
    """(n_y, n_bins): estimated P(X in bin | y), clipped and normalised."""
    w = 1 + (model.psi.predict(y[:, None]) * model.sv) @ model.phi.predict(x_train).T
    onehot = np.zeros((len(x_train), len(X_EDGES) - 1))
    onehot[np.arange(len(x_train)), np.clip(np.searchsorted(X_EDGES, x_train[:, 0]) - 1, 0, len(X_EDGES) - 2)] = 1
    mass = np.clip(w @ onehot / len(x_train), 0, None)
    return mass / mass.sum(axis=1, keepdims=True)


def hpd_H(mass):
    order = np.argsort(-mass, axis=1, kind="stable")
    cum = np.cumsum(np.take_along_axis(mass, order, axis=1), axis=1)
    H = np.empty_like(mass)
    np.put_along_axis(H, order, cum, axis=1)
    return H


def score(H, x):
    j = np.clip(np.searchsorted(X_EDGES, x[:, 0]) - 1, 0, len(X_EDGES) - 2)
    return H[np.arange(len(x)), j]


def true_x_given_y(scenario):
    """p(x | y) on the (Y_GRID, x-bin) grid: p(y | x) normalised over x (X is uniform)."""
    xf = np.linspace(-1, 1, 801)
    xc = (xf[:-1] + xf[1:]) / 2
    dens = np.stack([scenario.cdf(np.full(len(xc), b), xc[:, None]) for b in Y_EDGES], axis=1)
    dens = np.diff(dens, axis=1).T  # (n_y, n_x fine)
    dens /= dens.sum(axis=1, keepdims=True)
    coarse = np.add.reduceat(dens, np.arange(0, len(xc), len(xc) // (len(X_EDGES) - 1)), axis=1)
    return coarse / DX


def main():
    scenario = SCENARIOS["ring"]
    rng = np.random.default_rng(0)
    x, y = scenario.sample(N_TRAIN, rng)
    xv, yv = scenario.sample(N_VAL, rng)
    xc, yc = scenario.sample(N_CAL, rng)
    xt, yt = scenario.sample(N_TEST, rng)
    model = fit_cached(None, "ring_s0_fsnm", x, y, xv, yv)

    q = np.sort(score(hpd_H(x_bin_mass(model, x, yc)), xc))[int(np.ceil((1 - ALPHA) * (N_CAL + 1))) - 1]
    H_t = hpd_H(x_bin_mass(model, x, yt))
    covered = score(H_t, xt) <= q
    size = np.mean((H_t <= q).sum(axis=1) * DX)
    print(f"X | Y HPD set: coverage {covered.mean():.3f}, mean size {size:.2f} (of 2)")

    true = true_x_given_y(scenario)
    mass = x_bin_mass(model, x, Y_GRID)
    est = mass / DX
    sel = hpd_H(mass) <= q
    vmax = np.quantile(true, 0.99)

    fig, axes = plt.subplots(1, 3, figsize=(9, 3.3), sharey=True, constrained_layout=True)
    for ax, dens, title in [(axes[0], true, r"true $p(x\mid y)$"), (axes[1], est, r"FSNM $\hat p(x\mid y)$")]:
        ax.pcolormesh(Y_EDGES, X_EDGES, dens.T, cmap="Blues", vmin=0, vmax=vmax, rasterized=True)
        ax.set_title(title)
    ax = axes[2]
    ax.pcolormesh(Y_EDGES, X_EDGES, true.T, cmap="Greys", vmin=0, vmax=vmax * 1.6, rasterized=True)
    ax.pcolormesh(Y_EDGES, X_EDGES, np.where(sel, 1.0, np.nan).T, cmap=matplotlib.colors.ListedColormap([BLUE]),
                  alpha=0.45, rasterized=True)
    ax.set_title(r"90% HPD set of $X\mid y$")
    for ax in axes:
        ax.set_xlabel("$y$")
        ax.set_yticks([-1, 0, 1])
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("$x$")
    out = ROOT / "slides" / "figures" / "ring_reverse.pdf"
    fig.savefig(out, dpi=200)
    print("wrote", out)


if __name__ == "__main__":
    main()
