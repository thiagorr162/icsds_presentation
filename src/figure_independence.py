"""Bimodal 5-D: independence seen in the fitted kernel. For each covariate x_j, the kernel of the
pair (x_j, Y), i.e. kappa averaged over the other covariates,

    E[kappa(X, y) | X_j = t] = p(y | x_j = t) / p(y),

estimated from the same FSNM fit by setting x_j = t in the training X_i and averaging kappa_hat.
Y is independent of x_j iff it equals 1: true for the noise covariates x3, x4, x5.

Usage: uv run python src/figure_independence.py     (fit cached in results/models/bimodal5d_s0_fsnm.joblib)
Writes slides/figures/independence_bimodal5d.pdf; prints its mean distance to 1 per covariate.
"""

from pathlib import Path

import matplotlib
import numpy as np
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 12, "axes.titlesize": 13})

from methods import fit_cached  # noqa: E402
from run_synthetic import N_TRAIN  # noqa: E402
from synthetic import _BI2_SD, SCENARIOS, _bimodal5_parts  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
T = np.linspace(-1, 1, 41)
Y = np.linspace(-2.6, 2.6, 81)


def true_density(x):
    """p(y | x) on the grid Y, rows = points x."""
    w, up, lo = _bimodal5_parts(x)
    return (w[:, None] * stats.norm.pdf(Y[None, :], up[:, None], _BI2_SD)
            + (1 - w[:, None]) * stats.norm.pdf(Y[None, :], lo[:, None], _BI2_SD))


def main():
    sc = SCENARIOS["bimodal5d"]
    x, _ = sc.sample(N_TRAIN, np.random.default_rng(0))
    model = fit_cached(None, "bimodal5d_s0_fsnm", None, None, None, None)
    psi = model.psi.predict(Y[:, None]) * model.sv            # (n_y, d)
    xm = sc.sample(20_000, np.random.default_rng(5))[0]
    p_y = true_density(xm).mean(axis=0)

    est, true = {}, {}
    for j in range(sc.dim):
        e = np.empty((len(T), len(Y)))
        tr = np.empty((len(T), len(Y)))
        for k, t in enumerate(T):
            xs = x.copy()
            xs[:, j] = t
            e[k] = 1 + model.phi.predict(xs).mean(axis=0) @ psi.T
            xt = xm[:4000].copy()
            xt[:, j] = t
            tr[k] = true_density(xt).mean(axis=0) / p_y
        est[j], true[j] = e, tr
        print(f"x{j + 1}: mean |E[kappa | X_j] - 1|  true {np.mean(np.abs(tr - 1)):.3f}   FSNM {np.mean(np.abs(e - 1)):.3f}")

    fig, axes = plt.subplots(2, 2, figsize=(8, 5.6), sharex=True, sharey=True, constrained_layout=True)
    for col, (j, label) in enumerate([(0, "$x_1$ (enters the law)"), (2, "$x_3$ (noise)")]):
        for row, (vals, who) in enumerate([(true[j], "true"), (est[j], "FSNM")]):
            ax = axes[row, col]
            im = ax.pcolormesh(T, Y, vals.T, cmap="RdBu_r", vmin=0, vmax=2, shading="nearest", rasterized=True)
            if row == 0:
                ax.set_title(label)
            if col == 0:
                ax.set_ylabel(f"{who}\n$y$")
            if row == 1:
                ax.set_xlabel("$t$")
    fig.colorbar(im, ax=axes, shrink=0.7, label=r"$\mathbb{E}[\kappa(X,y)\mid X_j=t]$")
    out = ROOT / "slides" / "figures" / "independence_bimodal5d.pdf"
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
