"""One FSNM fit, many queries: E[Y|X], sd(Y|X) and P(Y>1|X) from the same kernel, vs the truth.

Scenario: 1-D bimodal (src/synthetic.py), seed 0, fit cached as results/models/bimodal_s0_fsnm.joblib.
Each curve is E_hat(g)(x) = (1/n) sum_i g(Y_i) kappa_hat(x, Y_i) for a different g; nothing is refitted.
Usage: uv run python src/figure_queries.py   ->  slides/figures/queries.pdf
"""

from pathlib import Path

import matplotlib
import numpy as np
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from methods import FSNM, fit_cached  # noqa: E402
from run_synthetic import N_TRAIN, N_VAL  # noqa: E402
from synthetic import _BI_SD, SCENARIOS, _bimodal_parts  # noqa: E402

plt.rcParams.update({"font.size": 12, "axes.titlesize": 13})
ROOT = Path(__file__).resolve().parents[1]
BLUE, INK = "#257de0", "#333333"
X = np.linspace(-1, 1, 201)[:, None]


def truth(x):
    w, up, lo = _bimodal_parts(x)
    s2 = _BI_SD ** 2
    mean = w * up + (1 - w) * lo
    second = w * (up ** 2 + s2) + (1 - w) * (lo ** 2 + s2)
    tail = w * stats.norm.sf(1, up, _BI_SD) + (1 - w) * stats.norm.sf(1, lo, _BI_SD)
    return mean, np.sqrt(second - mean ** 2), tail


def main():
    scenario = SCENARIOS["bimodal"]
    rng = np.random.default_rng(0)
    x, y = scenario.sample(N_TRAIN, rng)
    xv, yv = scenario.sample(N_VAL, rng)
    model = fit_cached(FSNM(), "bimodal_s0_fsnm", x, y, xv, yv)

    yi = model.y_grid                                    # the training Y_i
    kappa = 1 + (model.phi.predict(X) * model.sv) @ model.psi_grid.T
    E = lambda g: (kappa * g(yi)[None, :]).mean(axis=1)  # E_hat(g)(x)
    mean = E(lambda t: t)
    sd = np.sqrt(np.clip(E(lambda t: t ** 2) - mean ** 2, 0, None))
    tail = E(lambda t: (t > 1).astype(float))

    true = truth(X)
    est = (mean, sd, tail)
    titles = [r"$g(y)=y$: $\ \mathbb{E}[Y\mid x]$", r"$g(y)=y,y^2$: $\ \mathrm{sd}(Y\mid x)$",
              r"$g(y)=\mathbf{1}[y>1]$: $\ \mathbb{P}(Y>1\mid x)$"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), constrained_layout=True)
    for ax, t, e, title in zip(axes, true, est, titles):
        ax.plot(X[:, 0], t, color=INK, lw=2, label="truth")
        ax.plot(X[:, 0], e, color=BLUE, lw=2, label="FSNM, same fit")
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("$x$")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(frameon=False, fontsize=10)
    out = ROOT / "slides" / "figures" / "queries.pdf"
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
