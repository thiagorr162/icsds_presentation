"""Which covariates matter? Permutation relevance of each covariate for the fitted kernel.

Scenario: tabular40d (src/synthetic.py), seed 0, fit cached as results/models/tabular40d_s0_fsnm.joblib.
Y is conditionally independent of x_j given the other covariates iff E(g)(x) does not depend on x_j,
i.e. phi does not; relevance = increase of the FSNM loss on test data when x_j is permuted.
Only x1..x4 and b1..b3 enter the true law.
Usage: uv run python src/figure_relevance.py   ->  slides/figures/relevance.pdf (+ results/relevance_tabular40d.npy)
"""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from fsnm import empirical_loss  # noqa: E402
from methods import FSNM, fit_cached  # noqa: E402
from run_synthetic import N_CAL, N_TEST, N_TRAIN, N_VAL  # noqa: E402
from synthetic import _TAB_CONT, SCENARIOS  # noqa: E402

plt.rcParams.update({"font.size": 12})
ROOT = Path(__file__).resolve().parents[1]
BLUE, GRAY = "#257de0", "#b5b5b5"
RELEVANT = [0, 1, 2, 3, _TAB_CONT, _TAB_CONT + 1, _TAB_CONT + 2]
N_PERM = 5


def main():
    scenario = SCENARIOS["tabular40d"]
    rng = np.random.default_rng(0)
    x, y = scenario.sample(N_TRAIN, rng)
    xv, yv = scenario.sample(N_VAL, rng)
    scenario.sample(N_CAL, rng)
    xt, yt = scenario.sample(N_TEST, rng)
    model = fit_cached(FSNM(), "tabular40d_s0_fsnm", x, y, xv, yv)

    psi = model.psi.predict(yt[:, None])
    loss = lambda xx: empirical_loss(model.phi.predict(xx) * model.sv, psi)
    base = loss(xt)
    perm_rng = np.random.default_rng(1)
    rel = np.zeros(scenario.dim)
    for j in range(scenario.dim):
        for _ in range(N_PERM):
            xp = xt.copy()
            xp[:, j] = perm_rng.permutation(xp[:, j])
            rel[j] += (loss(xp) - base) / N_PERM
    np.save(ROOT / "results" / "relevance_tabular40d.npy", rel)

    names = [f"$x_{{{j + 1}}}$" for j in range(_TAB_CONT)] + [f"$b_{{{j + 1}}}$" for j in range(scenario.dim - _TAB_CONT)]
    colors = [BLUE if j in RELEVANT else GRAY for j in range(scenario.dim)]
    fig, ax = plt.subplots(figsize=(10, 3.2), constrained_layout=True)
    ax.bar(range(scenario.dim), rel, color=colors, width=0.75)
    ax.axhline(0, color="#333333", lw=0.8)
    ax.set_xticks(range(scenario.dim))
    ax.set_xticklabels(names, fontsize=8, rotation=90)
    ax.set_ylabel("loss increase\nwhen permuted")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    handles = [matplotlib.patches.Patch(color=BLUE, label="enters the true law"),
               matplotlib.patches.Patch(color=GRAY, label="noise")]
    ax.legend(handles=handles, frameon=False, fontsize=10)
    out = ROOT / "slides" / "figures" / "relevance.pdf"
    fig.savefig(out)
    print("wrote", out, np.round(rel, 4))


if __name__ == "__main__":
    main()
