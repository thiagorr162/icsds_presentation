"""True vs FSNM conditional densities in the 40-D tabular scenario, at four covariate profiles.

Uses the cached benchmark fit (seed 0), or a larger sample with --n.
Usage: uv run python src/figure_density_tabular.py [--n 20000]
"""

import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from methods import FSNM, fit_cached  # noqa: E402
from run_synthetic import N_TRAIN, N_VAL, cdf_at, hpd_scores  # noqa: E402
from synthetic import _TAB_CONT, SCENARIOS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
N_FIG = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else N_TRAIN  # training size
BLUE, GRAY = "#257de0", "#8a8a8a"
# profile name -> ({continuous index: value}, {binary index: value}); everything else 0
PROFILES = {
    r"A: $x=0$": ({}, {}),
    r"B: $x_1=0.5,\ x_4=0.9,\ b_1=b_2=1$": ({0: 0.5, 3: 0.9}, {0: 1, 1: 1}),
    r"C: $b_3=1$": ({}, {2: 1}),
    r"D: $x_2=-0.5,\ x_4=0.8,\ b_2=b_3=1$": ({1: -0.5, 3: 0.8}, {1: 1, 2: 1}),
}


def style(ax):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)


def main():
    scenario = SCENARIOS["tabular40d"]
    rng = np.random.default_rng(0)
    x, y = scenario.sample(N_FIG, rng)
    xv, yv = scenario.sample(N_FIG // 5, rng)
    key = "tabular40d_s0_fsnm" if N_FIG == N_TRAIN else f"tabular40d_s0_fsnm_n{N_FIG}"
    fsnm = fit_cached(FSNM(), key, x, y, xv, yv)  # n = N_TRAIN: same fit as the benchmark

    probe = np.zeros((len(PROFILES), scenario.dim))
    for k, (cont, binary) in enumerate(PROFILES.values()):
        for j, v in cont.items():
            probe[k, j] = v
        for j, v in binary.items():
            probe[k, _TAB_CONT + j] = v

    edges = np.linspace(-3.5, 4.5, 41)  # bin width 0.2: display resolution only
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
    y_fine = np.linspace(edges[0], edges[-1], 500)
    d_true = [np.gradient(scenario.cdf(y_fine, np.repeat(p[None], len(y_fine), 0)), y_fine) for p in probe]

    fig, axes = plt.subplots(1, 4, figsize=(13, 2.9), gridspec_kw={"wspace": 0.12})
    for k, (ax, name) in enumerate(zip(axes, PROFILES)):
        ax.fill_between(y_fine, d_true[k], color=GRAY, alpha=0.3, lw=0)
        ax.plot(y_fine, d_true[k], color=GRAY, lw=1.5, label="true")
        ax.step(centres, d_est[k], where="mid", color=BLUE, lw=1.8, label="FSNM")
        top = ax.get_ylim()[1]
        for row, (mask, color, label) in enumerate([(m_true[k], GRAY, "true 90% HPD set"),
                                                     (m_est[k], BLUE, "FSNM 90% HPD set")]):
            level = -0.1 * top * (row + 1)
            padded = np.concatenate([[False], mask, [False]]).astype(int)
            starts, ends = np.flatnonzero(np.diff(padded) == 1), np.flatnonzero(np.diff(padded) == -1)
            for n, (a, b) in enumerate(zip(starts, ends)):
                ax.plot([edges[a], edges[b]], [level, level], color=color, lw=4,
                        solid_capstyle="butt", label=label if n == 0 else None)
        ax.set_title(name, fontsize=10, loc="left")
        ax.set_yticks([])
        ax.set_xlim(edges[0], edges[-1])
        ax.set_xlabel("y")
        style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, loc="lower center", ncol=4, bbox_to_anchor=(0.5, 1.0))

    fig.savefig(ROOT / "slides" / "figures" / "density_tabular.pdf", bbox_inches="tight")
    fig.savefig(ROOT / "results" / "synthetic" / "density_tabular.png", dpi=150, bbox_inches="tight")
    print("saved")


if __name__ == "__main__":
    main()
