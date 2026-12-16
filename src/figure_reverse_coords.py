"""Bimodal 5-D and tabular 40-D, reverse direction: covariates given the response, from the
cached FSNM fits (seed 0). Per covariate: E[X_j | y]
(binary covariates: P(X_j = 1 | y)), true (Monte Carlo) vs FSNM.

Usage: uv run python src/figure_reverse_coords.py
Writes slides/figures/reverse_bimodal5d.pdf and reverse_tabular40d.pdf.
"""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 12, "axes.titlesize": 13})

from methods import fit_cached  # noqa: E402
from reverse import weights  # noqa: E402
from run_synthetic import N_TRAIN  # noqa: E402
from synthetic import SCENARIOS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, BLUE = "#333333", "#257de0"
N_MC, N_BINS = 1_000_000, 40
PANELS = {"bimodal5d": [(0, "$x_1$", False), (1, "$x_2$", False), (2, "$x_3$ (noise)", False)],
          "tabular40d": [(1, "$x_2$", False), (20, "$b_1$", True), (22, "$b_3$", True), (5, "$x_6$ (noise)", False)]}


def wquantile(values, w, level):
    """Row-wise weighted quantile of ``values`` (n,) under weights w (m, n)."""
    order = np.argsort(values)
    cum = np.cumsum(w[:, order], axis=1)
    return values[order][np.argmax(cum >= level, axis=1)]


def main(name):
    sc = SCENARIOS[name]
    x, _ = sc.sample(N_TRAIN, np.random.default_rng(0))
    model = fit_cached(None, f"{name}_s0_fsnm", None, None, None, None)
    xm, ym = sc.sample(N_MC, np.random.default_rng(99))
    edges = np.quantile(ym, np.linspace(0.01, 0.99, N_BINS + 1))
    b = np.searchsorted(edges, ym, side="right") - 1
    groups = [np.flatnonzero(b == k) for k in range(N_BINS)]
    yc = np.array([np.median(ym[g]) for g in groups])
    W = weights(model, x, yc)

    panels = PANELS[name]
    ncol = len(panels)
    nrow = int(np.ceil(len(panels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3 * ncol, 2.9 * nrow), constrained_layout=True, squeeze=False)
    for ax, (j, label, binary) in zip(axes.ravel(), panels):
        true_mean = np.array([xm[g, j].mean() for g in groups])
        ax.plot(yc, true_mean, color=INK, lw=2, label="true")
        ax.plot(yc, W @ x[:, j], color=BLUE, lw=2, label="FSNM")
        if not binary:
            ax.set_ylim(-0.8, 0.8)
            ax.set_title(f"E[{label}$\\mid y$]")
        else:
            ax.set_ylim(-0.05, 1.05)
            ax.set_title(f"P({label}$=1\\mid y$)")
        ax.set_xlabel("$y$")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    handles = [matplotlib.lines.Line2D([], [], color=INK, lw=2, label="true"),
               matplotlib.lines.Line2D([], [], color=BLUE, lw=2, label="FSNM")]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, fontsize=11, bbox_to_anchor=(0.5, -0.1 / nrow))
    out = ROOT / "slides" / "figures" / f"reverse_{name}.pdf"
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)

    # one panel per file, for slides that put a box next to a single covariate
    for j, label, binary in panels:
        fig, ax = plt.subplots(figsize=(4.2, 3.3), constrained_layout=True)
        ax.plot(yc, np.array([xm[g, j].mean() for g in groups]), color=INK, lw=2, label="true")
        ax.plot(yc, W @ x[:, j], color=BLUE, lw=2, label="FSNM")
        if not binary:
            ax.set_ylim(-0.8, 0.8)
            ax.set_title(f"E[{label}$\\mid y$]")
        else:
            ax.set_ylim(-0.05, 1.05)
            ax.set_title(f"P({label}$=1\\mid y$)")
        ax.set_xlabel("$y$")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False, fontsize=10)
        out = ROOT / "slides" / "figures" / f"reverse_{name}_x{j + 1}.pdf"
        fig.savefig(out)
        print("wrote", out)


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:] or PANELS:
        main(name)
