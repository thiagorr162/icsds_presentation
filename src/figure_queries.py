"""One FSNM fit, many queries: E[Y|X], sd(Y|X) and P(Y>1|X) from the same kernel, vs the truth.

Scenarios: 1-D bimodal (fit results/models/bimodal_s0_fsnm.joblib -> queries.pdf) and the 5-D bimodal
of the talk, along x1 with x2..x5 = 0 (fit bimodal5d_s0_fsnm.joblib -> queries_bimodal5d.pdf).
Each curve is E_hat(g)(x) = (1/n) sum_i g(Y_i) kappa_hat(x, Y_i) for a different g; nothing is refitted.
Ring (fit ring_s0_fsnm.joblib -> queries_ring.pdf): E[Y|x] = 0, E[|Y| | x] and P(|Y| < 0.3 | x).
Usage: uv run python src/figure_queries.py [--scenario bimodal5d | ring]
"""

from pathlib import Path

import matplotlib
import numpy as np
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from methods import FSNM, fit_cached  # noqa: E402
from run_synthetic import N_TRAIN, N_VAL  # noqa: E402
from synthetic import _RING_R, _RING_SD, _BI2_SD, _BI_SD, SCENARIOS, _bimodal5_parts, _bimodal_parts  # noqa: E402

plt.rcParams.update({"font.size": 12, "axes.titlesize": 13})
ROOT = Path(__file__).resolve().parents[1]
BLUE, INK = "#257de0", "#333333"
X = np.linspace(-1, 1, 201)[:, None]


def truth(x, name="bimodal"):
    w, up, lo = _bimodal_parts(x) if name == "bimodal" else _bimodal5_parts(x)
    sd = _BI_SD if name == "bimodal" else _BI2_SD
    s2 = sd ** 2
    mean = w * up + (1 - w) * lo
    second = w * (up ** 2 + s2) + (1 - w) * (lo ** 2 + s2)
    tail = w * stats.norm.sf(1, up, sd) + (1 - w) * stats.norm.sf(1, lo, sd)
    return mean, np.sqrt(second - mean ** 2), tail


HOLE = 0.3


def ring_truth(x):
    a, sd = _RING_R * np.sqrt(1 - x[:, 0] ** 2), _RING_SD
    abs_mean = sd * np.sqrt(2 / np.pi) * np.exp(-a ** 2 / (2 * sd ** 2)) + a * (1 - 2 * stats.norm.cdf(-a / sd))
    hole = stats.norm.cdf((HOLE - a) / sd) - stats.norm.cdf((-HOLE - a) / sd)
    return np.zeros(len(x)), abs_mean, hole


def ring():
    """Ring: E[Y|x] is 0 for every x, but E[|Y| | x] and P(|Y| < 0.3 | x) show the ring."""
    scenario = SCENARIOS["ring"]
    rng = np.random.default_rng(0)
    x, y = scenario.sample(N_TRAIN, rng)
    xv, yv = scenario.sample(N_VAL, rng)
    model = fit_cached(FSNM(), "ring_s0_fsnm", x, y, xv, yv)
    X = np.linspace(-1, 1, 201)[:, None]
    yi = model.y_grid
    kappa = 1 + (model.phi.predict(X) * model.sv) @ model.psi_grid.T
    E = lambda g: (kappa * g(yi)[None, :]).mean(axis=1)  # noqa: E731
    est = (E(lambda t: t), E(np.abs), E(lambda t: (np.abs(t) < HOLE).astype(float)))
    titles = [r"$g(y)=y$: $\ \mathbb{E}[Y\mid x]$", r"$g(y)=|y|$: $\ \mathbb{E}[|Y|\mid x]$",
              r"$g(y)=\mathbf{1}[|y|<0.3]$: $\ \mathbb{P}(|Y|<0.3\mid x)$"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), constrained_layout=True)
    for ax, t, e, title in zip(axes, ring_truth(X), est, titles):
        ax.plot(X[:, 0], t, color=INK, lw=2, label="truth")
        ax.plot(X[:, 0], e, color=BLUE, lw=2, label="FSNM, same fit")
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("$x$")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylim(-1, 1)
    axes[0].legend(frameon=False, fontsize=10)
    out = ROOT / "slides" / "figures" / "queries_ring.pdf"
    fig.savefig(out)
    print("wrote", out)

    # one panel per file, for slides that put a box next to a single query
    for k, (t, e, title, key) in enumerate(zip(ring_truth(X), est, titles, ("mean", "abs", "hole"))):
        fig, ax = plt.subplots(figsize=(4.2, 3.3), constrained_layout=True)
        ax.plot(X[:, 0], t, color=INK, lw=2, label="truth")
        ax.plot(X[:, 0], e, color=BLUE, lw=2, label="FSNM")
        ax.set_title(title.replace("g(", "f(").replace("$g=", "$f="), fontsize=12)
        ax.set_xlabel("$x$")
        if k == 0:
            ax.set_ylim(-1, 1)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False, fontsize=10)
        out = ROOT / "slides" / "figures" / f"queries_ring_{key}.pdf"
        fig.savefig(out)
        print("wrote", out)


def main(name="bimodal"):
    scenario = SCENARIOS[name]
    rng = np.random.default_rng(0)
    x, y = scenario.sample(N_TRAIN, rng)
    xv, yv = scenario.sample(N_VAL, rng)
    model = fit_cached(FSNM(), f"{name}_s0_fsnm", x, y, xv, yv)
    X = np.zeros((201, scenario.dim))
    X[:, 0] = np.linspace(-1, 1, 201)

    yi = model.y_grid                                    # the training Y_i
    kappa = 1 + (model.phi.predict(X) * model.sv) @ model.psi_grid.T
    E = lambda g: (kappa * g(yi)[None, :]).mean(axis=1)  # E_hat(g)(x)
    mean = E(lambda t: t)
    sd = np.sqrt(np.clip(E(lambda t: t ** 2) - mean ** 2, 0, None))
    tail = E(lambda t: (t > 1).astype(float))

    true = truth(X, name)
    est = (mean, sd, tail)
    titles = [r"$g(y)=y$: $\ \mathbb{E}[Y\mid x]$", r"$g(y)=y,y^2$: $\ \mathrm{sd}(Y\mid x)$",
              r"$g(y)=\mathbf{1}[y>1]$: $\ \mathbb{P}(Y>1\mid x)$"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), constrained_layout=True)
    for ax, t, e, title in zip(axes, true, est, titles):
        ax.plot(X[:, 0], t, color=INK, lw=2, label="truth")
        ax.plot(X[:, 0], e, color=BLUE, lw=2, label="FSNM, same fit")
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("$x$" if name == "bimodal" else "$x_1$")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(frameon=False, fontsize=10)
    out = ROOT / "slides" / "figures" / ("queries.pdf" if name == "bimodal" else f"queries_{name}.pdf")
    fig.savefig(out)
    print("wrote", out)

    # one panel per file, for slides that put a box next to a single query
    stem = "queries" if name == "bimodal" else f"queries_{name}"
    for t, e, title, key in zip(true, est, titles, ("mean", "sd", "tail")):
        fig, ax = plt.subplots(figsize=(4.2, 3.3), constrained_layout=True)
        ax.plot(X[:, 0], t, color=INK, lw=2, label="truth")
        ax.plot(X[:, 0], e, color=BLUE, lw=2, label="FSNM")
        ax.set_title(title.replace("g(", "f(").replace("$g=", "$f="), fontsize=12)
        ax.set_xlabel("$x$" if name == "bimodal" else "$x_1$")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False, fontsize=10)
        out = ROOT / "slides" / "figures" / f"{stem}_{key}.pdf"
        fig.savefig(out)
        print("wrote", out)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="bimodal")
    name = parser.parse_args().scenario
    ring() if name == "ring" else main(name)
