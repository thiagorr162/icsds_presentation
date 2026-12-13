"""Multivariate response: Y in R^2 on a noisy circle whose radius and centre depend on x.

    X ~ Unif[-1, 1]^5;  Y = c(x) + r(x) (cos T, sin T) + 0.1 N(0, I_2),  T ~ Unif[0, 2 pi),
    r(x) = 1 + 0.5 x1,  c(x) = (0.5 x2, 0);  x3..x5 are noise.

90% FSNM HPD region: cell masses Ehat(1_A)(x) = (1/n) sum_i 1[Y_i in A] kappa_hat(x, Y_i) on a
40x40 grid, region = heaviest cells, split-conformalized with the HPD-split score. Reported: coverage
and area, next to the area of the true 90% HPD region.

Usage: uv run python src/multi_y.py --seeds 0 1 2 3 4
Fits cached in results/models/ring2d_s<seed>_fsnm.joblib; metrics in results/multiy/;
writes slides/figures/ring2d.pdf (seed 0).
"""

import argparse
import json
from itertools import product
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from fsnm import empirical_loss, fit_fsnm  # noqa: E402
from methods import fit_cached  # noqa: E402

plt.rcParams.update({"font.size": 12, "axes.titlesize": 13})
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "multiy"
ALPHA, DIM, SD = 0.1, 5, 0.1
N_TRAIN, N_VAL, N_CAL, N_TEST = 5000, 1000, 1000, 2000
EDGES = np.linspace(-2.6, 2.6, 41)
CELL = (EDGES[1] - EDGES[0]) ** 2
ORANGE = "#e07b25"


def centre_radius(x):
    return np.stack([0.5 * x[:, 1], np.zeros(len(x))], axis=1), 1 + 0.5 * x[:, 0]


def sample(n, rng):
    x = rng.uniform(-1, 1, size=(n, DIM))
    return x, sample_y(x, rng)


def sample_y(x, rng):
    c, r = centre_radius(x)
    t = rng.uniform(0, 2 * np.pi, len(x))
    return c + r[:, None] * np.stack([np.cos(t), np.sin(t)], axis=1) + SD * rng.standard_normal((len(x), 2))


def conformal_q(scores):
    k = int(np.ceil((1 - ALPHA) * (len(scores) + 1)))
    return np.sort(scores)[min(k, len(scores)) - 1]


# --- FSNM: region from cell masses ---------------------------------------------------------

class FSNM2D:
    name = "FSNM"

    def __init__(self, ranks=(20,), depths=(3, 5), leaves=(100,), step_size=0.1, max_iter=80, patience=10):
        self.grid_spec = list(product(ranks, depths, leaves))
        self.step_size, self.max_iter, self.patience = step_size, max_iter, patience

    def _fit_one(self, rank, depth, leaf, x, y, xv, yv):
        model = fit_fsnm(x, y, rank=rank, n_iterations=self.max_iter, step_size=self.step_size,
                         max_depth=depth, min_samples_leaf=leaf, seed=0,
                         validation_data=(xv, yv), patience=self.patience)
        phi, psi, sv, _ = model
        return empirical_loss(phi.predict(xv) * sv, psi.predict(yv)), (rank, depth, leaf), model

    def fit(self, x, y, xv, yv):
        fits = Parallel(n_jobs=len(self.grid_spec))(
            delayed(self._fit_one)(r, d, l, x, y, xv, yv) for r, d, l in self.grid_spec)
        _, self.config, (self.phi, self.psi, self.sv, _) = min(fits, key=lambda f: f[0])
        cells = cell_index(y)
        inside = cells >= 0
        self.n = len(y)
        # one-hot of the training Y_i's cell, so cell masses are one matrix product
        self.onehot = np.zeros((len(y), (len(EDGES) - 1) ** 2))
        self.onehot[np.arange(len(y))[inside], cells[inside]] = 1.0
        self.psi_train = self.psi.predict(y)
        return self

    def cell_mass(self, x):
        kappa = 1 + (self.phi.predict(x) * self.sv) @ self.psi_train.T
        mass = np.clip(kappa @ self.onehot / self.n, 0, None)
        return mass / mass.sum(axis=1, keepdims=True)


def cell_index(y):
    i = np.searchsorted(EDGES, y[:, 0], side="right") - 1
    j = np.searchsorted(EDGES, y[:, 1], side="right") - 1
    m = len(EDGES) - 1
    ok = (i >= 0) & (i < m) & (j >= 0) & (j < m)
    return np.where(ok, i * m + j, -1)


def hpd_H(mass):
    """H[x, cell] = mass of the cells at least as heavy as this one (HPD-split score)."""
    order = np.argsort(-mass, axis=1, kind="stable")
    cum = np.cumsum(np.take_along_axis(mass, order, axis=1), axis=1)
    H = np.empty_like(mass)
    np.put_along_axis(H, order, cum, axis=1)
    return H


def score_at(H, cells):
    out = np.full(len(cells), np.inf)
    ok = cells >= 0
    out[ok] = H[np.arange(len(cells))[ok], cells[ok]]
    return out


# --- one seed ---------------------------------------------------------------------------------

def data(seed):
    rng = np.random.default_rng(seed)
    return [sample(n, rng) for n in (N_TRAIN, N_VAL, N_CAL, N_TEST)]


def run(seed):
    path = OUT / f"ring2d_s{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    (x, y), (xv, yv), (xc, yc), (xt, yt) = data(seed)
    rows = []

    fsnm = fit_cached(FSNM2D(), f"ring2d_s{seed}_fsnm", x, y, xv, yv)
    q = conformal_q(score_at(hpd_H(fsnm.cell_mass(xc)), cell_index(yc)))
    sel = hpd_H(fsnm.cell_mass(xt)) <= q
    cells = cell_index(yt)
    covered = (cells >= 0) & sel[np.arange(len(yt)), np.maximum(cells, 0)]
    rows.append({"method": "FSNM HPD", "coverage": float(covered.mean()),
                 "area": float(np.mean(sel.sum(axis=1) * CELL))})

    rows.append({"method": "true HPD", "coverage": 1 - ALPHA, "area": float(np.mean(oracle_area(xt[:300])))})
    for r in rows:
        r["seed"] = seed
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=1))
    print(f"seed {seed}:", rows, flush=True)
    return rows


def true_density(x, grid):
    """p(y | x) on the points ``grid`` (m, 2): a circle convolved with N(0, SD^2 I)."""
    c, r = centre_radius(x)
    t = np.linspace(0, 2 * np.pi, 256, endpoint=False)
    out = np.zeros((len(x), len(grid)))
    for k, (ck, rk) in enumerate(zip(c, r)):
        pts = ck + rk * np.stack([np.cos(t), np.sin(t)], axis=1)
        d2 = ((grid[:, None, :] - pts[None, :, :]) ** 2).sum(-1)
        out[k] = np.exp(-d2 / (2 * SD ** 2)).mean(axis=1) / (2 * np.pi * SD ** 2)
    return out


FINE = np.linspace(-2.6, 2.6, 261)
FINE_C = (FINE[:-1] + FINE[1:]) / 2
FINE_GRID = np.stack(np.meshgrid(FINE_C, FINE_C, indexing="ij"), -1).reshape(-1, 2)
FINE_CELL = (FINE[1] - FINE[0]) ** 2


def oracle_area(x):
    """Area of the true 90% HPD region (smallest region with 90% mass), on a fine grid."""
    dens = true_density(x, FINE_GRID)
    mass = dens * FINE_CELL
    srt = -np.sort(-mass, axis=1)
    k = (np.cumsum(srt, axis=1) < (1 - ALPHA) * mass.sum(axis=1, keepdims=True)).sum(axis=1) + 1
    return k * FINE_CELL


def summary(df):
    stats = df.groupby("method")[["coverage", "area"]].mean()
    (ROOT / "results" / "multiy" / "summary.json").write_text(stats.to_json())
    print(stats.round(3))


def figure():
    (x, y), (xv, yv), (xc, yc), _ = data(0)
    fsnm = fit_cached(FSNM2D(), "ring2d_s0_fsnm", x, y, xv, yv)
    q = conformal_q(score_at(hpd_H(fsnm.cell_mass(xc)), cell_index(yc)))
    probes = [(-0.8, -0.6), (0.0, 0.0), (0.8, 0.6)]
    m = len(EDGES) - 1
    centres = (EDGES[:-1] + EDGES[1:]) / 2
    fig, axes = plt.subplots(2, 3, figsize=(9, 6.2), constrained_layout=True)
    for col, (x1, x2) in enumerate(probes):
        xp = np.zeros((1, DIM))
        xp[0, :2] = x1, x2
        true = true_density(xp, FINE_GRID)[0].reshape(len(FINE_C), -1)
        mass = fsnm.cell_mass(xp)[0].reshape(m, m)
        sel = (hpd_H(fsnm.cell_mass(xp)) <= q)[0].reshape(m, m)
        vmax = true.max()
        axes[0, col].pcolormesh(FINE, FINE, true.T, cmap="Blues", vmin=0, vmax=vmax, rasterized=True)
        axes[1, col].pcolormesh(EDGES, EDGES, (mass / CELL).T, cmap="Blues", vmin=0, vmax=vmax, rasterized=True)
        axes[1, col].contour(centres, centres, sel.T.astype(float), levels=[0.5], colors=ORANGE, linewidths=1.5)
        axes[0, col].set_title(rf"$x_1={x1}$, $x_2={x2}$", fontsize=12)
        for row in range(2):
            ax = axes[row, col]
            ax.set_aspect("equal")
            ax.set_xlim(-2.2, 2.2)
            ax.set_ylim(-2.2, 2.2)
            ax.set_xticks([-2, 0, 2])
            ax.set_yticks([-2, 0, 2])
    axes[0, 0].set_ylabel(r"true $p(y\mid x)$", fontsize=12)
    axes[1, 0].set_ylabel(r"FSNM $\hat p(y\mid x)$", fontsize=12)
    fig.legend(handles=[matplotlib.lines.Line2D([], [], color=ORANGE, lw=1.5,
                                                label="FSNM 90% HPD region (conformalized)")],
               loc="lower center", frameon=False, fontsize=11, bbox_to_anchor=(0.5, -0.04))
    out = ROOT / "slides" / "figures" / "ring2d.pdf"
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)


def figure_reverse():
    """X | Y with the same fit: E[x_j | y] over the y-plane, true (Monte Carlo) vs FSNM, for x1
    (radius), x2 (centre) and x3 (noise). Writes slides/figures/ring2d_reverse.pdf."""
    (x, y), (xv, yv), _, _ = data(0)
    fsnm = fit_cached(FSNM2D(), "ring2d_s0_fsnm", x, y, xv, yv)
    edges = np.linspace(-2.2, 2.2, 23)
    m = len(edges) - 1
    centres = (edges[:-1] + edges[1:]) / 2
    yc = np.stack(np.meshgrid(centres, centres, indexing="ij"), -1).reshape(-1, 2)
    w = np.clip(1 + (fsnm.psi.predict(yc) * fsnm.sv) @ fsnm.phi.predict(x).T, 0, None)
    w /= w.sum(axis=1, keepdims=True)
    xm, ym = sample(2_000_000, np.random.default_rng(99))
    i = np.searchsorted(edges, ym[:, 0], side="right") - 1
    j = np.searchsorted(edges, ym[:, 1], side="right") - 1
    ok = (i >= 0) & (i < m) & (j >= 0) & (j < m)
    cell = (i * m + j)[ok]
    count = np.bincount(cell, minlength=m * m)
    rare = count < 200  # cells the data almost never reach: left blank
    fig, axes = plt.subplots(2, 3, figsize=(9, 6.2), constrained_layout=True)
    for col, (k, label) in enumerate([(0, "$x_1$ (radius)"), (1, "$x_2$ (centre)"), (2, "$x_3$ (noise)")]):
        true = np.bincount(cell, weights=xm[ok, k], minlength=m * m) / np.maximum(count, 1)
        est = w @ x[:, k]
        for row, vals in enumerate([true, est]):
            ax = axes[row, col]
            im = ax.pcolormesh(edges, edges, np.where(rare, np.nan, vals).reshape(m, m).T,
                               cmap="RdBu_r", vmin=-0.6, vmax=0.6, rasterized=True)
            ax.set_aspect("equal")
            ax.set_xticks([-2, 0, 2])
            ax.set_yticks([-2, 0, 2])
        axes[0, col].set_title(f"E[{label}$\\mid y$]", fontsize=12)
    axes[0, 0].set_ylabel("true", fontsize=12)
    axes[1, 0].set_ylabel("FSNM", fontsize=12)
    fig.colorbar(im, ax=axes, shrink=0.6)
    out = ROOT / "slides" / "figures" / "ring2d_reverse.pdf"
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)


def figure_queries():
    """Same fit, three choices of g: E[Y_1 | x] along x2 (centre), E[|Y| | x] along x1 (radius),
    P(|Y| > 1.2 | x) along x1. Truth by Monte Carlo at each x. Writes slides/figures/queries_ring2d.pdf."""
    (x, y), (xv, yv), _, _ = data(0)
    fsnm = fit_cached(FSNM2D(), "ring2d_s0_fsnm", x, y, xv, yv)
    grid = np.linspace(-1, 1, 81)
    rng = np.random.default_rng(7)
    queries = [(1, lambda t: t[:, 0], r"$g(y)=y_1$: $\ \mathbb{E}[Y_1\mid x]$", "$x_2$"),
               (0, lambda t: np.linalg.norm(t, axis=1), r"$g(y)=\|y\|$: $\ \mathbb{E}[\|Y\|\mid x]$", "$x_1$"),
               (0, lambda t: (np.linalg.norm(t, axis=1) > 1.2).astype(float),
                r"$g(y)=\mathbf{1}[\|y\|>1.2]$: $\ \mathbb{P}(\|Y\|>1.2\mid x)$", "$x_1$")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), constrained_layout=True)
    for ax, (coord, g, title, xlabel) in zip(axes, queries):
        xp = np.zeros((len(grid), DIM))
        xp[:, coord] = grid
        kappa = 1 + (fsnm.phi.predict(xp) * fsnm.sv) @ fsnm.psi_train.T
        est = kappa @ g(y) / len(y)
        true = np.array([g(sample_y(np.repeat(xp[k:k + 1], 20000, axis=0), rng)).mean() for k in range(len(grid))])
        ax.plot(grid, true, color="#333333", lw=2, label="truth")
        ax.plot(grid, est, color="#257de0", lw=2, label="FSNM, same fit")
        ax.set_title(title, fontsize=12)
        ax.set_xlabel(xlabel)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].legend(frameon=False, fontsize=10)
    out = ROOT / "slides" / "figures" / "queries_ring2d.pdf"
    fig.savefig(out)
    print("wrote", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    parser.add_argument("--reverse", action="store_true", help="only the X | Y figure")
    parser.add_argument("--queries", action="store_true", help="only the many-queries figure")
    args = parser.parse_args()
    if args.queries:
        figure_queries()
        raise SystemExit
    if args.reverse:
        figure_reverse()
        raise SystemExit
    rows = [r for s in args.seeds for r in run(s)]
    summary(pd.DataFrame(rows))
    figure()
