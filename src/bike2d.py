"""Real data with Y in R^2: bike sharing, Y = (log(1+casual+U), log(1+registered+U')), U, U' ~ U[0,1) (jitter).

Same covariates as the bike benchmark (weather, season, hour, weekday, ...). FSNM fit on (X, Y);
90% HPD region from cell masses on a 40x40 grid, split-conformalized with the HPD-split score.
Splits per seed: 60% train / 20% validation / 10% calibration / 10% test.

Usage: uv run python src/bike2d.py --seeds 0 1 2 3 4
Fits cached in results/models/bike2d_jit_s<seed>_fsnm.joblib; metrics in results/multiy/bike2d_jit_*.json;
writes slides/figures/bike2d.pdf (seed 0).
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

plt.rcParams.update({"font.size": 12, "axes.titlesize": 12})
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "multiy"
ALPHA = 0.1
EDGES = np.linspace(0, 7.2, 41)
CELL = (EDGES[1] - EDGES[0]) ** 2
M = len(EDGES) - 1
ORANGE = "#e07b25"


def load():
    d = pd.read_csv(ROOT / "data" / "real" / "bike_train.csv")
    d = pd.concat([d, pd.get_dummies(d["season"], prefix="season"),
                   pd.get_dummies(d["weather"], prefix="weather")], axis=1)
    d = d.drop(columns=["season", "weather"])
    t = pd.DatetimeIndex(d.datetime)
    d["hour"], d["day"], d["month"], d["year"] = t.hour, t.dayofweek, t.month, t.year - 2011
    # counts jittered with U[0,1) so the low counts are not point masses
    counts = d[["casual", "registered"]].values.astype(float)
    y = np.log1p(counts + np.random.default_rng(0).uniform(size=counts.shape))
    x = d.drop(columns=["datetime", "casual", "registered", "count"]).astype(float)
    return x, y


def cell_index(y):
    i = np.searchsorted(EDGES, y[:, 0], side="right") - 1
    j = np.searchsorted(EDGES, y[:, 1], side="right") - 1
    ok = (i >= 0) & (i < M) & (j >= 0) & (j < M)
    return np.where(ok, i * M + j, -1)


def hpd_H(mass):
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


def conformal_q(scores):
    k = int(np.ceil((1 - ALPHA) * (len(scores) + 1)))
    return np.sort(scores)[min(k, len(scores)) - 1]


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
        self.onehot = np.zeros((len(y), M * M))
        self.onehot[np.arange(len(y))[inside], cells[inside]] = 1.0
        self.psi_train = self.psi.predict(y)
        return self

    def cell_mass(self, x):
        kappa = 1 + (self.phi.predict(x) * self.sv) @ self.psi_train.T
        mass = np.clip(kappa @ self.onehot / self.n, 0, None)
        return mass / mass.sum(axis=1, keepdims=True)


def splits(seed):
    xdf, y = load()
    x = xdf.values.astype(float)
    perm = np.random.default_rng(seed).permutation(len(y))
    a, b, c = int(0.6 * len(y)), int(0.8 * len(y)), int(0.9 * len(y))
    return xdf, x, y, perm[:a], perm[a:b], perm[b:c], perm[c:]


def run(seed):
    path = OUT / f"bike2d_jit_s{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    _, x, y, tr, va, ca, te = splits(seed)
    fsnm = fit_cached(FSNM2D(), f"bike2d_jit_s{seed}_fsnm", x[tr], y[tr], x[va], y[va])
    q = conformal_q(score_at(hpd_H(fsnm.cell_mass(x[ca])), cell_index(y[ca])))
    sel = hpd_H(fsnm.cell_mass(x[te])) <= q
    cells = cell_index(y[te])
    covered = (cells >= 0) & sel[np.arange(len(te)), np.maximum(cells, 0)]
    # reference: the marginal 90% HPD region (same for every x), conformalized the same way
    marg = np.bincount(cell_index(y[tr])[cell_index(y[tr]) >= 0], minlength=M * M) / len(tr)
    Hm = hpd_H(marg[None, :])[0]
    qm = conformal_q(Hm[cell_index(y[ca])])
    cov_m = (Hm[cell_index(y[te])] <= qm).mean()
    rows = [{"method": "FSNM HPD", "coverage": float(covered.mean()),
             "area": float(np.mean(sel.sum(axis=1) * CELL)), "seed": seed, "config": str(fsnm.config)},
            {"method": "marginal HPD", "coverage": float(cov_m),
             "area": float((Hm <= qm).sum() * CELL), "seed": seed}]
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=1))
    print(f"seed {seed}:", rows, flush=True)
    return rows


PROBES = [("Weekday, 8am", dict(workingday=1, hour=8)),
          ("Saturday, 2pm", dict(workingday=0, day=5, hour=14)),
          ("Weekday, 3am", dict(workingday=1, hour=3))]


def figure():
    xdf, x, y, tr, va, ca, te = splits(0)
    fsnm = fit_cached(FSNM2D(), "bike2d_jit_s0_fsnm", x[tr], y[tr], x[va], y[va])
    q = conformal_q(score_at(hpd_H(fsnm.cell_mass(x[ca])), cell_index(y[ca])))
    # a typical summer day of 2012 with clear weather; only the conditions in PROBES change
    base = xdf[(xdf.year == 1) & (xdf.month == 7) & (xdf.weather_1 == 1) & (xdf.holiday == 0)]
    base = base.median(numeric_only=True)
    centres = (EDGES[:-1] + EDGES[1:]) / 2
    ticks = [0, 1, 2, 3, 4, 5, 6]
    tick_labels = [f"{np.expm1(t):.0f}" for t in ticks]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.9), constrained_layout=True)
    for ax, (title, cond) in zip(axes, PROBES):
        xp = base.copy()
        for k, v in cond.items():
            xp[k] = v
        xp = xp[xdf.columns].values.astype(float)[None, :]
        mass = fsnm.cell_mass(xp)
        sel = (hpd_H(mass) <= q)[0].reshape(M, M)
        dens = mass[0].reshape(M, M) / CELL
        ax.pcolormesh(EDGES, EDGES, dens.T, cmap="Blues", vmin=0, rasterized=True)
        ax.contour(centres, centres, sel.T.astype(float), levels=[0.5], colors=ORANGE, linewidths=1.6)
        ax.set_title(title)
        ax.set_aspect("equal")
        ax.set_xlim(0, 7.2)
        ax.set_ylim(0, 7.2)
        ax.set_xticks(ticks, tick_labels, fontsize=9)
        ax.set_yticks(ticks, tick_labels, fontsize=9)
        ax.set_xlabel("casual rentals")
    axes[0].set_ylabel("registered rentals")
    fig.legend(handles=[matplotlib.patches.Patch(color=plt.get_cmap("Blues")(0.7),
                                                 label=r"FSNM estimated density $\hat p(y\mid x)$"),
                        matplotlib.lines.Line2D([], [], color=ORANGE, lw=1.6,
                                                label="its 90% HPD region (conformalized)")],
               loc="lower center", ncol=2, frameon=False, fontsize=11, bbox_to_anchor=(0.5, -0.08))
    out = ROOT / "slides" / "figures" / "bike2d.pdf"
    fig.savefig(out, bbox_inches="tight")
    print("wrote", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()
    df = pd.DataFrame([r for s in args.seeds for r in run(s)])
    print(df.groupby("method")[["coverage", "area"]].mean().round(3))
    figure()
