"""Reverse direction with the same fit: X | Y from the cached FSNM kernels (seed 0).

    E*(f)(y) = E[f(X) | Y=y] ~ sum_i f(X_i) w_i(y),  w_i(y) proportional to kappa_hat(X_i, y),

over the training X_i. For every coordinate X_j: E[X_j | y], E[|X_j| | y] and the CDF P(X_j <= t | y), compared
with Monte-Carlo truth (2M draws, Y split into quantile bins).

Usage: uv run python src/reverse.py
Writes results/reverse/<scenario>.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from methods import fit_cached
from run_synthetic import N_TRAIN
from synthetic import SCENARIOS

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "reverse"
N_MC, N_BINS = 2_000_000, 40
T_LEVELS = np.linspace(0.1, 0.9, 9)  # CDF checked at these quantiles of X_j


def weights(model, x_train, y):
    """(n_y, n_train) normalised weights from kappa_hat(X_i, y), clipped at 0."""
    w = 1 + (model.psi.predict(y[:, None]) * model.sv) @ model.phi.predict(x_train).T
    w = np.clip(w, 0, None)
    return w / w.sum(axis=1, keepdims=True)


def run(name):
    sc = SCENARIOS[name]
    x, _ = sc.sample(N_TRAIN, np.random.default_rng(0))
    model = fit_cached(None, f"{name}_s0_fsnm", None, None, None, None)
    xm, ym = sc.sample(N_MC, np.random.default_rng(99))
    edges = np.quantile(ym, np.linspace(0.01, 0.99, N_BINS + 1))
    b = np.searchsorted(edges, ym, side="right") - 1
    keep = (b >= 0) & (b < N_BINS)
    yc = np.array([np.median(ym[keep & (b == k)]) for k in range(N_BINS)])
    W = weights(model, x, yc)
    rows = []
    for j in range(sc.dim):
        t = np.quantile(xm[:, j], T_LEVELS)
        t = np.unique(t)
        true_mean = np.array([xm[keep & (b == k), j].mean() for k in range(N_BINS)])
        true_cdf = np.array([[np.mean(xm[keep & (b == k), j] <= s) for s in t] for k in range(N_BINS)])
        est_mean = W @ x[:, j]
        est_cdf = W @ (x[:, j][:, None] <= t[None, :]).astype(float)
        true_abs = np.array([np.abs(xm[keep & (b == k), j]).mean() for k in range(N_BINS)])
        est_abs = W @ np.abs(x[:, j])
        rows.append({"coord": j, "sd_true_abs": true_abs.std(),
                     "corr_abs": np.corrcoef(est_abs, true_abs)[0, 1] if true_abs.std() > 1e-2 else np.nan, "sd_true_mean": true_mean.std(), "sd_est_mean": est_mean.std(),
                     "rmse_mean": np.sqrt(np.mean((est_mean - true_mean) ** 2)),
                     "corr_mean": np.corrcoef(est_mean, true_mean)[0, 1] if true_mean.std() > 1e-3 else np.nan,
                     "cdf_err": np.mean(np.abs(est_cdf - true_cdf))})
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / f"{name}.csv", index=False)
    return df


if __name__ == "__main__":
    for name in ["bimodal5d", "tabular40d", "ring"]:
        df = run(name)
        print(f"\n== {name}")
        print(df.round(3).to_string(index=False))
