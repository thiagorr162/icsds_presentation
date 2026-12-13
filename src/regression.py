"""Point regression from the conditional-law fits: E[Y | x] = mean of the estimated CDF, against
regressors trained for the mean (random forest, gradient boosting). Error against the exact
conditional mean of the synthetic law: E_X[(mu_hat(X) - mu(X))^2] on the test sample.

Usage: uv run python src/regression.py --scenario bimodal5d --seeds 0 1 2 3 4
Writes results/regression/<scenario>.csv.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor

from methods import fit_cached
from run_synthetic import N_CAL, N_TEST, N_TRAIN, N_VAL
from synthetic import SCENARIOS, _bimodal5_parts, _tabular_parts, _TAB_GAP  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "regression"


def true_mean(name, x):
    if name == "bimodal5d":
        w, up, lo = _bimodal5_parts(x)
        return w * up + (1 - w) * lo
    if name == "tabular40d":
        return _tabular_parts(x)[0]  # the two modes are symmetric around m(x)
    if name == "ring":
        return np.zeros(len(x))
    raise ValueError(name)


def cdf_mean(model, x):
    F = model.cdf(x)
    grid = model.y_grid
    mass = np.diff(np.concatenate([np.zeros((len(x), 1)), F], axis=1), axis=1)
    return mass @ grid + (1 - F[:, -1]) * grid[-1]


class RF:
    def fit(self, x, y, xv, yv):
        best = None
        for leaf in (1, 5, 20):
            m = RandomForestRegressor(300, min_samples_leaf=leaf, n_jobs=8, random_state=0).fit(x, y)
            err = np.mean((m.predict(xv) - yv) ** 2)
            if best is None or err < best[0]:
                best = (err, m)
        self.model = best[1]
        return self


class GB:
    def fit(self, x, y, xv, yv):
        self.model = HistGradientBoostingRegressor(max_iter=1000, learning_rate=0.05, early_stopping=True,
                                                   validation_fraction=0.15, random_state=0).fit(
            np.vstack([x, xv]), np.concatenate([y, yv]))
        return self


def run(name, seed):
    sc = SCENARIOS[name]
    rng = np.random.default_rng(seed)
    x, y = sc.sample(N_TRAIN, rng)
    xv, yv = sc.sample(N_VAL, rng)
    sc.sample(N_CAL, rng)
    xt, _ = sc.sample(N_TEST, rng)
    mu = true_mean(name, xt)
    rows = []
    for key, label in [("fsnm", "FSNM"), ("qrf", "QRF"), ("flexcode", "FlexCode")]:
        m = fit_cached(None, f"{name}_s{seed}_{key}", None, None, None, None)
        rows.append({"method": label, "mse": np.mean((cdf_mean(m, xt) - mu) ** 2)})
    for cls, label in [(RF, "Random forest (mean)"), (GB, "Gradient boosting (mean)")]:
        m = fit_cached(cls(), f"{name}_s{seed}_reg_{label.split()[0].lower()}", x, y, xv, yv)
        rows.append({"method": label, "mse": np.mean((m.model.predict(xt) - mu) ** 2)})
    for r in rows:
        r.update(scenario=name, seed=seed)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", nargs="+", default=["bimodal5d"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()
    df = pd.DataFrame([r for s in args.scenario for seed in args.seeds for r in run(s, seed)])
    OUT.mkdir(parents=True, exist_ok=True)
    for s in args.scenario:
        df[df.scenario == s].to_csv(OUT / f"{s}.csv", index=False)
    print(df.groupby(["scenario", "method"]).mse.agg(["mean", "std"]).round(4))
