"""Conditional-distribution estimators compared in the UQ benchmark.

Every CDF-based method exposes ``cdf(x) -> (n_x, n_grid)`` on a fixed response
grid (the sorted training responses), already projected onto valid CDFs.
CQR only produces an interval and is handled separately.
"""

from itertools import product

import numpy as np
from joblib import Parallel, delayed
from quantile_forest import RandomForestQuantileRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.tree import DecisionTreeRegressor

from fsnm import empirical_loss, fit_fsnm

BATCH = 256


def project_to_cdf(raw):
    """Anchored isotonic projection of each row onto monotone [0, 1] curves (as in the paper code)."""
    n_grid = raw.shape[1]
    grid = np.arange(n_grid + 2)
    weights = np.ones(n_grid + 2)
    weights[[0, -1]] = 1e6
    projector = IsotonicRegression(y_min=0.0, y_max=1.0, increasing=True)
    out = np.empty_like(raw)
    for row in range(len(raw)):
        augmented = np.concatenate(([0.0], raw[row], [1.0]))
        out[row] = projector.fit_transform(grid, augmented, sample_weight=weights)[1:-1]
    return out


# --- FSNM ----------------------------------------------------------------------

class FSNM:
    name = "FSNM"

    def __init__(self, ranks=(20,), depths=(3, 5), leaves=(100,),
                 step_size=0.1, max_iter=80, patience=10, n_jobs=8, fit_kwargs=None):
        self.grid_spec = list(product(ranks, depths, leaves))
        self.step_size, self.max_iter, self.patience, self.n_jobs = step_size, max_iter, patience, n_jobs
        self.fit_kwargs = fit_kwargs or {}

    def _fit_one(self, rank, depth, leaf, x, y, xv, yv):
        try:
            model = fit_fsnm(
                x, y, rank=rank, n_iterations=self.max_iter, step_size=self.step_size,
                max_depth=depth, min_samples_leaf=leaf, seed=0,
                validation_data=(xv, yv), patience=self.patience, **self.fit_kwargs,
            )
        except np.linalg.LinAlgError:
            return None
        phi_model, psi_model, sv, _ = model
        loss = empirical_loss(phi_model.predict(xv) * sv, psi_model.predict(yv[:, None]))
        return loss, (rank, depth, leaf), model

    def fit(self, x, y, xv, yv):
        fits = Parallel(n_jobs=self.n_jobs)(
            delayed(self._fit_one)(r, d, l, x, y, xv, yv) for r, d, l in self.grid_spec
        )
        fits = [f for f in fits if f is not None]
        _, self.config, (self.phi, self.psi, self.sv, self.history) = min(fits, key=lambda f: f[0])
        self.y_grid = np.sort(y)
        self.psi_grid = self.psi.predict(self.y_grid[:, None])
        return self

    def cdf(self, x):
        out = np.empty((len(x), len(self.y_grid)))
        for s in range(0, len(x), BATCH):
            phi = self.phi.predict(x[s:s + BATCH])
            weights = 1 + (phi * self.sv) @ self.psi_grid.T
            out[s:s + BATCH] = project_to_cdf(np.cumsum(weights, axis=1) / len(self.y_grid))
        return out


# --- fixed bins (FSNM with psi fixed = distribution regression) -------------------

class FixedBins:
    """L2-boosted multi-output trees on the indicators 1[Y <= t_k], t_k = empirical quantiles of Y.

    With psi fixed to bin indicators, the FSNM phi-block is a single regression of these
    indicators on X; we fit it with the same tree learner, boosted, with early stopping.
    """

    name = "Fixed bins"

    def __init__(self, n_bins=50, depths=(3, 5), leaves=(50, 100), step_size=0.1,
                 max_iter=300, patience=10, n_jobs=8):
        self.n_bins = n_bins
        self.grid_spec = list(product(depths, leaves))
        self.step_size, self.max_iter, self.patience, self.n_jobs = step_size, max_iter, patience, n_jobs

    def _boost(self, depth, leaf, x, targets, xv, targets_v):
        prediction = np.tile(targets.mean(axis=0), (len(x), 1))
        prediction_v = np.tile(targets.mean(axis=0), (len(xv), 1))
        trees, best, best_len, stale = [], np.inf, 0, 0
        for it in range(self.max_iter):
            tree = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf, random_state=it)
            tree.fit(x, targets - prediction)
            trees.append(tree)
            prediction += self.step_size * tree.predict(x)
            prediction_v += self.step_size * tree.predict(xv)
            loss = np.mean((prediction_v - targets_v) ** 2)
            if loss < best - 1e-12:
                best, best_len, stale = loss, len(trees), 0
            else:
                stale += 1
                if stale >= self.patience:
                    break
        return best, (depth, leaf), trees[:best_len]

    def fit(self, x, y, xv, yv):
        levels = (np.arange(1, self.n_bins) / self.n_bins)
        self.thresholds = np.quantile(y, levels)
        targets = (y[:, None] <= self.thresholds[None, :]).astype(float)
        targets_v = (yv[:, None] <= self.thresholds[None, :]).astype(float)
        self.base = targets.mean(axis=0)
        fits = Parallel(n_jobs=self.n_jobs)(
            delayed(self._boost)(d, l, x, targets, xv, targets_v) for d, l in self.grid_spec
        )
        _, self.config, self.trees = min(fits, key=lambda f: f[0])
        self.y_grid = np.sort(y)
        return self

    def cdf(self, x):
        at_thresholds = np.tile(self.base, (len(x), 1))
        for tree in self.trees:
            at_thresholds += self.step_size * tree.predict(x)
        # linear in y between thresholds (histogram density), anchored at 0 / 1 at the grid ends
        knots = np.concatenate([[self.y_grid[0]], self.thresholds, [self.y_grid[-1]]])
        padded = np.concatenate([np.zeros((len(x), 1)), at_thresholds, np.ones((len(x), 1))], axis=1)
        raw = np.stack([np.interp(self.y_grid, knots, row) for row in padded])
        out = np.empty_like(raw)
        for s in range(0, len(x), BATCH):
            out[s:s + BATCH] = project_to_cdf(raw[s:s + BATCH])
        return out


# --- quantile regression forest ---------------------------------------------------

class QRF:
    name = "QRF"
    levels = np.linspace(0.005, 0.995, 199)

    def __init__(self, leaves=(5, 20, 50), n_estimators=300, n_jobs=8):
        self.leaves, self.n_estimators, self.n_jobs = leaves, n_estimators, n_jobs

    def fit(self, x, y, xv, yv):
        best = None
        for leaf in self.leaves:
            model = RandomForestQuantileRegressor(
                n_estimators=self.n_estimators, min_samples_leaf=leaf, n_jobs=self.n_jobs, random_state=0,
            ).fit(x, y)
            q = model.predict(xv, quantiles=list(self.levels))
            pinball = np.mean(np.maximum(self.levels * (yv[:, None] - q), (self.levels - 1) * (yv[:, None] - q)))
            if best is None or pinball < best[0]:
                best = (pinball, leaf, model)
        _, self.config, self.model = best
        self.y_grid = np.sort(y)
        return self

    def cdf(self, x):
        q = np.sort(self.model.predict(x, quantiles=list(self.levels)), axis=1)
        out = np.empty((len(x), len(self.y_grid)))
        for i in range(len(x)):
            out[i] = np.interp(self.y_grid, q[i], self.levels, left=0.0, right=1.0)
        return out


# --- CQR -------------------------------------------------------------------------

class CQR:
    """Conformalized quantile regression with gradient-boosted quantile models."""

    name = "CQR"

    def __init__(self, alpha):
        self.alpha = alpha

    def fit(self, x, y, xv, yv):
        def model(q):
            return HistGradientBoostingRegressor(
                loss="quantile", quantile=q, max_iter=500, learning_rate=0.05,
                early_stopping=True, validation_fraction=0.15, random_state=0,
            ).fit(np.vstack([x, xv]), np.concatenate([y, yv]))
        self.lo, self.hi = model(self.alpha / 2), model(1 - self.alpha / 2)
        return self

    def interval(self, x):
        return self.lo.predict(x), self.hi.predict(x)


# --- FlexCode (Izbicki & Lee, 2017) -------------------------------------------------

class FlexCode:
    """Cosine basis in y, coefficients regressed on x with XGBoost; basis size and
    sharpening tuned on validation (the package's own tuning)."""

    name = "FlexCode"

    def __init__(self, max_basis=60, n_grid=1000, n_jobs=8):
        self.max_basis, self.n_grid, self.n_jobs = max_basis, n_grid, n_jobs

    def fit(self, x, y, xv, yv):
        import flexcode
        from flexcode.regression_models import XGBoost

        params = {"max_depth": 4, "learning_rate": 0.05, "n_estimators": 300,
                  "objective": "reg:squarederror"}
        self.model = flexcode.FlexCodeModel(XGBoost, max_basis=self.max_basis, regression_params=params)
        self.model.model.n_jobs = self.n_jobs
        self.model.fit(x, y)
        self.model.tune(xv, yv, sharpen_grid=np.linspace(0.1, 4.0, 14))
        self.config = (len(self.model.best_basis), self.model.sharpen_alpha)
        self.y_grid = np.sort(y)
        return self

    def cdf(self, x):
        out = np.empty((len(x), len(self.y_grid)))
        for s in range(0, len(x), BATCH):
            dens, z = self.model.predict(x[s:s + BATCH], n_grid=self.n_grid)
            z = z.ravel()
            cdf = np.cumsum(dens, axis=1) * (z[1] - z[0])
            cdf /= np.maximum(cdf[:, -1:], 1e-12)
            idx = np.searchsorted(z, self.y_grid, side="right") - 1
            raw = np.where(idx[None, :] >= 0, cdf[:, np.clip(idx, 0, None)], 0.0)
            out[s:s + BATCH] = project_to_cdf(raw)
        return out


# --- cache of fitted models --------------------------------------------------------

def fit_cached(method, key, x, y, xv, yv):
    """Fit ``method`` or load it from results/models/<key>.joblib (fitted models are reused
    across scripts: benchmark, figures, diagnostics). Delete the file to force a refit."""
    from pathlib import Path

    import joblib

    path = Path(__file__).resolve().parents[1] / "results" / "models" / f"{key}.joblib"
    if path.exists():
        return joblib.load(path)
    method.fit(x, y, xv, yv)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(method, path)
    return method
