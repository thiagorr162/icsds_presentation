"""Kernel-smoothed FSNM: a weighted KDE of the training responses.

FSNM gives  F_x(t) = (1/n) sum_i 1[Y_i <= t] kappa(x, Y_i),  i.e. the empirical marginal of Y
reweighted by the fitted kernel, so its density is a weighted sample (jagged when binned).
Replacing each point mass by a Gaussian bump of width h gives

    p_x(y) = sum_i w_i(x) N(y; Y_i, h^2),   w_i(x) = kappa(x, Y_i)_+ / sum_j kappa(x, Y_j)_+,

with h chosen by validation log-likelihood. Same fitted kernel; only the marginal is smoothed.
"""

import numpy as np
from scipy import stats

BANDWIDTHS = np.geomspace(0.02, 0.5, 15)


class SmoothedFSNM:
    name = "FSNM (smoothed)"

    def __init__(self, fsnm, n_grid=1000):
        self.fsnm, self.n_grid = fsnm, n_grid
        self.y_train = fsnm.y_grid  # sorted training responses

    def weights(self, x):
        kappa = 1 + (self.fsnm.phi.predict(x) * self.fsnm.sv) @ self.fsnm.psi_grid.T
        kappa = np.clip(kappa, 0, None)
        return kappa / np.maximum(kappa.sum(axis=1, keepdims=True), 1e-12)

    def density(self, x, y):
        """p_x(y) at the points y (n_y,) for every row of x -> (n_x, n_y)."""
        return self.weights(x) @ stats.norm.pdf(y[None, :], self.y_train[:, None], self.h)

    def tune(self, xv, yv):
        w = self.weights(xv)
        scores = []
        for h in BANDWIDTHS:
            bumps = stats.norm.pdf(yv[None, :], self.y_train[:, None], h)  # (n_train, n_val)
            p = np.einsum("ij,ji->i", w, bumps)
            scores.append(np.mean(np.log(np.maximum(p, 1e-300))))
        self.h = float(BANDWIDTHS[int(np.argmax(scores))])
        lo, hi = self.y_train[0] - 3 * self.h, self.y_train[-1] + 3 * self.h
        self.y_grid = np.linspace(lo, hi, self.n_grid)
        self._cdf_basis = stats.norm.cdf(self.y_grid[None, :], self.y_train[:, None], self.h)
        return self

    def cdf(self, x):
        out = np.empty((len(x), self.n_grid))
        for s in range(0, len(x), 256):
            out[s:s + 256] = self.weights(x[s:s + 256]) @ self._cdf_basis
        return np.clip(out, 0, 1)
