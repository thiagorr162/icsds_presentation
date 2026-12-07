"""Synthetic regression problems with a known conditional law P(Y | X).

Each scenario exposes ``sample(n, rng)`` and ``cdf(y, x)``, the true conditional
CDF, so conditional coverage of any interval can be computed exactly.
"""

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy import stats


@dataclass
class Scenario:
    name: str
    dim: int
    sample: Callable[[int, np.random.Generator], tuple[np.ndarray, np.ndarray]]
    cdf: Callable[[np.ndarray, np.ndarray], np.ndarray]


# --- heteroscedastic Gaussian -------------------------------------------------

def _hetero_mean(x):
    return np.sin(np.pi * x[:, 0])


def _hetero_scale(x):
    return 0.1 + 0.5 * np.abs(x[:, 0])


def _hetero_sample(n, rng, dim=1):
    x = rng.uniform(-1, 1, size=(n, dim))
    y = _hetero_mean(x) + _hetero_scale(x) * rng.standard_normal(n)
    return x, y


def _hetero_cdf(y, x):
    return stats.norm.cdf(y, loc=_hetero_mean(x), scale=_hetero_scale(x))


# --- bimodal mixture -----------------------------------------------------------
# Two components whose weight and separation depend on x: unimodal near x=-1,
# clearly bimodal for x>0. Central intervals waste mass between the modes.

_BI_SD = 0.25


def _bimodal_parts(x):
    weight = 1 / (1 + np.exp(-4 * x[:, 0]))        # weight of the upper mode
    gap = 0.5 + 1.0 * (x[:, 0] + 1)                # separation in [0.5, 2.5]
    return weight, gap / 2, -gap / 2


def _bimodal_sample(n, rng, dim=1):
    x = rng.uniform(-1, 1, size=(n, dim))
    weight, upper, lower = _bimodal_parts(x)
    upper_draw = rng.uniform(size=n) < weight
    centre = np.where(upper_draw, upper, lower)
    y = centre + _BI_SD * rng.standard_normal(n)
    return x, y


def _bimodal_cdf(y, x):
    weight, upper, lower = _bimodal_parts(x)
    return (
        weight * stats.norm.cdf(y, upper, _BI_SD)
        + (1 - weight) * stats.norm.cdf(y, lower, _BI_SD)
    )


SCENARIOS = {
    "heteroscedastic": Scenario("heteroscedastic", 1, _hetero_sample, _hetero_cdf),
    "bimodal": Scenario("bimodal", 1, _bimodal_sample, _bimodal_cdf),
}


# --- bimodal with 5-dimensional X (only x1, x2 relevant) -------------------------------

_BI2_SD = 0.3


def _bimodal5_parts(x):
    weight = 1 / (1 + np.exp(-3 * (x[:, 0] + x[:, 1])))
    upper = 1.5 + 0.5 * x[:, 1]
    lower = -1.5 + 0.5 * np.sin(np.pi * x[:, 0])
    return weight, upper, lower


def _bimodal5_sample(n, rng, dim=5):
    x = rng.uniform(-1, 1, size=(n, dim))
    weight, upper, lower = _bimodal5_parts(x)
    centre = np.where(rng.uniform(size=n) < weight, upper, lower)
    return x, centre + _BI2_SD * rng.standard_normal(n)


def _bimodal5_cdf(y, x):
    weight, upper, lower = _bimodal5_parts(x)
    return weight * stats.norm.cdf(y, upper, _BI2_SD) + (1 - weight) * stats.norm.cdf(y, lower, _BI2_SD)


SCENARIOS["bimodal5d"] = Scenario("bimodal5d", 5, _bimodal5_sample, _bimodal5_cdf)
