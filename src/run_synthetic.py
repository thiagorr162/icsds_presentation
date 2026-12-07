"""Synthetic UQ benchmark: raw and conformalised intervals, exact conditional coverage.

Usage: uv run python src/run_synthetic.py --seeds 0 1 2 --scenarios heteroscedastic bimodal
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from methods import CQR, FSNM, QRF, FixedBins, FlexCode, fit_cached

CDF_METHODS = {"fsnm": FSNM, "bins": FixedBins, "qrf": QRF, "flexcode": FlexCode}
from synthetic import SCENARIOS

N_TRAIN, N_VAL, N_CAL, N_TEST = 5000, 1000, 1000, 2000
X_CURVE = np.linspace(-1, 1, 201)
RESULTS = Path(__file__).resolve().parents[1] / "results" / "synthetic"


def cdf_at(cdf_rows, y_grid, y):
    """Step evaluation F_x(y): value at the last grid point <= y (0 below the grid)."""
    idx = np.searchsorted(y_grid, y, side="right") - 1
    out = np.zeros(len(y))
    ok = idx >= 0
    out[ok] = cdf_rows[np.arange(len(y))[ok], idx[ok]]
    return out


def quantile(cdf_rows, y_grid, level, strict=False):
    """inf{y in grid : F(y) >= level} (or > level when strict); grid max if none."""
    hit = cdf_rows > level if strict else cdf_rows >= level
    idx = np.where(hit.any(axis=1), hit.argmax(axis=1), len(y_grid) - 1)
    return y_grid[idx]


def crps(cdf_rows, y_grid, y):
    widths = np.diff(y_grid)
    step = (y[:, None] <= y_grid[None, :-1]).astype(float)
    return np.sum((cdf_rows[:, :-1] - step) ** 2 * widths[None, :], axis=1)


def dcp_threshold(cal_cdf, y_grid, y_cal, alpha):
    scores = np.abs(cdf_at(cal_cdf, y_grid, y_cal) - 0.5)
    k = int(np.ceil((1 - alpha) * (len(scores) + 1)))
    return np.sort(scores)[min(k, len(scores)) - 1]


def hpd_scores(cdf_rows, y_grid, edges):
    """HPD-split ingredients on regular bins: per-row bin masses and the
    'mass of bins at least as dense' H_j for every bin j."""
    idx = np.clip(np.searchsorted(y_grid, edges, side="right") - 1, 0, None)
    F = np.where(edges[None, :] >= y_grid[0], cdf_rows[:, idx], 0.0)
    F[:, -1] = np.maximum(F[:, -1], 1.0)
    mass = np.clip(np.diff(F, axis=1), 0, None)
    order = np.argsort(-mass, axis=1, kind="stable")
    sorted_cum = np.cumsum(np.take_along_axis(mass, order, axis=1), axis=1)
    H = np.empty_like(mass)
    np.put_along_axis(H, order, sorted_cum, axis=1)
    return H


def hpd_bin(edges, y):
    j = np.searchsorted(edges, y, side="right") - 1
    return j, (j >= 0) & (j < len(edges) - 1)


def hpd_summary(H_test, edges, x, y, scenario, alpha, q):
    selected = H_test <= q
    j, inside = hpd_bin(edges, y)
    covered = np.zeros(len(y), bool)
    covered[inside] = selected[np.arange(len(y))[inside], j[inside]]
    true_mass = np.diff(np.stack([scenario.cdf(np.full(len(x), e), x) for e in edges], axis=1), axis=1)
    cond = np.sum(true_mass * selected, axis=1)
    return {
        "coverage": float(covered.mean()),
        "width": float(np.mean(selected.sum(axis=1) * (edges[1] - edges[0]))),
        "cond_cov_error": float(np.mean(np.abs(cond - (1 - alpha)))),
        "frac_undercovered": float(np.mean(cond < 1 - alpha - 0.05)),
    }, cond


def summarise(lower, upper, x, y, scenario, alpha):
    cond = scenario.cdf(upper, x) - scenario.cdf(lower, x)
    return {
        "coverage": float(np.mean((y >= lower) & (y <= upper))),
        "width": float(np.mean(upper - lower)),
        "cond_cov_error": float(np.mean(np.abs(cond - (1 - alpha)))),
        "frac_undercovered": float(np.mean(cond < 1 - alpha - 0.05)),
    }


def run(scenario_name, seed, alpha, methods):
    scenario = SCENARIOS[scenario_name]
    rng = np.random.default_rng(seed)
    x, y = scenario.sample(N_TRAIN, rng)
    xv, yv = scenario.sample(N_VAL, rng)
    xc, yc = scenario.sample(N_CAL, rng)
    xt, yt = scenario.sample(N_TEST, rng)
    x_curve = np.zeros((len(X_CURVE), scenario.dim))
    x_curve[:, 0] = X_CURVE

    rows, curves = [], {}
    for m in [m for m in methods if m in CDF_METHODS]:
        start = time.time()
        method = fit_cached(CDF_METHODS[m](), f"{scenario_name}_s{seed}_{m}", x, y, xv, yv)
        fit_time = time.time() - start
        grid = method.y_grid
        cal_cdf, test_cdf, curve_cdf = method.cdf(xc), method.cdf(xt), method.cdf(x_curve)
        base = {"scenario": scenario_name, "seed": seed, "alpha": alpha, "method": method.name,
                "config": str(method.config), "fit_seconds": round(fit_time, 1),
                "crps": float(np.mean(crps(test_cdf, grid, yt)))}

        lo, hi = quantile(test_cdf, grid, alpha / 2), quantile(test_cdf, grid, 1 - alpha / 2)
        rows.append({**base, "calibration": "raw", **summarise(lo, hi, xt, yt, scenario, alpha)})

        q = dcp_threshold(cal_cdf, grid, yc, alpha)
        lo, hi = quantile(test_cdf, grid, 0.5 - q), quantile(test_cdf, grid, 0.5 + q, strict=True)
        rows.append({**base, "calibration": "conformal", **summarise(lo, hi, xt, yt, scenario, alpha)})

        clo, chi = quantile(curve_cdf, grid, 0.5 - q), quantile(curve_cdf, grid, 0.5 + q, strict=True)
        curves[method.name] = scenario.cdf(chi, x_curve) - scenario.cdf(clo, x_curve)

        # HPD-split conformal sets (Izbicki et al.): unions of high-density bins
        edges = np.linspace(grid[0], grid[-1], 201)
        H_cal = hpd_scores(cal_cdf, grid, edges)
        j, inside = hpd_bin(edges, yc)
        scores = np.full(len(yc), np.inf)
        scores[inside] = H_cal[np.arange(len(yc))[inside], j[inside]]
        k = int(np.ceil((1 - alpha) * (len(scores) + 1)))
        q_hpd = np.sort(scores)[min(k, len(scores)) - 1]
        summary, _ = hpd_summary(hpd_scores(test_cdf, grid, edges), edges, xt, yt, scenario, alpha, q_hpd)
        rows.append({**base, "calibration": "conformal HPD", **summary})
        summary, _ = hpd_summary(hpd_scores(test_cdf, grid, edges), edges, xt, yt, scenario, alpha, 1 - alpha)
        rows.append({**base, "calibration": "raw HPD", **summary})
        _, curves[method.name + " HPD"] = hpd_summary(
            hpd_scores(curve_cdf, grid, edges), edges, x_curve, np.zeros(len(x_curve)), scenario, alpha, q_hpd)
        print(f"  {scenario_name} seed={seed} {method.name}: {fit_time:.0f}s config={method.config}", flush=True)

    if "cqr" not in methods:
        return rows, curves
    start = time.time()
    cqr = fit_cached(CQR(alpha), f"{scenario_name}_s{seed}_cqr_a{alpha}", x, y, xv, yv)
    fit_time = time.time() - start
    base = {"scenario": scenario_name, "seed": seed, "alpha": alpha, "method": "CQR",
            "config": "", "fit_seconds": round(fit_time, 1), "crps": np.nan}
    lo, hi = cqr.interval(xt)
    rows.append({**base, "calibration": "raw", **summarise(lo, hi, xt, yt, scenario, alpha)})
    clo, chi = cqr.interval(xc)
    scores = np.maximum(clo - yc, yc - chi)
    k = int(np.ceil((1 - alpha) * (len(scores) + 1)))
    q = np.sort(scores)[min(k, len(scores)) - 1]
    rows.append({**base, "calibration": "conformal", **summarise(lo - q, hi + q, xt, yt, scenario, alpha)})
    vlo, vhi = cqr.interval(x_curve)
    curves["CQR"] = scenario.cdf(vhi + q, x_curve) - scenario.cdf(vlo - q, x_curve)
    print(f"  {scenario_name} seed={seed} CQR: {fit_time:.0f}s", flush=True)
    return rows, curves


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--scenarios", nargs="+", default=list(SCENARIOS))
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--methods", nargs="+", default=["fsnm", "bins", "qrf", "cqr"])
    parser.add_argument("--tag", default="", help="suffix for output files, e.g. flexcode")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    for scenario in args.scenarios:
        for seed in args.seeds:
            rows, curves = run(scenario, seed, args.alpha, args.methods)
            tag = f"{scenario}_a{args.alpha}_s{seed}" + (f"_{args.tag}" if args.tag else "")
            (RESULTS / f"{tag}.json").write_text(json.dumps(rows, indent=1))
            np.savez(RESULTS / f"{tag}_curves.npz", x=X_CURVE, **curves)


if __name__ == "__main__":
    main()
