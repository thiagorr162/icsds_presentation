"""Interval score (Gneiting & Raftery, 2007) of the uncalibrated 90% sets, from the cached fits.

Central interval [l, u]:  IS = (u - l) + (2/alpha) * dist(y, [l, u]).
HPD set C (union of bins): IS = |C| + (2/alpha) * dist(y, C)   (same form, |C| = total length).
Lower is better; it trades size against misses. Writes results/synthetic/interval_score_<scenario>.json
and slides/tables/compare_<scenario>.tex.

Usage: uv run python src/interval_score.py --scenarios bimodal5d tabular40d
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from methods import CQR, FSNM, QRF, FixedBins, FlexCode, fit_cached
from run_synthetic import N_CAL, N_TEST, N_TRAIN, N_VAL, hpd_scores, quantile
from synthetic import SCENARIOS

ROOT = Path(__file__).resolve().parents[1]
ALPHA = 0.1
CDF_METHODS = {"fsnm": FSNM, "qrf": QRF, "flexcode": FlexCode}
LABELS = {"FSNM": "FSNM", "QRF": "QRF", "FlexCode": "FlexCode", "CQR": "Quantile boosting"}


def interval_metrics(lo, hi, y):
    miss = np.maximum(lo - y, 0) + np.maximum(y - hi, 0)
    return {"coverage": float(np.mean(miss == 0)), "size": float(np.mean(hi - lo)),
            "score": float(np.mean(hi - lo + 2 / ALPHA * miss))}


def hpd_metrics(cdf, grid, y):
    edges = np.linspace(grid[0], grid[-1], 201)
    selected = hpd_scores(cdf, grid, edges) <= 1 - ALPHA
    lo, hi = edges[:-1][None, :], edges[1:][None, :]
    dist = np.maximum(np.maximum(lo - y[:, None], y[:, None] - hi), 0)
    dist = np.where(selected, dist, np.inf).min(axis=1)
    size = selected.sum(axis=1) * (edges[1] - edges[0])
    return {"coverage": float(np.mean(dist == 0)), "size": float(np.mean(size)),
            "score": float(np.mean(size + 2 / ALPHA * dist))}


def run(scenario_name, seeds):
    scenario = SCENARIOS[scenario_name]
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        x, y = scenario.sample(N_TRAIN, rng)
        xv, yv = scenario.sample(N_VAL, rng)
        scenario.sample(N_CAL, rng)
        xt, yt = scenario.sample(N_TEST, rng)
        for key, cls in CDF_METHODS.items():
            model = fit_cached(cls(), f"{scenario_name}_s{seed}_{key}", x, y, xv, yv)
            cdf, grid = model.cdf(xt), model.y_grid
            lo, hi = quantile(cdf, grid, ALPHA / 2), quantile(cdf, grid, 1 - ALPHA / 2)
            rows.append({"seed": seed, "method": model.name, "set": "interval", **interval_metrics(lo, hi, yt)})
            rows.append({"seed": seed, "method": model.name, "set": "HPD", **hpd_metrics(cdf, grid, yt)})
        cqr = fit_cached(CQR(ALPHA), f"{scenario_name}_s{seed}_cqr_a{ALPHA}", x, y, xv, yv)
        lo, hi = cqr.interval(xt)
        rows.append({"seed": seed, "method": "CQR", "set": "interval", **interval_metrics(lo, hi, yt)})
        print(f"{scenario_name} seed {seed} done", flush=True)
    for r in rows:
        r["scenario"] = scenario_name
    (ROOT / "results" / "synthetic" / f"interval_score_{scenario_name}.json").write_text(json.dumps(rows, indent=1))
    return pd.DataFrame(rows)


def latex(df, scenario_name):
    mean = df.groupby(["method", "set"])[["coverage", "size", "score"]].mean()
    best = {s: mean.xs(s, level="set")["score"].idxmin() for s in ["interval", "HPD"]}
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r" & \multicolumn{3}{c}{central interval} & \multicolumn{3}{c}{HPD set} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Method & coverage & size & score & coverage & size & score \\", r"\midrule"]
    for m, label in LABELS.items():
        cells = []
        for s in ["interval", "HPD"]:
            if (m, s) not in mean.index:
                cells += ["--"] * 3
                continue
            r = mean.loc[(m, s)]
            score = f"{r.score:.2f}"
            cells += [f"{r.coverage:.2f}", f"{r['size']:.2f}",
                      rf"\textbf{{{score}}}" if best[s] == m else score]
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (ROOT / "slides" / "tables" / f"compare_{scenario_name}.tex").write_text("\n".join(lines) + "\n")
    print(mean.round(3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenarios", nargs="+", default=["bimodal5d", "tabular40d"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()
    for name in args.scenarios:
        df = run(name, args.seeds)  # results only; the slide tables come from summarise_synthetic.py
