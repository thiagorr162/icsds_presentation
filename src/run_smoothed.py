"""FSNM with and without kernel smoothing, uncalibrated 90% sets, on the cached benchmark fits.

Usage: uv run python src/run_smoothed.py --scenario bimodal5d --seeds 0 1 2 3 4
Writes results/synthetic/smoothed_<scenario>.json and slides/tables/fsnm_5d.tex.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from methods import FSNM, fit_cached
from run_synthetic import (N_CAL, N_TEST, N_TRAIN, N_VAL, crps, hpd_scores, hpd_summary, quantile,
                           summarise)
from smoothing import SmoothedFSNM
from synthetic import SCENARIOS

ROOT = Path(__file__).resolve().parents[1]
ALPHA = 0.1


def evaluate(model, xt, yt, scenario):
    grid, cdf = model.y_grid, model.cdf(xt)
    edges = np.linspace(grid[0], grid[-1], 201)
    interval = summarise(quantile(cdf, grid, ALPHA / 2), quantile(cdf, grid, 1 - ALPHA / 2), xt, yt, scenario, ALPHA)
    hpd, _ = hpd_summary(hpd_scores(cdf, grid, edges), edges, xt, yt, scenario, ALPHA, 1 - ALPHA)
    return interval, hpd, float(np.mean(crps(cdf, grid, yt)))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", default="bimodal5d")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()
    scenario = SCENARIOS[args.scenario]
    rows = []
    for seed in args.seeds:
        rng = np.random.default_rng(seed)
        x, y = scenario.sample(N_TRAIN, rng)
        xv, yv = scenario.sample(N_VAL, rng)
        scenario.sample(N_CAL, rng)
        xt, yt = scenario.sample(N_TEST, rng)
        fsnm = fit_cached(FSNM(), f"{args.scenario}_s{seed}_fsnm", x, y, xv, yv)
        smooth = SmoothedFSNM(fsnm).tune(xv, yv)
        for label, model in [("raw", fsnm), ("smoothed", smooth)]:
            interval, hpd, score = evaluate(model, xt, yt, scenario)
            for set_name, summary in [("central interval", interval), ("HPD set", hpd)]:
                rows.append({"scenario": args.scenario, "seed": seed, "version": label, "set": set_name,
                             "crps": score, "bandwidth": getattr(model, "h", None), **summary})
        print(f"seed {seed}: h = {smooth.h:.3f}", flush=True)
    out = ROOT / "results" / "synthetic" / f"smoothed_{args.scenario}.json"
    out.write_text(json.dumps(rows, indent=1))

    # LaTeX table: mean over seeds
    import pandas as pd
    df = pd.DataFrame(rows)
    mean = df.groupby(["set", "version"], sort=False)[["coverage", "width", "cond_cov_error", "crps"]].mean()
    print(mean)
    lines = [r"\begin{tabular}{llcccc}", r"\toprule",
             r"FSNM set & & coverage & size & cond.\ error & CRPS \\", r"\midrule"]
    for set_name in ["central interval", "HPD set"]:
        for version in ["raw", "smoothed"]:
            r = mean.loc[(set_name, version)]
            first = set_name if version == "raw" else ""
            lines.append(f"{first} & {version} & {r.coverage:.3f} & {r.width:.2f} & {r.cond_cov_error:.3f} & {r.crps:.3f}" + r" \\")
        if set_name == "central interval":
            lines.append(r"\midrule")
    lines += [r"\bottomrule", r"\end{tabular}"]
    tables = ROOT / "slides" / "tables"
    (tables / "fsnm_5d_smoothed.tex").write_text("\n".join(lines) + "\n")
    raw = [r"\begin{tabular}{lccc}", r"\toprule",
           r"FSNM $90\%$ set & coverage & size & cond.\ error \\", r"\midrule"]
    for set_name in ["central interval", "HPD set"]:
        r = mean.loc[(set_name, "raw")]
        raw.append(f"{set_name} & {r.coverage:.3f} & {r.width:.2f} & {r.cond_cov_error:.3f}" + r" \\")
    raw += [r"\bottomrule", r"\end{tabular}"]
    (tables / "fsnm_5d.tex").write_text("\n".join(raw) + "\n")


if __name__ == "__main__":
    main()
