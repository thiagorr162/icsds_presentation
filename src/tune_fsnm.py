"""Quick FSNM hyperparameter study on seed 0 of each synthetic scenario.

Metrics per config: validation loss, test CRPS, and the exact conditional coverage error of the
uncalibrated 90% central interval and HPD set. Saved to results/tuning/fsnm_tuning.csv.
Usage: uv run python src/tune_fsnm.py
"""

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from fsnm import empirical_loss
from methods import FSNM
from run_synthetic import (N_CAL, N_TEST, N_TRAIN, N_VAL, crps, hpd_scores, hpd_summary, quantile,
                           summarise)
from synthetic import SCENARIOS

OUT = Path(__file__).resolve().parents[1] / "results" / "tuning"
ALPHA = 0.1
TREE = {}
CONFIGS = {  # name: (rank, depth, leaf, step, fit_kwargs)
    "tree r20 d3 l100 s0.1 (current)": (20, 3, 100, 0.1, TREE),
    "tree r10 d3 l100 s0.1": (10, 3, 100, 0.1, TREE),
    "tree r5 d3 l100 s0.1": (5, 3, 100, 0.1, TREE),
    "tree r10 d3 l200 s0.05": (10, 3, 200, 0.05, TREE),
    "tree r10 d5 l200 s0.05": (10, 5, 200, 0.05, TREE),
    "tree r10 d3 l50 s0.05": (10, 3, 50, 0.05, TREE),
}


def evaluate(scenario_name, name, spec, seed):
    path = OUT / f"{scenario_name}_s{seed}_{re.sub(r'[^A-Za-z0-9.]+', '_', name)}.json"
    if path.exists():  # each fit is saved as soon as it ends; rerunning only fills the gaps
        return json.loads(path.read_text())
    rank, depth, leaf, step, kwargs = spec
    scenario = SCENARIOS[scenario_name]
    rng = np.random.default_rng(seed)
    x, y = scenario.sample(N_TRAIN, rng)
    xv, yv = scenario.sample(N_VAL, rng)
    scenario.sample(N_CAL, rng)
    xt, yt = scenario.sample(N_TEST, rng)
    start = time.time()
    model = FSNM(ranks=(rank,), depths=(depth,), leaves=(leaf,), step_size=step, max_iter=300,
                 patience=20, n_jobs=1, fit_kwargs=kwargs).fit(x, y, xv, yv)
    seconds = time.time() - start
    grid, cdf = model.y_grid, model.cdf(xt)
    edges = np.linspace(grid[0], grid[-1], 201)
    interval = summarise(quantile(cdf, grid, ALPHA / 2), quantile(cdf, grid, 1 - ALPHA / 2), xt, yt, scenario, ALPHA)
    hpd, _ = hpd_summary(hpd_scores(cdf, grid, edges), edges, xt, yt, scenario, ALPHA, 1 - ALPHA)
    row = {"scenario": scenario_name, "config": name, "seed": seed, "seconds": round(seconds, 1),
            "best_iteration": model.history["best_iteration"],
            "val_loss": empirical_loss(model.phi.predict(xv) * model.sv, model.psi.predict(yv[:, None])),
            "crps": float(np.mean(crps(cdf, grid, yt))),
            "interval_cov": interval["coverage"], "interval_cond_err": interval["cond_cov_error"],
            "hpd_cov": hpd["coverage"], "hpd_size": hpd["width"], "hpd_cond_err": hpd["cond_cov_error"]}
    row = {k: (float(v) if isinstance(v, (np.floating, np.integer)) else v) for k, v in row.items()}
    path.write_text(json.dumps(row))
    return row


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    jobs = [(s, n, c, seed) for seed in [0] for s in ["heteroscedastic", "bimodal", "bimodal5d"]
            for n, c in CONFIGS.items()]
    rows = Parallel(n_jobs=8, verbose=5)(delayed(evaluate)(*job) for job in jobs)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "fsnm_tuning.csv", index=False)
    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.precision", 3):
        mean = df.drop(columns="seed").groupby(["scenario", "config"], sort=False).mean()
        mean.to_csv(OUT / "fsnm_tuning_mean.csv")
        for s, part in mean.groupby(level=0, sort=False):
            print(part.droplevel(0).sort_values("val_loss").to_string())
