"""Real data, conformalized: the cached real_data.py fits, with the test split halved into
calibration / evaluation. Interval: DCP score |F(Y) - 1/2| (CQR score for quantile boosting);
HPD: HPD-split score on 200 bins. Reported: coverage and mean size (y standardised).

Usage: uv run python src/real_conformal.py
Writes results/real/conformal.csv and slides/tables/real_conformal.tex.
"""

import numpy as np
import pandas as pd

from methods import CQR, fit_cached
from real_data import ALPHA, CDF_METHODS, LABELS, ROOT, load
from run_synthetic import dcp_threshold, hpd_bin, hpd_scores, quantile

DATASETS = ["concrete", "community", "bike", "bio"]


def q_level(scores):
    k = int(np.ceil((1 - ALPHA) * (len(scores) + 1)))
    return np.sort(scores)[min(k, len(scores)) - 1]


def split(name, seed):
    x, y = load(name)
    perm = np.random.default_rng(seed).permutation(len(y))
    n_tr, n_va = int(0.6 * len(y)), int(0.2 * len(y))
    tr, va, te = perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]
    cal, ev = te[: len(te) // 2], te[len(te) // 2:]
    mu, sd = y[tr].mean(), y[tr].std()
    return x, (y - mu) / sd, tr, va, cal, ev


def conformal_sets(model, x, ys, cal, ev):
    """Coverage and mean size of the conformalized interval (DCP) and HPD-split sets of a CDF model."""
    grid = model.y_grid
    cdf_c, cdf_e = model.cdf(x[cal]), model.cdf(x[ev])
    q = dcp_threshold(cdf_c, grid, ys[cal], ALPHA)
    lo, hi = quantile(cdf_e, grid, 0.5 - q), quantile(cdf_e, grid, 0.5 + q, strict=True)
    out = {"interval": (np.mean((ys[ev] >= lo) & (ys[ev] <= hi)), np.mean(hi - lo))}
    edges = np.linspace(grid[0], grid[-1], 201)
    H = hpd_scores(cdf_c, grid, edges)
    j, ok = hpd_bin(edges, ys[cal])
    s = np.full(len(cal), np.inf)
    s[ok] = H[np.arange(len(cal))[ok], j[ok]]
    sel = hpd_scores(cdf_e, grid, edges) <= q_level(s)
    j, ok = hpd_bin(edges, ys[ev])
    cov = np.zeros(len(ev), bool)
    cov[ok] = sel[np.arange(len(ev))[ok], j[ok]]
    out["HPD"] = (cov.mean(), np.mean(sel.sum(axis=1) * (edges[1] - edges[0])))
    return out


def run(name, seed):
    x, ys, tr, va, cal, ev = split(name, seed)
    rows = []
    for key, cls in CDF_METHODS.items():
        model = fit_cached(cls(), f"real_{name}_s{seed}_{key}", x[tr], ys[tr], x[va], ys[va])
        for kind, (c, size) in conformal_sets(model, x, ys, cal, ev).items():
            rows.append({"dataset": name, "seed": seed, "method": model.name, "set": kind,
                         "coverage": c, "size": size})
    cqr = fit_cached(CQR(ALPHA), f"real_{name}_s{seed}_cqr_a{ALPHA}", x[tr], ys[tr], x[va], ys[va])
    clo, chi = cqr.interval(x[cal])
    q = q_level(np.maximum(clo - ys[cal], ys[cal] - chi))
    lo, hi = cqr.interval(x[ev])
    lo, hi = lo - q, hi + q
    rows.append({"dataset": name, "seed": seed, "method": "CQR", "set": "interval",
                 "coverage": np.mean((ys[ev] >= lo) & (ys[ev] <= hi)), "size": np.mean(hi - lo)})
    print(name, seed, "done", flush=True)
    return rows


def latex(df):
    """Rows: methods; per dataset, mean size of the interval and HPD sets. Bold: smallest per column."""
    mean = df.groupby(["dataset", "method", "set"])[["coverage", "size"]].mean()
    labels = {k: v for k, v in LABELS.items() if k != "CQR"}
    lines = [r"\begin{tabular}{l" + "cc" * len(DATASETS) + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{d}}}" for d in DATASETS) + r" \\",
             "size & " + " & ".join(["interval", "HPD"] * len(DATASETS)) + r" \\", r"\midrule"]
    for m, label in labels.items():
        cells = []
        for d in DATASETS:
            for s in ["interval", "HPD"]:
                best = min(mean.loc[(d, k, s)]["size"] for k in labels)
                v = mean.loc[(d, m, s)]["size"]
                cells.append(rf"\textbf{{{v:.2f}}}" if v == best else f"{v:.2f}")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (ROOT / "slides" / "tables" / "real_conformal.tex").write_text("\n".join(lines) + "\n")
    print(mean.round(3).unstack("set").to_string())


if __name__ == "__main__":
    df = pd.DataFrame([r for d in DATASETS for s in range(5) for r in run(d, s)])
    df.to_csv(ROOT / "results" / "real" / "conformal.csv", index=False)
    latex(df)
