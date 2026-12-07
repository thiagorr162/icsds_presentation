"""Real-data benchmark (bike, concrete, community, bio): uncalibrated 90% sets.

Data: data/real/ (files from github.com/yromano/cqr/datasets; preprocessing as in their datasets.py).
Splits per seed: 60% train / 20% validation / 20% test; y standardised with the training mean/std.
bio is subsampled to 10,000 rows. Fitted models are cached in results/models/.

Usage: uv run python src/real_data.py --datasets concrete community bike bio --seeds 0 1 2 3 4
Writes results/real/<dataset>_s<seed>.json and slides/tables/real.tex.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from methods import CQR, FSNM, QRF, FlexCode, fit_cached
from run_synthetic import hpd_scores, quantile

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "real"
OUT = ROOT / "results" / "real"
ALPHA = 0.1
CDF_METHODS = {"fsnm": FSNM, "qrf": QRF, "flexcode": FlexCode}
LABELS = {"FSNM": "FSNM", "QRF": "QRF", "FlexCode": "FlexCode", "CQR": "Quantile boosting"}
MIN_COVERAGE = 0.88
BIO_ROWS = 10_000


def load(name):
    if name == "concrete":
        d = np.loadtxt(DATA / "Concrete_Data.csv", delimiter=",", skiprows=1)
        return d[:, :-1], d[:, -1]
    if name == "bio":
        d = pd.read_csv(DATA / "CASP.csv")
        x, y = d.iloc[:, 1:].values, d.iloc[:, 0].values
        idx = np.random.default_rng(12345).choice(len(y), BIO_ROWS, replace=False)
        return x[idx], y[idx]
    if name == "bike":
        d = pd.read_csv(DATA / "bike_train.csv")
        d = pd.concat([d, pd.get_dummies(d["season"], prefix="season"),
                       pd.get_dummies(d["weather"], prefix="weather")], axis=1)
        d = d.drop(columns=["season", "weather"])
        t = pd.DatetimeIndex(d.datetime)
        d["hour"], d["day"], d["month"], d["year"] = t.hour, t.dayofweek, t.month, t.year - 2011
        d = d.drop(columns=["datetime", "casual", "registered"])
        return d.drop(columns="count").values.astype(float), d["count"].values.astype(float)
    if name == "community":
        attrib = pd.read_csv(DATA / "communities_attributes.csv", sep=r"\s+", engine="python")
        d = pd.read_csv(DATA / "communities.data", names=attrib["attributes"])
        d = d.drop(columns=["state", "county", "community", "communityname", "fold"]).replace("?", np.nan)
        d["OtherPerCap"] = d["OtherPerCap"].astype(float).fillna(d["OtherPerCap"].astype(float).mean())
        d = d.dropna(axis=1).astype(float)
        return d.iloc[:, :100].values, d.iloc[:, 100].values
    raise ValueError(name)


def metrics_interval(lo, hi, y):
    return {"coverage": float(np.mean((y >= lo) & (y <= hi))), "size": float(np.mean(hi - lo))}


def metrics_hpd(cdf, grid, y):
    edges = np.linspace(grid[0], grid[-1], 201)
    selected = hpd_scores(cdf, grid, edges) <= 1 - ALPHA
    j = np.searchsorted(edges, y, side="right") - 1
    inside = (j >= 0) & (j < len(edges) - 1)
    covered = np.zeros(len(y), bool)
    covered[inside] = selected[np.arange(len(y))[inside], j[inside]]
    return {"coverage": float(covered.mean()), "size": float(np.mean(selected.sum(axis=1) * (edges[1] - edges[0])))}


def run(name, seed):
    path = OUT / f"{name}_s{seed}.json"
    if path.exists():
        return json.loads(path.read_text())
    x, y = load(name)
    perm = np.random.default_rng(seed).permutation(len(y))
    n_tr, n_va = int(0.6 * len(y)), int(0.2 * len(y))
    tr, va, te = perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:]
    mu, sd = y[tr].mean(), y[tr].std()
    ys = (y - mu) / sd
    rows = []
    for key, cls in CDF_METHODS.items():
        model = fit_cached(cls(), f"real_{name}_s{seed}_{key}", x[tr], ys[tr], x[va], ys[va])
        cdf, grid = model.cdf(x[te]), model.y_grid
        lo, hi = quantile(cdf, grid, ALPHA / 2), quantile(cdf, grid, 1 - ALPHA / 2)
        rows.append({"dataset": name, "seed": seed, "method": model.name, "set": "interval",
                     **metrics_interval(lo, hi, ys[te])})
        rows.append({"dataset": name, "seed": seed, "method": model.name, "set": "HPD",
                     **metrics_hpd(cdf, grid, ys[te])})
    cqr = fit_cached(CQR(ALPHA), f"real_{name}_s{seed}_cqr_a{ALPHA}", x[tr], ys[tr], x[va], ys[va])
    lo, hi = cqr.interval(x[te])
    rows.append({"dataset": name, "seed": seed, "method": "CQR", "set": "interval",
                 **metrics_interval(lo, hi, ys[te])})
    OUT.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(rows, indent=1))
    print(f"{name} seed {seed} done", flush=True)
    return rows


def latex(df, datasets):
    """Rows: methods; per dataset, coverage / size for interval and HPD. Bold: smallest set with coverage >= 0.88."""
    mean = df.groupby(["dataset", "method", "set"])[["coverage", "size"]].mean()
    lines = [r"\begin{tabular}{l" + "cc" * len(datasets) + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{d}}}" for d in datasets) + r" \\",
             "coverage / size & " + " & ".join(["interval", "HPD"] * len(datasets)) + r" \\", r"\midrule"]
    best = {}
    for d in datasets:
        for s in ["interval", "HPD"]:
            ok = [(mean.loc[(d, m, s)]["size"], m) for m in LABELS
                  if (d, m, s) in mean.index and mean.loc[(d, m, s)].coverage >= MIN_COVERAGE]
            best[(d, s)] = min(ok)[1] if ok else None
    for m, label in LABELS.items():
        cells = []
        for d in datasets:
            for s in ["interval", "HPD"]:
                if (d, m, s) not in mean.index:
                    cells.append("--")
                    continue
                r = mean.loc[(d, m, s)]
                txt = f"{r.coverage:.2f} / {r['size']:.2f}"
                cells.append(rf"\textbf{{{txt}}}" if best[(d, s)] == m else txt)
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (ROOT / "slides" / "tables" / "real.tex").write_text("\n".join(lines) + "\n")
    print(mean.round(3).unstack("set").to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["concrete", "community", "bike", "bio"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()
    rows = [r for d in args.datasets for s in args.seeds for r in run(d, s)]
    latex(pd.DataFrame(rows), args.datasets)
