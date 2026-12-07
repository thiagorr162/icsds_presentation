"""Aggregate synthetic results: a table (mean ± 95% CI over seeds) and cov(x) curves."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "synthetic"
FIGURES = ROOT / "slides" / "figures"

# fixed categorical order (reference palette, light mode); colour follows the method
COLORS = {"FSNM": "#257de0", "Fixed bins": "#f47230", "QRF": "#00b894", "CQR": "#f2a600",
          "FlexCode": "#ee7fac"}
METRICS = ["coverage", "width", "cond_cov_error", "frac_undercovered", "crps"]


def load():
    rows = []
    for path in sorted(RESULTS.glob("*_s*.json")):
        rows += json.loads(path.read_text())
    return pd.DataFrame(rows)


def table(df):
    def mean_ci(values):
        values = values.dropna()
        if values.empty:
            return "–"
        half = 1.96 * values.std(ddof=1) / np.sqrt(len(values)) if len(values) > 1 else 0.0
        return f"{values.mean():.3f} ± {half:.3f}"

    out = df.groupby(["scenario", "calibration", "method"], sort=False)[METRICS].agg(mean_ci)
    out["n_seeds"] = df.groupby(["scenario", "calibration", "method"], sort=False).size()
    return out


SCENARIO_LABELS = {"heteroscedastic": "heteroscedastic", "bimodal": "bimodal 1-D", "bimodal5d": "bimodal 5-D"}


def latex_table(df):
    """Average size of the conformal sets (central interval and HPD set), per scenario."""
    order = ["FSNM", "QRF", "FlexCode", "CQR"]  # fixed bins kept in results, not in the talk
    conf = df[df.calibration.isin(["conformal", "conformal HPD"])]
    size = conf.groupby(["scenario", "method", "calibration"])["width"].mean()
    scenarios = [s for s in SCENARIO_LABELS if s in set(df.scenario)]
    lines = [r"\begin{tabular}{l" + "cc" * len(scenarios) + "}", r"\toprule"]
    lines.append(" & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{SCENARIO_LABELS[s]}}}" for s in scenarios) + r" \\")
    lines.append("Set size & " + " & ".join(["interval", "HPD"] * len(scenarios)) + r" \\")
    lines.append(r"\midrule")
    for m in order:
        cells = []
        for s in scenarios:
            for cal in ["conformal", "conformal HPD"]:
                if (s, m, cal) not in size.index:
                    cells.append("--")
                    continue
                v = size[(s, m, cal)]
                best = min(size[(s, mm, cal)] for mm in order if (s, mm, cal) in size.index)
                cells.append(rf"\textbf{{{v:.2f}}}" if np.isclose(v, best) else f"{v:.2f}")
        lines.append(f"{m} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out = ROOT / "slides" / "tables" / "synthetic.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")


def latex_fsnm_5d(df):
    """FSNM alone on the 5-D scenario: coverage, size, conditional error, CRPS."""
    sub = df[(df.scenario == "bimodal5d") & (df.method == "FSNM")]
    if sub.empty:
        return
    lines = [r"\begin{tabular}{lcccc}", r"\toprule",
             r"FSNM set & coverage & size & cond.\ error & CRPS \\", r"\midrule"]
    for cal, label in [("raw", "central interval"), ("raw HPD", "HPD set")]:
        r = sub[sub.calibration == cal][["coverage", "width", "cond_cov_error", "crps"]].mean()
        lines.append(f"{label} & {r.coverage:.3f} & {r.width:.2f} & {r.cond_cov_error:.3f} & {r.crps:.3f}" + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (ROOT / "slides" / "tables" / "fsnm_5d.tex").write_text("\n".join(lines) + "\n")


def plot_curves(alpha=0.1):
    scenarios = sorted({p.name.split("_a")[0] for p in RESULTS.glob("*_curves.npz")})
    fig, axes = plt.subplots(1, len(scenarios), figsize=(4.6 * len(scenarios), 3.2), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, scenario in zip(axes, scenarios):
        files = sorted(RESULTS.glob(f"{scenario}_a{alpha}_s*_curves.npz"))
        data = {}  # merge per-seed files (base run + extra methods)
        for f in files:
            seed = f.name.split("_s")[1].split("_")[0]
            data.setdefault(seed, {}).update({k: v for k, v in np.load(f).items()})
        data = list(data.values())
        files = data
        x = data[0]["x"]
        for method, color in COLORS.items():
            if not all(method in d for d in data):
                continue
            curves = np.stack([d[method] for d in data])
            ax.plot(x, curves.mean(axis=0), color=color, lw=2, label=method)
        ax.axhline(1 - alpha, color="#555555", lw=1, ls="--")
        ax.set_title(scenario, fontsize=11)
        ax.set_xlabel("x")
        ax.grid(alpha=0.25, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel(r"conditional coverage  $P(Y\in\hat C(x)\mid X=x)$")
    axes[0].set_ylim(0.6, 1.0)
    axes[-1].legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "synthetic_conditional_coverage.pdf")
    fig.savefig(RESULTS / "synthetic_conditional_coverage.png", dpi=150)


if __name__ == "__main__":
    df = load()
    summary = table(df)
    summary.to_csv(RESULTS / "summary.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary)
    plot_curves()
    latex_table(df)
    # fsnm_5d.tex (raw vs smoothed) is written by src/run_smoothed.py
