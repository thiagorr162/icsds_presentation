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


SCENARIO_LABELS = {"heteroscedastic": "heteroscedastic 1-D", "bimodal5d": "bimodal 5-D", "tabular40d": "tabular 40-D", "ring": "ring 1-D"}


MIN_COVERAGE = 0.88
LABELS = {"FSNM": "FSNM", "QRF": "QRF", "FlexCode": "FlexCode"}  # , "CQR": "Quantile boosting"


def latex_table(df):
    """Uncalibrated 90% sets read from each estimate: coverage / size, per scenario."""
    order = list(LABELS)  # fixed bins kept in results, not in the talk
    raw = df[df.calibration.isin(["raw", "raw HPD"])]
    stats = raw.groupby(["scenario", "method", "calibration"])[["coverage", "width"]].mean()
    scenarios = [s for s in SCENARIO_LABELS if s in set(df.scenario)]
    lines = [r"\begin{tabular}{l" + "cc" * len(scenarios) + "}", r"\toprule"]
    lines.append(" & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{SCENARIO_LABELS[s]}}}" for s in scenarios) + r" \\")
    lines.append("coverage / size & " + " & ".join(["interval", "HPD"] * len(scenarios)) + r" \\")
    lines.append(r"\midrule")
    best = {}  # per column: smallest set among those with coverage >= MIN_COVERAGE
    for s in scenarios:
        for cal in ["raw", "raw HPD"]:
            ok = [(stats.loc[(s, m, cal)].width, m) for m in order
                  if (s, m, cal) in stats.index and stats.loc[(s, m, cal)].coverage >= MIN_COVERAGE]
            best[(s, cal)] = min(ok)[1] if ok else None
    for m in order:
        cells = []
        for s in scenarios:
            for cal in ["raw", "raw HPD"]:
                if (s, m, cal) in stats.index:
                    r = stats.loc[(s, m, cal)]
                    txt = f"{r.coverage:.2f} / {r.width:.2f}"
                    cells.append(rf"\textbf{{{txt}}}" if best[(s, cal)] == m else txt)
                else:
                    cells.append("--")
        lines.append(f"{LABELS[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    out = ROOT / "slides" / "tables" / "synthetic.tex"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")


def latex_scenario_table(df, scenario):
    """One scenario, uncalibrated 90% sets: coverage, size and exact conditional coverage error."""
    order = list(LABELS)
    raw = df[(df.scenario == scenario) & df.calibration.isin(["raw", "raw HPD"])]
    if raw.empty:
        return
    stats = raw.groupby(["method", "calibration"])[["coverage", "width", "cond_cov_error"]].mean()
    best = {cal: min((stats.loc[(m, cal)].cond_cov_error, m) for m in order if (m, cal) in stats.index)[1]
            for cal in ["raw", "raw HPD"]}
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r" & \multicolumn{3}{c}{central interval} & \multicolumn{3}{c}{HPD set} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Method & coverage & size & cond.\ err. & coverage & size & cond.\ err. \\", r"\midrule"]
    for m in order:
        cells = []
        for cal in ["raw", "raw HPD"]:
            if (m, cal) not in stats.index:
                cells += ["--"] * 3
                continue
            r = stats.loc[(m, cal)]
            err = f"{r.cond_cov_error:.3f}"
            cells += [f"{r.coverage:.2f}", f"{r.width:.2f}", rf"\textbf{{{err}}}" if best[cal] == m else err]
        lines.append(f"{LABELS[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (ROOT / "slides" / "tables" / f"compare_{scenario}_raw.tex").write_text("\n".join(lines) + "\n")


def latex_conformal_table(df, scenario):
    """One scenario, conformalized 90% sets (DCP / CQR intervals, HPD-split): coverage, size and exact
    conditional coverage error. Bold: best mean in each block."""
    conf = df[(df.scenario == scenario) & df.calibration.isin(["conformal", "conformal HPD"])]
    stats = conf.groupby(["method", "calibration"])[["coverage", "width", "cond_cov_error"]].mean()
    # bold: the best mean in each block
    best = {}
    for cal in ["conformal", "conformal HPD"]:
        for k in ["width", "cond_cov_error"]:
            ms = [m for m in LABELS if (m, cal) in stats.index]
            top = min(ms, key=lambda m: stats.loc[(m, cal)][k])
            best[(cal, k)] = {top}
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r" & \multicolumn{3}{c}{central interval} & \multicolumn{3}{c}{HPD set} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Method & coverage & size & cond.\ err. & coverage & size & cond.\ err. \\", r"\midrule"]
    for m in LABELS:
        cells = []
        for cal in ["conformal", "conformal HPD"]:
            if (m, cal) not in stats.index:
                cells += ["--"] * 3
                continue
            r = stats.loc[(m, cal)]
            size, err = f"{r.width:.2f}", f"{r.cond_cov_error:.3f}"
            cells += [f"{r.coverage:.2f}",
                      rf"\textbf{{{size}}}" if m in best[(cal, "width")] else size,
                      rf"\textbf{{{err}}}" if m in best[(cal, "cond_cov_error")] else err]
        lines.append(f"{LABELS[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (ROOT / "slides" / "tables" / f"compare_{scenario}.tex").write_text("\n".join(lines) + "\n")


def latex_condcov_backup(df, scenarios):
    """Backup: exact conditional coverage error of the conformalized sets, all scenarios."""
    conf = df[df.scenario.isin(scenarios) & df.calibration.isin(["conformal", "conformal HPD"])]
    stats = conf.groupby(["scenario", "method", "calibration"]).cond_cov_error.mean()
    names = {"bimodal5d": "bimodal", "tabular40d": "tabular", "ring": "ring"}
    lines = [r"\begin{tabular}{l" + "cc" * len(scenarios) + "}", r"\toprule",
             " & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{names[s]}}}" for s in scenarios) + r" \\",
             "".join(rf"\cmidrule(lr){{{2 * i + 2}-{2 * i + 3}}}" for i in range(len(scenarios))),
             "Method & " + " & ".join(["interval", "HPD"] * len(scenarios)) + r" \\", r"\midrule"]
    for m in LABELS:
        cells = []
        for s in scenarios:
            for cal in ["conformal", "conformal HPD"]:
                cells.append(f"{stats[(s, m, cal)]:.3f}" if (s, m, cal) in stats.index else "--")
        lines.append(f"{LABELS[m]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (ROOT / "slides" / "tables" / "condcov_conformal.tex").write_text("\n".join(lines) + "\n")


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


def latex_fsnm_table(df, scenario, kinds=("raw", "raw HPD")):
    """FSNM only, 90% sets read from the estimated CDF (uncalibrated by default; pass
    ("conformal", "conformal HPD") for the conformalized ones): central interval vs HPD set
    (coverage, size, exact cond. err.)."""
    conf = df[(df.scenario == scenario) & (df.method == "FSNM") & df.calibration.isin(list(kinds))]
    stats = conf.groupby("calibration")[["coverage", "width", "cond_cov_error"]].mean()
    lines = [r"\begin{tabular}{lccc}", r"\toprule", r"FSNM, $90\%$ set & coverage & size & cond.\ err. \\", r"\midrule"]
    for cal, label in zip(kinds, ["central interval", "HPD set"]):
        r = stats.loc[cal]
        lines.append(f"{label} & {r.coverage:.2f} & {r.width:.2f} & {r.cond_cov_error:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (ROOT / "slides" / "tables" / f"fsnm_{scenario}.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    df = load()
    summary = table(df)
    summary.to_csv(RESULTS / "summary.csv")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary)
    plot_curves()
    latex_table(df)
    for scenario in ["bimodal5d", "tabular40d", "ring"]:
        latex_scenario_table(df, scenario)
        latex_conformal_table(df, scenario)
        latex_fsnm_table(df, scenario)
    latex_condcov_backup(df, ["bimodal5d", "tabular40d", "ring"])
    # fsnm_5d.tex (raw vs smoothed) is written by src/run_smoothed.py
