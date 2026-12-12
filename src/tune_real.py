"""Quick FSNM tuning on the small real datasets (seed 0): smaller leaves than the default config.
Reports the conformalized interval / HPD sizes (see real_conformal.py) next to QRF's.

Usage: uv run python src/tune_real.py
Fits cached in results/models/real_<dataset>_s0_fsnm_<tag>.joblib.
"""

from methods import FSNM, fit_cached
from real_conformal import conformal_sets, split

VARIANTS = {"default": None,
            "l20": dict(ranks=(20,), depths=(3, 5), leaves=(20,)),
            "l50": dict(ranks=(20,), depths=(3, 5), leaves=(50,)),
            "l20r10": dict(ranks=(10,), depths=(2, 3), leaves=(20,))}

if __name__ == "__main__":
    for name in ["concrete", "community"]:
        x, ys, tr, va, cal, ev = split(name, 0)
        qrf = fit_cached(None, f"real_{name}_s0_qrf", None, None, None, None)
        print(name, "QRF", {k: (round(c, 3), round(s, 2)) for k, (c, s) in conformal_sets(qrf, x, ys, cal, ev).items()})
        for tag, kw in VARIANTS.items():
            key = f"real_{name}_s0_fsnm" + ("" if kw is None else f"_{tag}")
            model = fit_cached(None if kw is None else FSNM(**kw), key, x[tr], ys[tr], x[va], ys[va])
            res = conformal_sets(model, x, ys, cal, ev)
            print(name, tag, model.config, {k: (round(c, 3), round(s, 2)) for k, (c, s) in res.items()}, flush=True)
