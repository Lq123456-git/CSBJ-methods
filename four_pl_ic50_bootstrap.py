#!/usr/bin/env python3
"""Four-parameter logistic (4PL) dose-response IC50 with bootstrap confidence intervals.

y = bottom + (top - bottom) / (1 + (x / IC50)^hill)
In each bootstrap draw, replicate observations are resampled independently within
each (group, condition, dose) cell, and one 4PL curve is refitted per
(group, condition). Percentile 95% CIs are taken from the IC50 draws. Optional
IC50 ratio between two conditions is computed from paired bootstrap draws.

Usage:
    python four_pl_ic50_bootstrap.py --demo
    python four_pl_ic50_bootstrap.py --input doses.csv --outdir results \
        --group-col group --condition-col condition --dose-col dose --value-col response \
        --nboot 2000 --seed 0
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

BOUNDS = ((0.0, 0.0, 1e-6, 0.1), (100.0, 100.0, 1e6, 20.0))


def four_pl(x, bottom, top, ic50, hill):
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        return bottom + (top - bottom) / (1.0 + (x / ic50) ** hill)


def fit_4pl(x, y, bounds=BOUNDS):
    lo, hi = bounds
    x, y = np.asarray(x, float), np.asarray(y, float)
    p0 = [np.clip(min(y), lo[0], hi[0]), np.clip(max(y), lo[1], hi[1]),
          np.clip(np.median(x[x > 0]) if np.any(x > 0) else (lo[2] + hi[2]) / 2, lo[2], hi[2]),
          np.clip(1.5, lo[3], hi[3])]
    popt, _ = curve_fit(four_pl, x, y, p0=p0, maxfev=200000, bounds=bounds)
    pred = four_pl(x, *popt)
    r2 = 1 - np.sum((y - pred) ** 2) / max(1e-15, np.sum((y - y.mean()) ** 2))
    return popt, float(r2)


def _flatten(cells, keys):
    doses = np.array([d for k in keys for d in [float(k[2])] * len(cells[k])], float)
    vals = np.array([v for k in keys for v in cells[k]], float)
    return doses, vals


def analyze(cells, n_boot=2000, seed=0, bounds=BOUNDS):
    """cells: dict[(group, condition, dose)] -> 1-D array of replicate responses."""
    groups = sorted({k[0] for k in cells})
    conds = sorted({k[1] for k in cells})
    keys_by_gc = {(g, c): sorted(k for k in cells if k[0] == g and k[1] == c)
                  for g in groups for c in conds}
    keys_by_gc = {k: v for k, v in keys_by_gc.items() if v}
    fits = {}
    for gc, keys in keys_by_gc.items():
        doses, vals = _flatten(cells, keys)
        fits[gc] = fit_4pl(doses, vals, bounds)

    rng = np.random.default_rng(seed)
    boot = {gc: [] for gc in keys_by_gc}
    for _ in range(n_boot):
        for gc, keys in keys_by_gc.items():
            sampled = {}
            for k in keys:
                vals = np.asarray(cells[k], float)
                sampled[k] = rng.choice(vals, size=len(vals), replace=True)
            doses, vals = _flatten(sampled, keys)
            try:
                popt, _ = fit_4pl(doses, vals, bounds)
                boot[gc].append(popt[2])
            except Exception:
                pass

    rows = []
    for gc, keys in keys_by_gc.items():
        popt, r2 = fits[gc]
        draws = np.asarray(boot[gc], float)
        rows.append({"group": gc[0], "condition": gc[1], "bottom": float(popt[0]),
                     "top": float(popt[1]), "ic50": float(popt[2]), "hill": float(popt[3]),
                     "r2": r2, "ci95_low": float(np.percentile(draws, 2.5)),
                     "ci95_high": float(np.percentile(draws, 97.5)), "n_boot": int(len(draws))})
    res = pd.DataFrame(rows)
    if len(conds) == 2:
        ratios = []
        for g in groups:
            a, b = (g, conds[0]), (g, conds[1])
            if a in boot and b in boot:
                da, db = np.asarray(boot[a], float), np.asarray(boot[b], float)
                n = min(len(da), len(db))
                rr = da[:n] / db[:n]
                ratios.append({"group": g, "numerator_condition": conds[0],
                               "denominator_condition": conds[1],
                               "ratio": fits[a][0][2] / fits[b][0][2],
                               "ci95_low": float(np.percentile(rr, 2.5)),
                               "ci95_high": float(np.percentile(rr, 97.5)), "n_boot": int(n)})
        return res, pd.DataFrame(ratios)
    return res, pd.DataFrame()


def demo(n_groups=2, n_doses=8, n_reps=3, n_boot=150, seed=17):
    rng = np.random.default_rng(seed)
    doses = np.linspace(0, 50, n_doses)
    records = []
    for g in range(n_groups):
        for c, shift in enumerate([1.0, 2.0]):
            ic50 = 10.0 * shift
            for d in doses:
                mu = 100.0 / (1.0 + (d / ic50) ** 1.4)
                for r in range(n_reps):
                    records.append({"group": f"Group{g+1}", "condition": f"Cond{c+1}",
                                    "dose": d, "replicate": r + 1,
                                    "response": float(np.clip(mu + rng.normal(0, 2), 0, 100))})
    df = pd.DataFrame(records)
    cells = {k: grp["response"].to_numpy(float) for k, grp in
             df.groupby(["group", "condition", "dose"])}
    res, ratios = analyze(cells, n_boot=n_boot, seed=seed)
    return res, ratios, df


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--input", help="long-format CSV with group, condition, dose and replicate responses")
    ap.add_argument("--group-col", default="group")
    ap.add_argument("--condition-col", default="condition")
    ap.add_argument("--dose-col", default="dose")
    ap.add_argument("--value-col", default="response")
    ap.add_argument("--nboot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    if args.demo:
        res, ratios, _ = demo()
    else:
        df = pd.read_csv(args.input)
        cells = {}
        for (g, c, d), grp in df.groupby([args.group_col, args.condition_col, args.dose_col]):
            cells[(str(g), str(c), float(d))] = grp[args.value_col].to_numpy(float)
        res, ratios = analyze(cells, n_boot=args.nboot, seed=args.seed)
    res.to_csv(out / "ic50_4pl_bootstrap.csv", index=False)
    if not ratios.empty:
        ratios.to_csv(out / "ic50_ratio_bootstrap.csv", index=False)
    print(res.to_string(index=False))
    if not ratios.empty:
        print(ratios.to_string(index=False))


if __name__ == "__main__":
    main()
