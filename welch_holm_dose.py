#!/usr/bin/env python3
"""Two-sided Welch t tests across dose levels with Holm adjustment.

Compares two conditions at each dose level using unequal-variance t tests;
Holm correction is applied across all dose levels within each group.

Usage:
    python welch_holm_dose.py --demo
    python welch_holm_dose.py --input doses.csv --outdir results \
        --group-col group --condition-col condition --dose-col dose --value-col response
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind
from statsmodels.stats.multitest import multipletests


def run(df, group_col="group", condition_col="condition", dose_col="dose", value_col="response"):
    conds = sorted(df[condition_col].astype(str).unique())
    if len(conds) != 2:
        raise ValueError("Exactly two conditions are required")
    rows = []
    for (group, dose), sub in df.groupby([group_col, dose_col], sort=True):
        a = sub.loc[sub[condition_col].astype(str) == conds[0], value_col].to_numpy(float)
        b = sub.loc[sub[condition_col].astype(str) == conds[1], value_col].to_numpy(float)
        if len(a) < 2 or len(b) < 2:
            continue
        rows.append({"group": group, "dose": dose, "condition_1": conds[0], "condition_2": conds[1],
                     "n_1": len(a), "n_2": len(b), "mean_1": float(a.mean()), "mean_2": float(b.mean()),
                     "sd_1": float(a.std(ddof=1)), "sd_2": float(b.std(ddof=1)),
                     "p_value": float(ttest_ind(a, b, equal_var=False).pvalue)})
    res = pd.DataFrame(rows)
    if len(res):
        res["p_holm"] = np.nan
        for _, idx in res.groupby("group").groups.items():
            res.loc[idx, "p_holm"] = multipletests(res.loc[idx, "p_value"], method="holm")[1]
    return res


def demo(n_groups=2, n_doses=6, n_reps=3, seed=31):
    rng = np.random.default_rng(seed)
    rec = []
    for g in range(n_groups):
        for d in range(n_doses):
            for c, delta in enumerate([0.0, 0.6 if d > 1 else 0.0]):
                for r in range(n_reps):
                    rec.append({"group": f"Group{g+1}", "condition": f"Cond{c+1}",
                                "dose": d, "response": float(50 + delta * 10 + rng.normal(0, 3))})
    return run(pd.DataFrame(rec))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--input", help="long-format CSV")
    ap.add_argument("--group-col", default="group")
    ap.add_argument("--condition-col", default="condition")
    ap.add_argument("--dose-col", default="dose")
    ap.add_argument("--value-col", default="response")
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    res = demo() if args.demo else run(pd.read_csv(args.input), args.group_col,
                                       args.condition_col, args.dose_col, args.value_col)
    res.to_csv(out / "welch_holm_dose_results.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
