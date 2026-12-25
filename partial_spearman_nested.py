#!/usr/bin/env python3
"""Rank-residual partial Spearman correlation and nested least-squares F tests.

Partial Spearman: rank-transform x, y and each covariate, regress ranked x and
ranked y on ranked covariates by OLS, then correlate the residuals with Student-t
df = n - k - 2 (k covariates). Nested F test: compare a reduced and a full OLS
model with F(1, n - p_full - 1), where p_full is the number of predictors in the
full model (excluding the intercept). Optionally bootstraps the partial rho.

Usage:
    python partial_spearman_nested.py --demo
    python partial_spearman_nested.py --data table.csv --x-var EXPOSURE \
        --y-vars SCORE1,SCORE2 --covariates COV1,COV2 --outdir results
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, t, f
from statsmodels.stats.multitest import multipletests


def _residual(v, z):
    design = np.column_stack([np.ones(len(v))] + [np.asarray(c, float) for c in z]) if z else np.ones((len(v), 1))
    return np.asarray(v, float) - design @ np.linalg.lstsq(design, np.asarray(v, float), rcond=None)[0]


def partial_spearman(x, y, covariates=()):
    """Rank-residual partial correlation with exact t inference."""
    rx, ry = rankdata(np.asarray(x, float)), rankdata(np.asarray(y, float))
    rz = [rankdata(np.asarray(c, float)) for c in covariates]
    ex, ey = _residual(rx, rz), _residual(ry, rz)
    k = len(rz)
    df = len(rx) - k - 2
    rho = float(np.corrcoef(ex, ey)[0, 1])
    stat = rho * np.sqrt(df / max(1e-15, 1 - rho * rho))
    return rho, float(2 * t.sf(abs(stat), df)), df


def partial_bootstrap(x, y, covariates=(), n_boot=1200, seed=0):
    rho, p, df = partial_spearman(x, y, covariates)
    x, y = np.asarray(x, float), np.asarray(y, float)
    cov = [np.asarray(c, float) for c in covariates]
    rng = np.random.default_rng(seed)
    n = len(x)
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        try:
            r, _, _ = partial_spearman(x[idx], y[idx], [c[idx] for c in cov])
            if np.isfinite(r):
                draws.append(r)
        except Exception:
            pass
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return rho, p, df, float(lo), float(hi)


def nested_f_test(y, base_covs, added_covs):
    """OLS nested F test for adding one predictor to a reduced model."""
    y = np.asarray(y, float)
    b = [np.asarray(c, float) for c in base_covs]
    full = b + [np.asarray(c, float) for c in added_covs]
    r2 = lambda covs: 1 - np.sum(_residual(y, covs) ** 2) / np.sum((y - y.mean()) ** 2)
    r0, r1 = r2(b), r2(full)
    df1 = len(added_covs)
    df2 = len(y) - len(full) - 1
    stat = ((r1 - r0) / df1) / ((1 - r1) / df2)
    return {"r2_base": float(r0), "r2_full": float(r1), "delta_r2": float(r1 - r0),
            "F": float(stat), "df1": int(df1), "df2": int(df2), "p_value": float(f.sf(stat, df1, df2))}


def demo(n=80, n_boot=200, seed=13):
    rng = np.random.default_rng(seed)
    cov1, cov2 = rng.normal(size=n), rng.normal(size=n)
    exposure = 0.6 * cov1 + rng.normal(size=n)
    rows = []
    for i in range(3):
        y = (0.7 if i == 0 else 0.0) * exposure + 0.8 * cov1 + 0.4 * cov2 + rng.normal(size=n)
        rho, p, df, lo, hi = partial_bootstrap(exposure, y, [cov1, cov2], n_boot=n_boot, seed=seed + i)
        nest = nested_f_test(y, [cov1, cov2], [exposure])
        rows.append({"outcome": f"score_{i+1}", "n": n, "partial_rho": rho, "p_value": p,
                     "df": df, "ci95_low": lo, "ci95_high": hi, **nest})
    res = pd.DataFrame(rows)
    res["q_bh"] = multipletests(res["p_value"], method="fdr_bh")[1]
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--data", help="CSV/TSV table with all variables")
    ap.add_argument("--x-var", help="exposure variable column")
    ap.add_argument("--y-vars", help="comma-separated outcome columns")
    ap.add_argument("--covariates", default="", help="comma-separated adjustment columns")
    ap.add_argument("--base-covariates", default=None, help="reduced-model covariates (defaults to all)")
    ap.add_argument("--nboot", type=int, default=1200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    if args.demo:
        res = demo()
    else:
        sep = "\t" if str(args.data).endswith((".tsv", ".txt")) else ","
        df = pd.read_csv(args.data, sep=sep)
        y_vars = [v.strip() for v in args.y_vars.split(",") if v.strip()]
        covs = [v.strip() for v in args.covariates.split(",") if v.strip()]
        base = [v.strip() for v in args.base_covariates.split(",") if v.strip()] if args.base_covariates else covs
        rows = []
        for i, y in enumerate(y_vars):
            rho, p, dfree, lo, hi = partial_bootstrap(df[args.x_var], df[y], [df[c] for c in covs],
                                                      n_boot=args.nboot, seed=args.seed + i)
            rows.append({"outcome": y, "n": len(df), "partial_rho": rho, "p_value": p,
                         "df": dfree, "ci95_low": lo, "ci95_high": hi,
                         **nested_f_test(df[y], [df[c] for c in base], [df[args.x_var]])})
        res = pd.DataFrame(rows)
        res["q_bh"] = multipletests(res["p_value"], method="fdr_bh")[1]
    res.to_csv(out / "partial_spearman_nested_results.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
