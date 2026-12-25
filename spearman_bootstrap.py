#!/usr/bin/env python3
"""Spearman correlation with percentile bootstrap confidence intervals and BH adjustment.

Supports many (x, y) pairs evaluated on the same sample axis. Bootstrap resamples
samples with replacement independently for each pair; BH is applied across the
family of tests supplied in one run.

Usage:
    python spearman_bootstrap.py --demo
    python spearman_bootstrap.py --x x_matrix.tsv --y y_matrix.tsv --outdir results \
        --nboot 2000 --seed 0
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests


def bh(p):
    return multipletests(np.asarray(p, float), method="fdr_bh")[1]


def correlate(x, y, n_boot=2000, seed=0, alpha=0.05):
    """x, y: 1-D arrays of equal length; returns rho, p, CI low, CI high."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    n = len(x)
    if n < 4:
        raise ValueError("At least four complete observations are required")
    rho, p = spearmanr(x, y)
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        r = spearmanr(x[idx], y[idx]).statistic
        if np.isfinite(r):
            draws.append(r)
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2])
    return float(rho), float(p), float(lo), float(hi)


def run_pairs(pairs, n_boot=2000, seed=0):
    """pairs: list of (label, x, y)."""
    rows = []
    for i, (label, x, y) in enumerate(pairs):
        rho, p, lo, hi = correlate(x, y, n_boot=n_boot, seed=seed + i)
        rows.append({"pair": label, "n": int(len(np.asarray(x))), "spearman_rho": rho,
                     "p_value": p, "ci95_low": lo, "ci95_high": hi})
    df = pd.DataFrame(rows)
    if len(df):
        df["q_bh"] = bh(df["p_value"])
    return df


def demo(n=60, n_pairs=6, n_boot=300, seed=5):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    pairs = []
    for i in range(n_pairs):
        beta = 0.5 if i < 2 else 0.0
        y = beta * x + rng.normal(size=n)
        pairs.append((f"pair_{i+1}", x, y))
    return run_pairs(pairs, n_boot=n_boot, seed=seed)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--x", help="TSV with samples in columns (one or more x rows)")
    ap.add_argument("--y", help="TSV with samples in columns (one or more y rows)")
    ap.add_argument("--nboot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    if args.demo:
        res = demo()
    else:
        dx = pd.read_csv(args.x, sep="\t", index_col=0)
        dy = pd.read_csv(args.y, sep="\t", index_col=0)
        pairs = [(f"{a} vs {b}", dx.loc[a].to_numpy(), dy.loc[b].to_numpy())
                 for a in dx.index for b in dy.index]
        res = run_pairs(pairs, n_boot=args.nboot, seed=args.seed)
    res.to_csv(out / "spearman_bootstrap_results.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
