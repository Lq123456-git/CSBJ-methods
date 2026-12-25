#!/usr/bin/env python3
"""Exact two-sided paired Wilcoxon signed-rank test with Holm adjustment.

Tests paired differences between two matched measurements for one or more
metrics; Holm correction is applied across the metrics within one run.

Usage:
    python paired_wilcoxon_holm.py --demo
    python paired_wilcoxon_holm.py --data pairs.csv --cols A_1,A_2,B_1,B_2 \
        --outdir results
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests


def paired_tests(pairs, metric_names=None):
    """pairs: dict[metric] -> (values_condition_1, values_condition_2)."""
    rows = []
    for i, (metric, (a, b)) in enumerate(pairs.items()):
        a, b = np.asarray(a, float), np.asarray(b, float)
        if len(a) != len(b):
            raise ValueError(f"Unequal pair counts for {metric}")
        delta = b - a
        stat, p = wilcoxon(delta, alternative="two-sided", method="exact")
        rows.append({"metric": metric, "n_pairs": int(len(delta)),
                     "n_positive": int((delta > 0).sum()), "median_difference": float(np.median(delta)),
                     "statistic": float(stat), "p_value": float(p)})
    res = pd.DataFrame(rows)
    if len(res):
        res["p_holm"] = multipletests(res["p_value"], method="holm")[1]
        res["q_bh"] = multipletests(res["p_value"], method="fdr_bh")[1]
    return res


def demo(n_pairs=7, seed=21):
    rng = np.random.default_rng(seed)
    pairs = {f"metric_{i+1}": (rng.normal(size=n_pairs), rng.normal(0.4 if i == 0 else 0, 1, n_pairs))
             for i in range(3)}
    return paired_tests(pairs)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--data", help="CSV/TSV with paired columns")
    ap.add_argument("--cols", help="comma-separated pairs as c1_1,c1_2,c2_1,c2_2")
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    if args.demo:
        res = demo()
    else:
        sep = "\t" if str(args.data).endswith((".tsv", ".txt")) else ","
        df = pd.read_csv(args.data, sep=sep)
        cols = [c.strip() for c in args.cols.split(",")]
        assert len(cols) % 2 == 0
        pairs = {f"{cols[i]}_vs_{cols[i+1]}": (df[cols[i]].to_numpy(), df[cols[i+1]].to_numpy())
                 for i in range(0, len(cols), 2)}
        res = paired_tests(pairs)
    res.to_csv(out / "paired_wilcoxon_results.csv", index=False)
    print(res.to_string(index=False))


if __name__ == "__main__":
    main()
