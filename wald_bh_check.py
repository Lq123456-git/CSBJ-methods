#!/usr/bin/env python3
"""Independent arithmetic check of a stored differential-expression result table.

Checks that Wald statistic = log2FC / lfcSE, two-sided normal P = 2*Phi(-|stat|),
and BH-adjusted P matches the stored q-values. This is an arithmetic verification,
not a model refit. Column names are configurable so any DESeq2-style table can be used.

Usage:
    python wald_bh_check.py --demo
    python wald_bh_check.py --input results.tsv --outdir checks --gene-col gene_id
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm


def bh_adjust(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    q = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    out = np.empty(len(p))
    out[order] = np.minimum(q, 1.0)
    return out


def check(df, lfc="log2FoldChange", se="lfcSE", stat="stat", pval="pvalue", padj="padj"):
    wald = df[lfc].to_numpy(float) / df[se].to_numpy(float)
    valid = np.isfinite(wald) & np.isfinite(df[stat].to_numpy(float))
    p = 2 * norm.sf(np.abs(df[stat].to_numpy(float)))
    p_valid = df[pval].notna().to_numpy() & np.isfinite(df[stat].to_numpy(float))
    q_valid = df[padj].notna().to_numpy()
    p_for_bh = df[pval].to_numpy(float).copy()
    missing = np.isnan(p_for_bh) & q_valid
    if missing.any():
        p_for_bh[missing] = p[missing]
    q_bh = bh_adjust(p_for_bh[q_valid])
    summary = {
        "n_features": int(len(df)),
        "finite_wald_compared": int(valid.sum()),
        "max_abs_wald_difference": float(np.max(np.abs(wald[valid] - df[stat].to_numpy(float)[valid]))) if valid.any() else np.nan,
        "raw_p_compared": int(p_valid.sum()),
        "max_abs_p_difference": float(np.max(np.abs(p[p_valid] - df[pval].to_numpy(float)[p_valid]))) if p_valid.any() else np.nan,
        "bh_family": int(q_valid.sum()),
        "missing_raw_p_reconstructed_for_check_only": int(missing.sum()),
        "max_abs_bh_difference": float(np.max(np.abs(q_bh - df[padj].to_numpy(float)[q_valid]))) if q_valid.any() else np.nan,
        "n_fdr05": int((df[padj] < 0.05).sum()),
    }
    np.testing.assert_allclose(wald[valid], df[stat].to_numpy(float)[valid], rtol=1e-9, atol=1e-11)
    np.testing.assert_allclose(p[p_valid], df[pval].to_numpy(float)[p_valid], rtol=1e-7, atol=1e-11)
    np.testing.assert_allclose(q_bh, df[padj].to_numpy(float)[q_valid], rtol=1e-7, atol=1e-11)
    return summary


def demo(n=200, seed=7):
    rng = np.random.default_rng(seed)
    lfc = rng.normal(0, 0.8, n)
    se = rng.uniform(0.2, 0.6, n)
    stat = lfc / se
    p = 2 * norm.sf(np.abs(stat))
    padj = bh_adjust(p)
    df = pd.DataFrame({"gene_id": [f"G{i:04d}" for i in range(n)],
                       "log2FoldChange": lfc, "lfcSE": se, "stat": stat,
                       "pvalue": p, "padj": padj})
    return check(df), df


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--input", help="TSV with DESeq2-style result columns")
    ap.add_argument("--outdir", default="results")
    ap.add_argument("--lfc-col", default="log2FoldChange")
    ap.add_argument("--se-col", default="lfcSE")
    ap.add_argument("--stat-col", default="stat")
    ap.add_argument("--p-col", default="pvalue")
    ap.add_argument("--q-col", default="padj")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    if args.demo:
        summary, _ = demo()
    else:
        df = pd.read_csv(args.input, sep="\t")
        summary = check(df, args.lfc_col, args.se_col, args.stat_col, args.p_col, args.q_col)
    (out / "wald_bh_check.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
