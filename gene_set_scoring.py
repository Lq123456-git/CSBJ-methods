#!/usr/bin/env python3
"""Compute per-sample gene-set scores as the mean of gene-wise z-scores.

Each gene is standardized across samples (population SD, ddof=0); the score for
a gene set is the mean z-score of its detected member genes. Genes with zero
variance are excluded from that set. Optional target gene is excluded from all
sets to prevent self-inclusion.

Usage:
    python gene_set_scoring.py --demo
    python gene_set_scoring.py --expr expr.tsv --sets sets.csv --outdir results \
        --exclude-gene TARGET --sep tab
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def score(expr, sets, exclude=None, set_col="signature", gene_col="gene"):
    """expr: genes x samples DataFrame; sets: long signature/gene DataFrame."""
    x = expr.apply(pd.to_numeric, errors="coerce")
    z = x.sub(x.mean(axis=1), axis=0).div(x.std(axis=1, ddof=0).replace(0, np.nan), axis=0)
    out = {}
    meta = []
    for name, grp in sets.groupby(set_col, sort=False):
        members = [g for g in grp[gene_col].astype(str).unique()
                   if g in z.index and g != exclude and z.loc[g].notna().any()]
        if not members:
            raise ValueError(f"No detectable genes for gene set {name!r}")
        out[name] = z.loc[members].mean(axis=0)
        meta.append({"signature": name, "n_detected_genes": len(members)})
    scores = pd.DataFrame(out)
    scores.index.name = "sample"
    return scores, pd.DataFrame(meta)


def demo(n_genes=100, n_samples=30, seed=11):
    rng = np.random.default_rng(seed)
    expr = pd.DataFrame(rng.normal(size=(n_genes, n_samples)),
                        index=[f"G{i:04d}" for i in range(n_genes)],
                        columns=[f"S{i:03d}" for i in range(n_samples)])
    sets = pd.DataFrame({"signature": ["SetA"] * 15 + ["SetB"] * 15,
                         "gene": [f"G{i:04d}" for i in range(15)] + [f"G{i:04d}" for i in range(15, 30)]})
    return score(expr, sets, exclude="G0000"), expr


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--expr", help="genes x samples matrix (TSV or CSV)")
    ap.add_argument("--sets", help="long signature/gene table (CSV or TSV)")
    ap.add_argument("--sep", choices=["tab", "csv"], default="tab")
    ap.add_argument("--set-col", default="signature")
    ap.add_argument("--gene-col", default="gene")
    ap.add_argument("--exclude-gene", default=None)
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    if args.demo:
        (scores, meta), _ = demo()
    else:
        expr = pd.read_csv(args.expr, sep="\t" if args.sep == "tab" else ",", index_col=0)
        sets = pd.read_csv(args.sets, sep="\t" if str(args.sets).endswith((".tsv", ".txt")) else ",")
        scores, meta = score(expr, sets, args.exclude_gene, args.set_col, args.gene_col)
    scores.to_csv(out / "gene_set_scores.csv")
    meta.to_csv(out / "gene_set_metadata.csv", index=False)
    print(scores.describe().T.to_string())


if __name__ == "__main__":
    main()
