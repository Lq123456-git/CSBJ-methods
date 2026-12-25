#!/usr/bin/env python3
"""Build a frozen binary gene-set membership matrix from a signature->gene table.

Given a list of genes of interest and a long-format table of gene sets, reports
which genes belong to each set and the overlap counts. Membership is frozen
before testing so gene-set definitions cannot be tuned to the result.

Usage:
    python gene_set_membership.py --demo
    python gene_set_membership.py --genes genes.csv --sets sets.csv --outdir results \
        --gene-col gene --set-col signature --gene-set-col gene
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def build(genes, sets, gene_col="gene", set_col="signature", gene_set_col="gene"):
    genes = pd.Series(genes).astype(str).str.strip().str.upper().dropna().unique()
    s = sets.rename(columns={set_col: "signature", gene_set_col: "gene"})
    s["gene"] = s["gene"].astype(str).str.strip().str.upper()
    sets_by_name = {k: set(v) for k, v in s.groupby("signature", sort=False)["gene"]}
    mat = pd.DataFrame(
        {name: [int(g in members) for g in genes] for name, members in sets_by_name.items()},
        index=genes,
    )
    mat.index.name = "gene"
    return mat


def demo(n_genes=120, seed=3):
    rng = np.random.default_rng(seed)
    genes = [f"G{i:04d}" for i in range(n_genes)]
    sets = pd.DataFrame({
        "signature": ["SetA"] * 20 + ["SetB"] * 25,
        "gene": genes[:20] + genes[20:45],
    })
    return build(genes, sets)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--genes", help="CSV/TSV with a gene column")
    ap.add_argument("--sets", help="CSV/TSV with signature and gene columns")
    ap.add_argument("--gene-col", default="gene")
    ap.add_argument("--set-col", default="signature")
    ap.add_argument("--gene-set-col", default="gene")
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    if args.demo:
        mat = demo()
    else:
        sep = "\t" if str(args.genes).endswith((".tsv", ".txt", ".gz")) else ","
        genes = pd.read_csv(args.genes, sep=sep)[args.gene_col]
        sets = pd.read_csv(args.sets, sep="\t" if str(args.sets).endswith((".tsv", ".txt", ".gz")) else ",")
        mat = build(genes, sets, args.gene_col, args.set_col, args.gene_set_col)
    mat.to_csv(out / "gene_set_membership.csv")
    pd.DataFrame({"signature": mat.columns, "n_genes": mat.sum().to_numpy()}).to_csv(
        out / "gene_set_sizes.csv", index=False
    )
    print(mat.sum().to_string())


if __name__ == "__main__":
    main()
