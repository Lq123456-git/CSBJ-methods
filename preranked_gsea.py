#!/usr/bin/env python3
"""Weighted preranked gene-set enrichment analysis (GSEA).

Ranking metric: a signed statistic (e.g., Wald statistic or log2 fold change).
Null: random gene sets of the same size drawn without replacement from the ranked
universe, conditional on the sign of the observed enrichment score (same-sign null).
Multiple testing: Benjamini-Hochberg across tested gene sets.

Usage:
    python preranked_gsea.py --demo
    python preranked_gsea.py --ranks ranks.tsv --sets sets.csv --outdir results \
        --rank-col stat --gene-col gene_symbol --set-col signature --gene-set-col gene
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def bh_adjust(p):
    p = np.asarray(p, dtype=float)
    order = np.argsort(p)
    q = np.minimum.accumulate((p[order] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    out = np.empty(len(p))
    out[order] = np.minimum(q, 1.0)
    return out


def running_enrichment(stat, hits, exponent=1.0):
    """Weighted KS-like enrichment score evaluated at hit positions only."""
    n = len(stat)
    w = np.abs(stat[hits]) ** exponent
    w = w / np.sum(w)
    hit_weight = np.cumsum(w) - (np.arange(len(hits)) + 1) / (n - len(hits))
    pre = np.cumsum(w) - w - (np.arange(len(hits)) / (n - len(hits)))
    pos = hit_weight.max()
    neg = pre.min()
    return float(pos if pos >= abs(neg) else neg)


def full_running_enrichment(stat, hits, exponent=1.0):
    """Full running sum, used to locate the leading-edge subset."""
    n = len(stat)
    inc = np.full(n, -1.0 / (n - len(hits)))
    inc[hits] = np.abs(stat[hits]) ** exponent
    inc[hits] /= np.sum(inc[hits])
    return np.cumsum(inc)


def run_gsea(ranks, sets, n_perm=10000, exponent=1.0, seed=0, min_overlap=5):
    """ranks: DataFrame with gene and stat columns; sets: DataFrame with signature and gene columns."""
    d = ranks.dropna(subset=["gene", "stat"])
    d["gene"] = d["gene"].astype(str).str.strip().str.upper()
    d = d[d["gene"].isin(["", "NAN"]) == False]
    if "rank_metric" in d.columns:
        d = d.sort_values(["rank_metric", "gene"], ascending=[False, True], kind="stable")
    d = d.drop_duplicates("gene", keep="first").sort_values(
        ["stat", "gene"], ascending=[False, True], kind="stable"
    )
    stat = d["stat"].to_numpy(float)
    genes = d["gene"].to_numpy()
    rng = np.random.default_rng(seed)
    rows = []
    for j, (name, grp) in enumerate(sets.groupby("signature", sort=False)):
        members = set(grp["gene"].astype(str).str.strip().str.upper())
        hits = np.flatnonzero(np.isin(genes, list(members)))
        m = len(hits)
        rec = {
            "signature": name, "n_ranked": len(stat), "genes_defined": len(members),
            "n_overlap": m, "n_permutations": n_perm, "exponent": exponent,
        }
        if m < min_overlap or m >= len(stat) or np.abs(stat[hits]).sum() == 0:
            rec.update(es=np.nan, nes=np.nan, p_nominal=np.nan, status="insufficient_overlap")
            rows.append(rec)
            continue
        es = running_enrichment(stat, hits, exponent)
        null = []
        for start in range(0, n_perm, 500):
            batch = min(500, n_perm - start)
            draws = np.stack([rng.choice(len(stat), size=m, replace=False) for _ in range(batch)])
            null.append(np.array([running_enrichment(stat, h, exponent) for h in draws]))
        null = np.concatenate(null)
        same = null[null >= 0] if es >= 0 else null[null < 0]
        p = (1 + np.sum(same >= es if es >= 0 else same <= es)) / (1 + len(same))
        nes = es / np.abs(same).mean()
        cs = full_running_enrichment(stat, hits, exponent)
        peak = int(np.argmax(cs) if es >= 0 else np.argmin(cs))
        edge = hits[hits <= peak] if es >= 0 else hits[hits >= peak]
        rec.update(
            es=es, nes=nes, p_nominal=p, same_sign_null_n=len(same),
            mc_standard_error=float(np.sqrt(p * (1 - p) / (1 + len(same)))),
            leading_edge=";".join(genes[edge]), status="tested",
        )
        rows.append(rec)
    res = pd.DataFrame(rows)
    res["q_bh"] = bh_adjust(res["p_nominal"].fillna(1.0))
    return res, d


def demo(n_genes=400, n_perm=300, seed=1):
    rng = np.random.default_rng(seed)
    genes = np.array([f"G{i:04d}" for i in range(n_genes)])
    stat = rng.normal(size=n_genes)
    stat[:40] += 1.6  # enrich the first set
    ranks = pd.DataFrame({"gene": genes, "stat": stat})
    sets = pd.DataFrame({
        "signature": ["SetA"] * 40 + ["SetB"] * 40,
        "gene": np.concatenate([genes[:40], rng.choice(genes, 40, replace=False)]),
    })
    return run_gsea(ranks, sets, n_perm=n_perm, seed=seed)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demo", action="store_true", help="run on synthetic data")
    ap.add_argument("--ranks", help="TSV with gene and signed statistic columns")
    ap.add_argument("--sets", help="CSV with signature and gene columns")
    ap.add_argument("--rank-col", default="stat")
    ap.add_argument("--gene-col", default="gene")
    ap.add_argument("--set-col", default="signature")
    ap.add_argument("--gene-set-col", default="gene")
    ap.add_argument("--n-perm", type=int, default=10000)
    ap.add_argument("--outdir", default="results")
    args = ap.parse_args()
    out = Path(args.outdir)
    out.mkdir(parents=True, exist_ok=True)
    if args.demo:
        res, ranks = demo()
        src = "synthetic"
    else:
        ranks = pd.read_csv(args.ranks, sep="\t").rename(columns={args.gene_col: "gene", args.rank_col: "stat"})
        sets = pd.read_csv(args.sets).rename(columns={args.set_col: "signature", args.gene_set_col: "gene"})
        res, ranks = run_gsea(ranks, sets, n_perm=args.n_perm)
        src = args.ranks
    res.to_csv(out / "gsea_results.csv", index=False)
    ranks.to_csv(out / "ranked_genes.csv", index=False)
    (out / "method.json").write_text(json.dumps({
        "method": "weighted preranked GSEA with same-sign size-matched gene-set nulls",
        "adjustment": "BH across tested gene sets",
        "input": src, "n_permutations": args.n_perm,
        "limitation": "size-matched null ignores inter-gene correlation; not sample-label permutation",
    }, indent=2))
    print(res[["signature", "n_overlap", "es", "nes", "p_nominal", "q_bh"]].to_string(index=False))


if __name__ == "__main__":
    main()
