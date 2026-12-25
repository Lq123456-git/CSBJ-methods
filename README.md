# Reusable statistical method code

Author: chen yu

A compact, self-contained collection of **method templates** for transcriptomic,
dose-response and clinical-association analyses. Programs are named by method,
not by figure or table. No study data, cohort identifiers, sample counts, gene
lists, dataset accessions or figure-generation code are included. Every program
runs out of the box on synthetic data (`--demo`) and accepts user-supplied input
via documented arguments.

## Method -> program index

| Method | Program | Language / dependency |
|---|---|---|
| DESeq2 two-condition differential expression, VST and QC | `deseq2_contrast.R` | R, DESeq2 |
| Arithmetic check of Wald statistic, normal P and BH adjustment | `wald_bh_check.py` | Python, SciPy / pandas |
| Weighted preranked GSEA with same-sign size-matched gene-set nulls and BH | `preranked_gsea.py` | Python, NumPy / pandas |
| Frozen gene-set membership and overlap matrix | `gene_set_membership.py` | Python, pandas |
| Gene-set scoring by mean of gene-wise z-scores | `gene_set_scoring.py` | Python, pandas |
| Spearman correlation with percentile bootstrap CI and BH | `spearman_bootstrap.py` | Python, SciPy / statsmodels |
| Rank-residual partial Spearman, bootstrap CI and nested OLS F test | `partial_spearman_nested.py` | Python, SciPy / statsmodels |
| Four-parameter logistic IC50 fit with bootstrap CI (and optional ratio CI) | `four_pl_ic50_bootstrap.py` | Python, SciPy |
| Two-sided Welch t test across dose levels with Holm adjustment | `welch_holm_dose.py` | Python, SciPy / statsmodels |
| Exact paired Wilcoxon signed-rank test with Holm and BH adjustment | `paired_wilcoxon_holm.py` | Python, SciPy / statsmodels |
| Cox proportional-hazards models, Schoenfeld PH diagnostics and EPV check | `cox_ph_diagnostics.R` | R, survival |
| Covariate/purity-adjusted partial Spearman and nested F tests | `estimate_purity_adjustment.R` | R, base / stats |

## Quick start

```sh
python -m pip install -r requirements.txt
for f in wald_bh_check.py preranked_gsea.py gene_set_membership.py gene_set_scoring.py \
         spearman_bootstrap.py partial_spearman_nested.py four_pl_ic50_bootstrap.py \
         welch_holm_dose.py paired_wilcoxon_holm.py; do
    python "$f" --demo --outdir "demo_out/$f"
done
```

For real data, each program exposes its own `--input`/`--ranks`/`--sets`/`--data`
and column-name arguments; run `python <program>.py --help` for details. R
programs take positional arguments:

```sh
Rscript --vanilla deseq2_contrast.R counts.tsv samples.csv out_dir TREATMENT CONTROL
Rscript --vanilla cox_ph_diagnostics.R survival.csv out_dir exposure time event cov1,cov2
Rscript --vanilla estimate_purity_adjustment.R scores.csv out_dir exposure score1,score2 cov1,cov2
```

## Statistical notes

- GSEA uses weighted running enrichment with size-matched random gene sets drawn
  without replacement; nominal P is conditional on the sign of the observed ES
  with a +1 finite-sample correction, and NES is scaled by the mean |ES| of the
  same-sign null. This null ignores inter-gene correlation and is not sample-label
  permutation.
- Partial Spearman correlations rank-transform all variables before linear
  residualization; Student-t degrees of freedom are `n - k - 2` for `k` covariates.
- Nested F tests use `df1 = 1` and `df2 = n - p_full - 1`, where `p_full` is the
  number of predictors (excluding the intercept) in the full model.
- Bootstrap intervals are percentile intervals; seeds are fixed by default for
  reproducibility. Multiple testing corrections apply within each family passed
  to a single program run.
- All programs are generic methods; users must verify input assumptions,
  independent study design and clinical interpretation for their own data.

`SHA256_MANIFEST.txt` lists the SHA-256 of every file in this archive except itself.

## License

MIT License. Copyright (c) 2026 chen yu. See `LICENSE`.
