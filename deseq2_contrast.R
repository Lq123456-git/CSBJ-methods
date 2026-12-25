#!/usr/bin/env Rscript
# DESeq2 two-condition differential expression refit with VST and QC output.
# Generic method template: all file names, column names and contrast labels are
# supplied by the caller. No dataset-specific constants are embedded.
#
# Usage:
#   Rscript --vanilla deseq2_contrast.R counts.tsv samples.csv results_dir \
#       [treatment] [control] [min_row_sum] [min_count_in_n]
# Inputs:
#   counts.tsv : genes x samples integer count matrix, first column gene_id
#   samples.csv: sample_id, condition (one row per sample)
# Outputs: deseq2_results.tsv, QC.csv, VST.tsv, dds.rds, sessionInfo.txt

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3) stop(paste(
  "Usage: Rscript deseq2_contrast.R counts.tsv samples.csv results_dir",
  "[treatment] [control] [min_row_sum] [min_count_in_n]"))
counts_path <- args[1]
samples_path <- args[2]
out <- args[3]
treatment  <- if (length(args) >= 4) args[4] else NA_character_
control    <- if (length(args) >= 5) args[5] else NA_character_
min_sum    <- if (length(args) >= 6) as.numeric(args[6]) else 10
min_in_n   <- if (length(args) >= 7) as.integer(args[7]) else 3L

if (!requireNamespace("DESeq2", quietly = TRUE)) stop("Install DESeq2 (Bioconductor).")
suppressPackageStartupMessages(library(DESeq2))
dir.create(out, recursive = TRUE, showWarnings = FALSE)

x <- read.delim(counts_path, check.names = FALSE)
meta <- read.csv(samples_path, check.names = FALSE)
stopifnot("gene_id" %in% names(x), "sample_id" %in% names(meta), "condition" %in% names(meta))
stopifnot(!anyDuplicated(x$gene_id), !anyDuplicated(meta$sample_id),
          setequal(meta$sample_id, names(x)[-1]), nrow(meta) >= 4L)
mat <- as.matrix(x[, meta$sample_id, drop = FALSE])
rownames(mat) <- x$gene_id
stopifnot(is.numeric(mat), all(is.finite(mat)), all(mat >= 0), all(mat == floor(mat)),
          max(mat) < .Machine$integer.max)
storage.mode(mat) <- "integer"
conds <- unique(as.character(meta$condition))
stopifnot(length(conds) == 2L)
if (is.na(treatment)) treatment <- conds[1]
if (is.na(control)) control <- setdiff(conds, treatment)[1]
stopifnot(treatment %in% conds, control %in% conds, treatment != control)
meta$condition <- factor(as.character(meta$condition), levels = c(control, treatment))
rownames(meta) <- meta$sample_id
stopifnot(!anyNA(meta$condition), identical(rownames(meta), colnames(mat)))

keep <- rowSums(mat) >= min_sum
if (sum(keep) < 10L) keep <- rowSums(mat >= min_sum) >= min_in_n
stopifnot(sum(keep) >= 2L)
dds <- DESeqDataSetFromMatrix(mat[keep, , drop = FALSE], meta, design = ~ condition)
dds <- DESeq(dds)
res <- results(dds, contrast = c("condition", treatment, control), alpha = 0.05)
tab <- data.frame(gene_id = rownames(res), as.data.frame(res), check.names = FALSE)
write.table(tab, file.path(out, "deseq2_results.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)

qc <- data.frame(sample_id = colnames(mat), condition = meta$condition,
                 raw_library_size = colSums(mat[keep, , drop = FALSE]),
                 detected_genes = colSums(mat[keep, , drop = FALSE] > 0),
                 size_factor = sizeFactors(dds))
write.csv(qc, file.path(out, "QC.csv"), row.names = FALSE)
vs <- varianceStabilizingTransformation(dds, blind = FALSE)
write.table(data.frame(gene_id = rownames(vs), assay(vs), check.names = FALSE),
            file.path(out, "VST.tsv"), sep = "\t", quote = FALSE, row.names = FALSE)
saveRDS(dds, file.path(out, "dds.rds"))
writeLines(capture.output(sessionInfo()), file.path(out, "sessionInfo.txt"))
message("DESeq2 complete: ", sum(keep), " features retained; ", treatment, " vs ", control)
