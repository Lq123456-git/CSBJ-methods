#!/usr/bin/env Rscript
# Purity-adjusted association analysis from a supplied stromal/immune score table.
# Generic method template: computes rank-residual partial Spearman correlations
# and nested least-squares F tests for a target variable against outcome scores,
# adjusted for purity/stromal/immune covariates supplied by the caller.
#
# Usage:
#   Rscript --vanilla estimate_purity_adjustment.R scores.csv results_dir \
#       [exposure] [outcomes_comma_separated] [covariates_comma_separated]
# Input: scores.csv with one row per sample and numeric columns for all variables
# Outputs: partial_spearman.csv, nested_models.csv, summary.csv

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) stop(paste("Usage: Rscript estimate_purity_adjustment.R scores.csv results_dir",
                                 "[exposure] [outcomes] [covariates]"))
per <- read.csv(args[1], check.names = FALSE)
out <- args[2]
exposure  <- if (length(args) >= 3) args[3] else "exposure"
outcomes  <- if (length(args) >= 4) strsplit(args[4], ",")[[1]] else
             setdiff(names(per), c("sample", exposure))
covariates <- if (length(args) >= 5) strsplit(args[5], ",")[[1]] else character(0)
dir.create(out, recursive = TRUE, showWarnings = FALSE)
stopifnot(all(c(exposure, outcomes, covariates) %in% names(per)), nrow(per) >= 6L)

pcor <- function(x, y, Z = NULL) {
  rx <- rank(x); ry <- rank(y)
  if (is.null(Z) || ncol(Z) == 0) {
    ct <- cor.test(rx, ry, method = "pearson")
    return(c(rho = unname(ct$estimate), p = ct$p.value, df = length(rx) - 2))
  }
  Z <- as.data.frame(lapply(as.data.frame(Z), rank))
  ex <- resid(lm(rx ~ ., data = Z)); ey <- resid(lm(ry ~ ., data = Z))
  k <- ncol(Z); df <- length(ex) - k - 2
  r <- unname(cor(ex, ey))
  tstat <- r * sqrt(df / max(1e-15, 1 - r^2))
  c(rho = r, p = 2 * pt(abs(tstat), df = df, lower.tail = FALSE), df = df)
}
nested_f <- function(r2a, r2b, n, p_full) {
  df2 <- n - p_full - 1
  stat <- (r2b - r2a) / ((1 - r2b) / df2)
  c(delta_R2 = r2b - r2a, F = stat, df1 = 1, df2 = df2,
    p = pf(stat, 1, df2, lower.tail = FALSE))
}

rows <- list(); nest <- list()
for (scn in outcomes) {
  f0 <- if (length(covariates)) as.formula(paste(scn, "~", paste(covariates, collapse = " + "))) else
        as.formula(paste(scn, "~ 1"))
  f1 <- as.formula(paste(scn, "~", paste(c(covariates, exposure), collapse = " + ")))
  m0 <- lm(f0, data = per); m1 <- lm(f1, data = per)
  r2a <- summary(m0)$r.squared; r2b <- summary(m1)$r.squared
  ft <- nested_f(r2a, r2b, nrow(per), length(covariates) + 1)
  nest[[length(nest) + 1]] <- data.frame(outcome = scn, r2_base = r2a, r2_full = r2b,
    t(ft), beta_exposure = unname(coef(m1)[exposure]), row.names = NULL)
  for (k in seq(0, length(covariates))) {
    Z <- if (k == 0) NULL else per[covariates[seq_len(k)]]
    r <- pcor(per[[exposure]], per[[scn]], Z)
    rows[[length(rows) + 1]] <- data.frame(outcome = scn,
      adjustment = if (k == 0) "none" else paste(covariates[seq_len(k)], collapse = "+"),
      rho = unname(r["rho"]), p_value = unname(r["p"]), df = unname(r["df"]), n = nrow(per))
  }
}
partial <- do.call(rbind, rows)
partial$q_bh <- p.adjust(partial$p_value, method = "BH")
nested <- do.call(rbind, nest)
write.csv(partial, file.path(out, "partial_spearman.csv"), row.names = FALSE)
write.csv(nested, file.path(out, "nested_models.csv"), row.names = FALSE)
message("Purity adjustment complete: ", nrow(per), " samples, ", length(outcomes), " outcomes")
