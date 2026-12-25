#!/usr/bin/env Rscript
# Cox proportional-hazards models, Schoenfeld PH diagnostics and events-per-
# parameter (EPV) checks. Generic method template: column names and covariate
# sets are supplied by the caller; no dataset-specific constants are embedded.
#
# Usage:
#   Rscript --vanilla cox_ph_diagnostics.R survival.csv results_dir \
#       [exposure] [time_col] [event_col] [covariates_comma_separated]
# Input: survival.csv with sample_id, time, event, exposure and optional covariates
# Outputs: Cox_models.csv, cox_zph_KM_tests.csv, EPV.csv, sessionInfo.txt

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) stop(paste("Usage: Rscript cox_ph_diagnostics.R survival.csv results_dir",
                                 "[exposure] [time_col] [event_col] [covariates]"))
d <- read.csv(args[1], check.names = FALSE)
out <- args[2]
exposure <- if (length(args) >= 3) args[3] else "exposure"
time_col <- if (length(args) >= 4) args[4] else "time"
event_col <- if (length(args) >= 5) args[5] else "event"
covs <- if (length(args) >= 6) strsplit(args[6], ",")[[1]] else character(0)
dir.create(out, recursive = TRUE, showWarnings = FALSE)
if (!requireNamespace("survival", quietly = TRUE)) stop("Install the survival package.")
suppressPackageStartupMessages(library(survival))
stopifnot(all(c(exposure, time_col, event_col, covs) %in% names(d)),
          all(is.finite(d[[time_col]])), all(d[[time_col]] > 0),
          all(d[[event_col]] %in% c(0, 1)), sum(d[[event_col]]) >= 5L)

.formula <- function(add) as.formula(paste("Surv(", time_col, ",", event_col, ") ~",
                                            paste(c(exposure, add), collapse = " + ")))
# Hierarchical adjustment sets: unadjusted, then each cumulative covariate block.
sets <- list(unadjusted = character(0))
for (i in seq_along(covs)) sets[[paste0("adjusted_", i)]] <- covs[seq_len(i)]
coefs <- list(); ph <- list(); epv <- list()
for (nm in names(sets)) {
  fit <- coxph(.formula(sets[[nm]]), data = d, ties = "breslow", x = TRUE, y = TRUE, model = TRUE)
  z <- cox.zph(fit, transform = "km", terms = TRUE, global = TRUE)
  tab <- as.data.frame(z$table); tab$term <- rownames(tab); tab$model <- nm
  ph[[nm]] <- tab
  ss <- summary(fit)
  coefs[[nm]] <- data.frame(model = nm, term = rownames(ss$coefficients),
    n = fit$n, events = fit$nevent, HR = ss$conf.int[, "exp(coef)"],
    CI_lower = ss$conf.int[, "lower .95"], CI_upper = ss$conf.int[, "upper .95"],
    P = ss$coefficients[, "Pr(>|z|)"])
  p <- length(coef(fit))
  epv[[nm]] <- data.frame(model = nm, events = fit$nevent, parameters = p,
                          EPV = fit$nevent / p)
}
write.csv(do.call(rbind, coefs), file.path(out, "Cox_models.csv"), row.names = FALSE)
write.csv(do.call(rbind, ph), file.path(out, "cox_zph_KM_tests.csv"), row.names = FALSE)
write.csv(do.call(rbind, epv), file.path(out, "EPV.csv"), row.names = FALSE)
writeLines(capture.output(sessionInfo()), file.path(out, "sessionInfo.txt"))
message("Cox diagnostics complete: ", nrow(d), " observations, ", sum(d[[event_col]]), " events")
