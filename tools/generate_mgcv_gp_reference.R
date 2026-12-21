args <- commandArgs(trailingOnly = TRUE)
check_only <- "--check" %in% args

suppressPackageStartupMessages(library(mgcv))
options(digits = 17)

reference_dir <- file.path("tests", "reference")
dir.create(reference_dir, recursive = TRUE, showWarnings = FALSE)
reference_path <- function(name) {
  file.path(reference_dir, paste0("gp_", name, ".csv"))
}

observation <- seq_len(120)
fit_data <- data.frame(
  x = ((37 * observation) %% 127) / 126,
  z = ((53 * observation + 11) %% 131) / 130
)
set.seed(20261221)
fit_data$y <- with(
  fit_data,
  0.7 + sin(2 * pi * x) + 0.6 * cos(2 * pi * z) + 0.5 * x * z
) + 0.25 * rnorm(nrow(fit_data))
# The last three locations extrapolate beyond the training square.
prediction_data <- data.frame(
  x = c(0.1, 0.3, 0.7, 0.9, 0.18, 0.52, -0.2, 1.3, 0.5),
  z = c(0.8, 0.2, 0.6, 0.4, 0.33, 0.91, 0.5, 1.2, -0.4)
)

smoothing_parameter <- 0.8
specifications <- list(
  matern32_default = s(x, z, bs = "gp", k = 20),
  spherical = s(x, z, bs = "gp", k = 20, m = c(1, 0.6)),
  power_exponential = s(x, z, bs = "gp", k = 20, m = c(2, 0.5, 1.5)),
  matern52_stationary = s(x, z, bs = "gp", k = 20, m = c(-4, 0.3)),
  matern72 = s(x, z, bs = "gp", k = 20, m = c(5, 0.2)),
  univariate = s(x, bs = "gp", m = c(3, 0.4))
)

# Eigenvector signs are arbitrary, so only invariant operators are stored.
fixed_fits <- lapply(names(specifications), function(case) {
  smooth <- smoothCon(
    specifications[[case]],
    data = fit_data,
    absorb.cons = TRUE,
    scale.penalty = FALSE
  )[[1]]
  design <- cbind(1, smooth$X)
  penalty <- matrix(0, ncol(design), ncol(design))
  penalty[-1, -1] <- smoothing_parameter * smooth$S[[1]]
  scale <- sqrt(diag(crossprod(design) + penalty))
  scaled_system <- (crossprod(design) + penalty) / outer(scale, scale)
  coefficient <- solve(
    scaled_system,
    crossprod(design, fit_data$y) / scale,
    tol = 0
  ) / scale
  prediction_design <- cbind(1, PredictMat(smooth, prediction_data))
  list(
    summary = data.frame(
      case = case,
      coefficients = ncol(smooth$X),
      penalty_nullity = ncol(smooth$X) - smooth$rank,
      correlation_range = smooth$gp.defn[2],
      smoothing_parameter = smoothing_parameter
    ),
    fitted = drop(design %*% coefficient),
    prediction = drop(prediction_design %*% coefficient)
  )
})
fixed_reference <- do.call(rbind, lapply(fixed_fits, `[[`, "summary"))
fitted_reference <- as.data.frame(lapply(fixed_fits, `[[`, "fitted"))
names(fitted_reference) <- names(specifications)
prediction_reference <- as.data.frame(
  lapply(fixed_fits, `[[`, "prediction")
)
names(prediction_reference) <- names(specifications)

reml_fit <- gam(
  list(y ~ s(x, z, bs = "gp", k = 20, m = c(3, 0.5)), ~1),
  data = fit_data,
  family = gaulss(b = 0),
  method = "REML",
  control = gam.control(epsilon = 1e-10, scalePenalty = FALSE)
)
reml_parameters <- predict(reml_fit, type = "link")
reml_reference <- data.frame(
  smoothing_parameter = unname(reml_fit$sp),
  sigma = exp(reml_parameters[1, 2]),
  total_edf = sum(reml_fit$edf)
)
reml_fitted_reference <- data.frame(mu = reml_parameters[, 1])

write_reference <- function(value, path) {
  connection <- file(path, open = "wb")
  on.exit(close(connection))
  write.csv(value, connection, row.names = FALSE, na = "")
}

check_reference <- function(actual, path, label, tolerance) {
  temporary_path <- tempfile(fileext = ".csv")
  write_reference(actual, temporary_path)
  generated <- read.csv(
    temporary_path,
    check.names = FALSE,
    stringsAsFactors = FALSE
  )
  expected <- read.csv(
    path,
    check.names = FALSE,
    stringsAsFactors = FALSE
  )
  if (!identical(names(generated), names(expected)) ||
      nrow(generated) != nrow(expected)) {
    stop(label, " reference dimensions or columns differ")
  }
  for (column in names(generated)) {
    if (is.numeric(generated[[column]]) &&
        is.numeric(expected[[column]])) {
      difference <- abs(
        generated[[column]] - expected[[column]]
      )
      allowed <- tolerance * (1 + abs(expected[[column]]))
      if (any(difference > allowed)) {
        stop(label, " numeric parity differs for ", column)
      }
    } else if (!identical(
      generated[[column]],
      expected[[column]]
    )) {
      stop(label, " reference values differ for ", column)
    }
  }
}

references <- list(
  fit_data = list(fit_data, 1e-14),
  prediction_data = list(prediction_data, 1e-14),
  fixed_reference = list(fixed_reference, 1e-12),
  fixed_fitted_reference = list(fitted_reference, 1e-7),
  fixed_prediction_reference = list(prediction_reference, 1e-7),
  reml_reference = list(reml_reference, 1e-4),
  reml_fitted_reference = list(reml_fitted_reference, 1e-5)
)
for (name in names(references)) {
  value <- references[[name]][[1]]
  if (check_only) {
    check_reference(
      value,
      reference_path(name),
      paste("Gaussian-process", name),
      references[[name]][[2]]
    )
  } else {
    write_reference(value, reference_path(name))
  }
}
message(
  if (check_only) "Checked" else "Wrote",
  " mgcv Gaussian-process references with mgcv ",
  packageVersion("mgcv")
)
