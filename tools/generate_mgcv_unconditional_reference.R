args <- commandArgs(trailingOnly = TRUE)
check_only <- "--check" %in% args

suppressPackageStartupMessages(library(mgcv))
options(digits = 17)

reference_dir <- file.path("tests", "reference")
reference_path <- function(name) {
  file.path(reference_dir, paste0("unconditional_", name, ".csv"))
}

set.seed(11)
count <- 400
fit_data <- data.frame(x = runif(count), z = runif(count))
fit_data$y <- with(
  fit_data,
  sin(6 * x) + 0.6 * cos(5 * z) + exp(-1 + 0.8 * x) * rnorm(count)
)

fit <- gam(
  list(
    y ~ s(x, bs = "tp", k = 10) + s(z, bs = "gp", k = 10, m = c(3, 0.5)),
    ~x
  ),
  data = fit_data,
  family = gaulss(b = 0),
  method = "REML",
  control = gam.control(epsilon = 1e-12, scalePenalty = FALSE)
)
conditional <- predict(fit, type = "link", se.fit = TRUE)
unconditional <- predict(
  fit,
  type = "link",
  se.fit = TRUE,
  unconditional = TRUE
)
# Basis signs differ between implementations, so only standard errors of the
# linear predictors, which do not depend on them, are stored.
standard_error_reference <- data.frame(
  eta_mu = unname(conditional$fit[, 1]),
  eta_sigma = unname(conditional$fit[, 2]),
  conditional_mu = unname(conditional$se.fit[, 1]),
  conditional_sigma = unname(conditional$se.fit[, 2]),
  unconditional_mu = unname(unconditional$se.fit[, 1]),
  unconditional_sigma = unname(unconditional$se.fit[, 2])
)
smoothing_reference <- data.frame(
  log_smoothing_parameter = log(unname(fit$sp)),
  outer_hessian_diagonal = diag(fit$outer.info$hess),
  mgcv_version = as.character(packageVersion("mgcv"))
)

write_reference <- function(value, path) {
  write.csv(value, path, row.names = FALSE)
}

check_reference <- function(value, path, label, tolerance) {
  expected <- read.csv(path, check.names = FALSE, stringsAsFactors = FALSE)
  if (!identical(names(value), names(expected)) ||
      nrow(value) != nrow(expected)) {
    stop(label, " reference dimensions or columns differ")
  }
  for (column in names(value)) {
    if (is.numeric(value[[column]])) {
      allowed <- tolerance * (1 + abs(expected[[column]]))
      if (any(abs(value[[column]] - expected[[column]]) > allowed)) {
        stop(label, " numeric parity differs for ", column)
      }
    } else if (!identical(value[[column]], expected[[column]])) {
      warning(
        "Reference package version differs for ", column, ": generated ",
        paste(unique(value[[column]]), collapse = ", "),
        ", reference ",
        paste(unique(expected[[column]]), collapse = ", "),
        call. = FALSE
      )
    }
  }
}

references <- list(
  fit_data = list(fit_data, 1e-14),
  standard_error_reference = list(standard_error_reference, 1e-5),
  smoothing_reference = list(smoothing_reference, 1e-4)
)
for (name in names(references)) {
  value <- references[[name]][[1]]
  if (check_only) {
    check_reference(
      value,
      reference_path(name),
      paste("Unconditional", name),
      references[[name]][[2]]
    )
  } else {
    write_reference(value, reference_path(name))
  }
}
message(
  if (check_only) "Checked" else "Wrote",
  " mgcv unconditional covariance references with mgcv ",
  packageVersion("mgcv")
)
