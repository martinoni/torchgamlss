local_library <- file.path(getwd(), ".r-library")
dir.create(local_library, showWarnings = FALSE)
.libPaths(c(local_library, .libPaths()))
repository <- "https://cloud.r-project.org"

# The committed fixtures record these versions. Newer releases are installed
# deliberately, by regenerating the fixtures and reviewing the numeric diff:
# gamlss.dist 6.1-11, for example, recycles values incorrectly in dZINBI()
# when responses mix zeros and positive counts.
pinned <- c(
  gamlss.dist = "6.1-1",
  gamlss = "5.5-0",
  gamlss.tr = "5.1-9",
  gamlss.cens = "5.0-7",
  gamlss.mx = "6.0-1",
  gamlss.inf = "1.0-2"
)

install.packages(
  c("gamlss.data", "MASS", "nlme", "nnet", "survival"),
  lib = local_library,
  repos = repository
)

install_pinned <- function(package, version) {
  file <- paste0(package, "_", version, ".tar.gz")
  candidates <- c(
    paste(repository, "src/contrib", file, sep = "/"),
    paste(repository, "src/contrib/Archive", package, file, sep = "/")
  )
  for (candidate in candidates) {
    destination <- file.path(tempdir(), file)
    downloaded <- tryCatch(
      download.file(candidate, destination, quiet = TRUE) == 0,
      error = function(error) FALSE,
      warning = function(warning) FALSE
    )
    if (downloaded) {
      install.packages(
        destination,
        lib = local_library,
        repos = NULL,
        type = "source"
      )
      return(invisible(TRUE))
    }
  }
  stop("Could not download ", package, " ", version, " from CRAN")
}

for (package in names(pinned)) {
  install_pinned(package, pinned[[package]])
}

installed <- vapply(
  names(pinned),
  function(package) {
    as.character(packageVersion(package, lib.loc = local_library))
  },
  character(1)
)
expected <- as.character(package_version(pinned))
if (!identical(unname(installed), expected)) {
  stop(
    "Installed R reference packages differ from the pinned versions: ",
    paste(names(pinned), installed, collapse = ", ")
  )
}
message(
  "Installed pinned R reference packages: ",
  paste(names(pinned), pinned, collapse = ", ")
)
