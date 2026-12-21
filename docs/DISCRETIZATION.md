# Discretized designs and fitting

Large additive designs often have far fewer distinct covariate values than
observations. `DiscretizedDesign` evaluates each marginal basis once per
distinct value, keeps an observation index, and computes weighted
crossproducts without forming the observation-level design.

## Discretized RS fitting

```python
from torchgamlss import RSControl

fit = model.fit_rs_data(data, control=RSControl(discretize=True))
```

The option is off by default. When enabled, each inner iteration computes
`X'WX`, `X'Wz`, and `z'Wz` once and then runs the usual backfitting cycle in
coefficient space. The updates, stopping rules, per-term effective degrees of
freedom, and `pb()` smoothing selection (ML, GAIC, GCV, and target EDF) are
the same as in the dense path, so both take the same number of iterations and
agree to floating-point precision. GAIC and GCV agree within the tolerance of
their one-dimensional search.

- Linear columns keep one row per observation and are never rounded.
- `RSControl(discretize=True, max_values=200)` also rounds smooth covariates,
  which changes the fit slightly. The reported deviance then refers to the
  rounded covariates, while prediction uses the values you supply.
- With exact indexing, the gain depends on repeated values. Continuous
  covariates without `max_values` gain little memory or evaluation time.
- The linear block uses normal equations and is rejected as rank deficient
  sooner than in the dense path when its columns are nearly collinear.
- CG, L-BFGS, and mixture fitting do not support this option yet.

```bash
python tools/benchmark_discretized_rs.py
python tools/benchmark_discretized_rs.py --max-values 200
```

One run on a two-core CPU with Torch 2.16, for
`mu ~ w + te(x, z) + pb(v)` and `sigma ~ pb(v)` with 100 distinct values per
smooth covariate:

| Observations | Dense RS | Discretized RS | Largest parameter difference |
| ---: | ---: | ---: | ---: |
| 2,000 | 2.3 s | 1.0 s | `1.2e-14` |
| 20,000 | 3.0 s | 0.33 s | `3.6e-14` |
| 100,000 | 17.6 s | 0.68 s | `5.2e-14` |

With continuous covariates rounded to 200 values, 100,000 observations took
0.73 s instead of 15.4 s. The largest difference was `0.0036` in `mu` and
`0.0006` in `sigma`, for a residual standard deviation of about 0.5.

## Discretized LAML fitting

```python
from torchgamlss import LAMLControl

fit = model.fit_laml_data(data, control=LAMLControl(discretize=True))
```

The dense path differentiates the likelihood once per coefficient. With this
option, the likelihood is differentiated with respect to the linear
predictors, which takes one backward pass per distribution parameter, and the
coefficient Hessian is assembled from structured crossproducts. The LAML
criterion, implicit outer gradient, and exact outer Hessian are the same
quantities, so the selected smoothing parameters agree when they are
identified. A smoothing parameter that tends to infinity may stop at a
different large value with the same fitted curve.

`max_values`, linear columns, and prediction behave as described for RS. The
option applies to whole-model fits through `fit_laml()` and
`fit_laml_data()`, including bootstrap refits.

```bash
python tools/benchmark_discretized_laml.py
```

One run on a two-core CPU with Torch 2.16, for
`mu ~ w + te(x, z) + pb(v)` and `sigma ~ v`, with 91 coefficients, three
selected lambdas, and 100 distinct values per smooth covariate:

| Observations | Dense LAML | Discretized LAML | Largest log-lambda difference |
| ---: | ---: | ---: | ---: |
| 1,000 | 3.8 s | 0.87 s | `3.2e-14` |
| 5,000 | 6.7 s | 1.2 s | `3.3e-11` |
| 20,000 | not run | 1.9 s | |
| 100,000 | not run | 6.8 s | |

## Low-level API

```python
from torchgamlss import (
    DiscretizedCovariate,
    DiscretizedDesign,
    DiscretizedTerm,
    solve_discretized_penalized_least_squares,
)

covariates = {
    "x": DiscretizedCovariate.from_data(x),
    "z": DiscretizedCovariate.from_data(z, max_values=1000),
}
design = DiscretizedDesign(
    covariates,
    (
        DiscretizedTerm(),  # intercept
        DiscretizedTerm.from_smooth(surface, ("x", "z"), covariates),
    ),
)
gram = design.gram(weights)
moment = design.crossproduct(weights * response)
```

## Exactness

- `from_data(x)` indexes the distinct values and is exact.
- `max_values=m` rounds a covariate with more than `m` distinct values to an
  equally spaced grid. A value moves by at most half a grid step. This is the
  only approximation in the module, and it is never applied by default.
- Isotropic smooths such as `tp()` and `gp()` index their locations jointly:
  pass the `(n, d)` matrix as one covariate.

## Crossproducts

Working weights are summed over the grid of distinct values, then one margin
is contracted at a time. If the joint grid of two terms is larger than
`grid_ratio` times the number of observations, the weighted rows of one term
are aggregated over the grid of the other. If that grid is also too large, the
block is accumulated from row chunks. All three routes are exact, and weights
may be negative.

## Solver

`solve_discretized_penalized_least_squares()` accepts the same penalties and
constraints as `solve_penalized_least_squares()`. It factorizes the scaled
normal equations by Cholesky, so it squares the design condition number, and
it raises an error for numerically singular systems. Prefer the dense solver
for small or badly conditioned problems.

## Benchmark

```bash
python tools/benchmark_discretized.py --observations 2000 20000 200000
```

Measured on a two-core CPU with Torch 2.16, `float64`, 100 distinct values per
covariate, and 120 coefficients (an intercept, a tensor surface, and one
trend). Times are medians of five repetitions, in milliseconds.

| Observations | Dense gram | Discretized gram | Dense solve | Discretized solve | Indexing (once) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,000 | 0.9 | 3.1 | 32 | 11 | 11 |
| 20,000 | 8.1 | 4.0 | 309 | 11 | 35 |
| 200,000 | 111 | 29 | 3,729 | 37 | 471 |

The two solve columns use different factorizations. Most of that gap comes
from replacing orthogonal least squares with Cholesky; the gram columns show
the gain from structure alone. Below roughly 10,000 observations the dense
crossproduct is faster. The largest relative crossproduct error was `1.1e-15`.
CUDA has not been benchmarked.
