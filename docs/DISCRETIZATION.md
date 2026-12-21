# Discretized designs

Large additive designs often have far fewer distinct covariate values than
observations. `DiscretizedDesign` evaluates each marginal basis once per
distinct value, keeps an observation index, and computes weighted
crossproducts without forming the observation-level design.

This is a low-level API. RS, CG, LAML, and formula fitting do not use it yet.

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
