# R parity protocol

TorchGAMLSS treats the R implementations as executable references. A family is
not considered supported until its parameterization, links, log likelihood,
derivatives, and at least one fitted model have numerical parity tests.

The protocol has two complementary layers:

- focused fixtures in `tests/reference/` isolate densities, derivatives,
  fitting components, diagnostics, and API behavior;
- manifest-driven cases in `examples/` execute a complete analysis in R and
  Python, align standardized tables by semantic keys, and report numerical
  errors for every declared result.

## Declarative end-to-end parity

`tools/run_parity.py` reads a JSON manifest that declares the R and Python
commands, result files, row keys, exact columns, numeric columns, and their
absolute and relative tolerances. Commands are passed directly to subprocesses
without invoking a shell. Numeric keys, such as probability grids, can also
have tolerances so harmless cross-language decimal serialization does not
prevent row alignment.

The first complete case is
[`examples/normal_location_scale`](../examples/normal_location_scale/README.md).
It fits the same weighted Normal RS model with parameter-specific offsets and
predictors for both `mu` and `sigma`. Run both implementations from the
repository root:

```powershell
python tools/run_parity.py `
  examples/normal_location_scale/parity.json `
  --output-dir work/parity/normal-location-scale
```

The output includes each implementation's tables and metadata, the Python
diagnostic figure, and `report.json`. Each numeric column reports its maximum
absolute and relative error; a failure identifies the first divergent
semantic key and value.

Python-only environments use the committed R result:

```powershell
python tools/run_parity.py `
  examples/normal_location_scale/parity.json `
  --r-reference examples/normal_location_scale/reference/r `
  --output-dir work/parity/normal-location-scale-reference
```

The second complete case compares Poisson equidispersion with an NBI model
whose dispersion varies with a covariate:

```powershell
python tools/run_parity.py `
  examples/count_model_comparison/parity.json `
  --output-dir work/parity/count-model-comparison
```

Both models use the same weighted mean predictor and log-exposure offset. The
case compares likelihood criteria, Pearson dispersion, AIC ranking and
weights, coefficients, fitted means and variances, discrete conditional
quantiles, and randomized Dunn-Smyth residuals. Identical explicit uniform
values make the discrete residuals exactly reproducible across languages.
See the
[`count_model_comparison` example](../examples/count_model_comparison/README.md)
for the model equations and no-R command.

The third complete case fits fetal-growth reference curves with a
three-parameter BCCG model:

```powershell
python tools/run_parity.py `
  examples/bccg_centile_curves/parity.json `
  --output-dir work/parity/bccg-centile-curves
```

Separate fixed-lambda P-splines let location, scale, and skewness vary with
gestational age. The case compares every fitted parameter, linear coefficient,
smooth EDF, continuous quantile residual, and nine response-centile curves on
a shared prediction grid. It uses the `abdom` data from `gamlss.data` and
retains the complete report and visualization in CI. See the
[`bccg_centile_curves` example](../examples/bccg_centile_curves/README.md)
for data provenance and the no-R command.

## Normal family (`NO`)

The first reference slice targets `gamlss.dist` 6.1-1 and `gamlss` 5.5-0. In
the R `NO` parameterization, `mu` is the mean and `sigma` is the standard
deviation. Their default links are identity and log, respectively.

The committed fixtures cover:

- `dNO(..., log = TRUE)`;
- the default link functions;
- `dldm` and `dldd`, the parameter-scale score functions;
- `d2ldm2`, `d2ldd2`, and `d2ldmdd`, the expected second derivatives supplied
  to the GAMLSS fitting algorithm;
- a joint fit of `mu ~ x` and `sigma ~ 1` using `gamlss(..., family = NO())`.
- a weighted RS fit with parameter-specific offsets, `mu ~ x` and
  `sigma ~ z`, including coefficients, iteration count, log likelihood, and
  global deviance.
- an additive RS fit of `mu ~ pb(x, lambda=12)` and `sigma ~ 1`, including the
  `pb()` basis and penalty, parametric and smooth coefficients, fitted values,
  fixed smoothing parameter, effective degrees of freedom, global deviance,
  and outer iteration count.
- the same additive fit using `mu ~ pb(x)`, including the automatically
  ML-selected smoothing parameter and its resulting effective degrees of
  freedom.
- a target-EDF fit using `mu ~ pb(x, df=3)`. The R convention adds the two
  unpenalized dimensions, producing total EDF 5; the fixture covers the
  selected smoothing parameter, coefficients, fitted values, and deviance.
- local GAIC and GCV fits using `pb.control(method=..., k=2)`, including
  selected smoothing parameters, effective degrees of freedom, coefficients,
  fitted values, and deviances.

The expected sigma-sigma derivative supplied by `NO()` is Fisher-scoring
information, not the observation-wise second derivative of the normal log
density. The Python API names this distinction explicitly.

## Gamma family (`GA`)

The Gamma slice uses the `GA(mu, sigma)` parameterization in which `mu` is the
mean and `sigma` is the coefficient of variation. Its fixtures cover:

- `dGA(..., log = TRUE)` and both default log links;
- the parameter-scale scores and expected second derivatives supplied by
  `GA()`;
- mean `mu` and variance `sigma^2 mu^2`;
- a weighted RS fit of `mu ~ x + offset(mu_offset)` and
  `sigma ~ z + offset(sigma_offset)`;
- the corresponding joint Torch L-BFGS fit;
- an additive RS fit using `mu ~ pb(x, lambda=12) + offset(mu_offset)`.

The fitted-model fixtures compare coefficients, likelihood or deviance,
effective degrees of freedom, fitted distribution parameters, and P-spline
coefficients where applicable. Public response-scale prediction is exercised
against the fitted Gamma P-spline fixture.

The formula layer is tested against the same committed R fits: weighted
Normal RS with parameter offsets, Normal L-BFGS, and Gamma RS with a fixed
P-spline. This verifies that formula materialization reaches the same
coefficients and likelihood as the corresponding tensor inputs.

## Poisson, negative-binomial, and Beta families

The additional family slices target `PO(mu)`, `NBI(mu, sigma)`, and
`BE(mu, sigma)` respectively. Their fixtures cover:

- log density or mass, default links, and family starting expressions;
- parameter-scale scores and all expected second derivatives exposed by the R
  family objects;
- distribution means and variances;
- weighted RS fits with parameter-specific offsets;
- formula materialization and response-scale prediction.

For NBI, `sigma` is the quadratic overdispersion in
`Var(Y) = mu + sigma * mu^2`. For BE, `sigma` is the square root of the
variance ratio, so `Var(Y) = sigma^2 * mu * (1 - mu)`.

## Inflated and adjusted families

The inflated-family slice targets `gamlss.dist` 6.1-1 and `gamlss.inf`
1.0-2. `inflated_family_reference.csv` covers `ZIP`, `ZINBI`, `BEZI`, `BEOI`,
`BEINF`, `BEINF0`, and `BEINF1`:

- log density or mass and CDF;
- inverse CDF across boundary jumps;
- default links and starting expressions;
- every parameter score and working second derivative exposed by the R
  family object;
- linked autograd, seeded sampling, and agreement between intercept-only RS
  and L-BFGS fits.

`point_mass_reference.csv` separately exercises the generic composition
generated by `gamlss.inf::Inf0to1.d()`, `Inf0to1.p()`, and `Inf0to1.q()`.
It covers a direct zero probability, a direct one probability, and joint
zero/one odds around a reference continuous component. CDF left limits and
explicit uniforms verify randomized quantile residuals at the atoms.

The R packages use two distinct parameterizations intentionally. `ZIP.sigma`,
`ZINBI.nu`, `BEZI.nu`, and `BEOI.nu` are direct probabilities. Joint
`BEINF.nu` and `BEINF.tau` are positive odds normalized by
`1 + nu + tau`. `BEZI.sigma` and `BEOI.sigma` are total beta concentration,
whereas `BEINF*` retain the `BE` variance-ratio `sigma`. The Python classes
preserve each convention rather than unifying names at the cost of parity.

## Scalar- and observation-bound truncated families (`gamlss.tr`)

The first derived-family slice targets `gamlss.tr` 5.1-9. The committed
fixture covers scalar bounds and `varying=TRUE` observation-specific bounds
across all ten pre-survival families. Normal and Poisson exercise left, right,
and two-sided truncation; Gamma, NBI, Beta, BCCG, TF, PE, BCT, and BCPE
exercise scalar and observation-specific two-sided truncation:

- conditional log density or mass;
- conditional CDF and inverse CDF;
- parameter-scale scores from the truncated normalizer;
- the base-family expected second derivatives retained by `gamlss.tr`;
- continuous closed-bound and discrete open-bound support conventions.

The generic CRAN helpers evaluate a scalar boundary CDF incorrectly when they
receive vectors of observation-specific distribution parameters: the
base-family CDF follows the scalar boundary length and reuses its first
parameter row. The generator therefore evaluates each R reference row
separately for scalar-bound cases. Varying cases are evaluated vectorized with
the `gamlss.tr` representation: an observation-length vector for one-sided
truncation and an `n x 2` matrix for two-sided truncation. This tests both
definitions without copying the scalar helper's vectorization defect into
TorchGAMLSS.

TorchGAMLSS additionally verifies differentiable linked-parameter likelihoods,
seeded sampling, formula-data methods, agreement between RS and L-BFGS fits,
and on-device gradients for the complete catalog on CUDA. Gamma, Beta, and NBI
normalizers use differentiable Torch regularized-gamma or regularized-beta
implementations; their public diagnostic CDFs and inverse CDFs retain the
SciPy bridge.

`gamlss.tr` 5.1-9 returns `NaN` for the `nu` score under `varying=TRUE` for
BCCG, BCT, and BCPE. Those unavailable R cells remain empty in the fixture.
TorchGAMLSS verifies that every corresponding parameter gradient is finite,
including the BCPE `tau` gradient at `nu=0`, and compares every score that R
does provide. CI regenerates the complete fixture with R and compares it to
the committed artifact.

## Survival families and censored likelihoods (`gamlss.cens`)

The survival slice targets `gamlss.dist` 6.1-1 and `gamlss.cens` 5.0-7.
The base-family fixture verifies Weibull (`WEI`), log-normal (`LOGNO`),
inverse-Gaussian (`IG`), and generalized gamma (`GG`):

- log density, CDF, inverse CDF, survival, hazard, and cumulative hazard;
- distribution mean and variance;
- parameter scores and all working expected second derivatives;
- R-compatible default links and starting expressions.

The censored fixture covers right-, left-, and mixed interval data for all
four families. Mixed interval rows exercise the four `survival::Surv` status codes:
right censored (`0`), exact (`1`), left censored (`2`), and interval censored
(`3`). Likelihood contributions and the numerical parameter scores generated
by `cens()` are compared row by row. The base-family working second
derivatives are retained, following the implementation in `gamlss.cens`.

`gamlss.dist::pGG()` can complement some rows when one vector mixes positive
and negative `nu` values because it passes a vector-valued `lower.tail` flag
to `pGA()`. The reference generator evaluates distribution and censoring rows
individually, preserving the scalar `pGG()` semantics for each parameter set.

`gamlss.cens` obtains first derivatives through `gamlss::numeric.deriv`. Its
default perturbation is zero if a vector parameter contains an exact zero;
for `LOGNO.mu`, that makes the complete numerical gradient vector `NaN` even
though the likelihood is finite. The reference grid therefore uses a small
nonzero mean-log value in that row. TorchGAMLSS differentiates the complete
censored likelihood with autograd and independently requires every score to
be finite.

Python tests additionally cover response validation, direct likelihood
branch identities, link-scale chain rules, full-batch formula fitting with RS
and L-BFGS, event-time prediction, and CUDA execution. The committed
artifacts are `survival_family_reference.csv` and `censored_reference.csv`.

The end-to-end `generalized_gamma_survival` case fits a right-censored
three-parameter regression to 96 rows. R RS and Torch L-BFGS independently
optimize the same likelihood; the gate compares deviance, coefficients,
fitted parameters, latent event-time quantiles, and survival, hazard, and
cumulative-hazard curves.

## Finite mixtures (`gamlss.mx`)

The mixture slice targets `gamlss.mx` 6.0-1. The distribution fixture compares
Normal, Gamma, and Poisson two-component mixtures row by row:

- `dMX(..., log=TRUE)` and `pMX()`;
- reference-category prior probabilities;
- posterior component probabilities;
- mixture means and variances.

The fitted-model fixture uses the same 100 observations in R and Python.
`gamlssMX()` and TorchGAMLSS's generalized EM fitter independently estimate
an intercept-only two-Normal mixture. Components are ordered by fitted `mu`
before comparison. The fixture covers both component means and scales, prior
and posterior probabilities, and global deviance.

TorchGAMLSS evaluates component weights and likelihoods with `log_softmax` and
`logsumexp`, including an explicit extreme-log-odds test. Python tests also
cover deterministic ordered initialization, label canonicalization, shared
parameters, component-specific predictors, continuous-mixture quantiles,
sampling, formula fitting, autograd, and CUDA gradients.

## Box-Cox Cole-Green family (`BCCG`)

The BCCG slice is the first three-parameter parity target. Its fixtures cover:

- `dBCCG(..., log=TRUE)`, `pBCCG()`, and the identity/log/identity links;
- the `mu`, `sigma`, and `nu` scores and all expected second derivatives
  exposed by `BCCG()`;
- R-compatible starts and strictly positive response support;
- a weighted RS fit with independent formulas and offsets for all three
  parameters;
- formula prediction, full-Hessian inference, information criteria, and
  continuous quantile residuals.

The implementation evaluates the Box-Cox transform through its analytic
series at `nu=0`. This is algebraically the same lognormal limit while avoiding
the indeterminate divisions in a literal evaluation of the R expressions.
Tests compare nonzero values directly with R and independently verify density,
CDF, and score continuity at zero.

## Student-t location-scale family (`TF`)

TF expands the translated catalog beyond the initial eight families. Its
fixtures cover:

- `dTF(..., log=TRUE)`, `pTF()`, and the identity/log/log links;
- all three parameter scores and all six expected second-derivative entries
  supplied by `TF()`;
- R-compatible starts and unrestricted finite response support;
- a converged weighted RS fit with separate predictors and offsets for `mu`,
  `sigma`, and `nu`;
- six-coefficient full-Hessian inference, information criteria, conditional
  quantiles, sampling, and continuous quantile residuals.

The Student-t CDF is the same differentiable regularized incomplete-beta
implementation validated for BCT, without Box-Cox transformation or
truncation. The `nu > 1e6` branch follows R's Normal limit.

## Power-exponential location-scale-shape family (`PE`)

The tenth translated family targets `PE(mu, sigma, nu)`. Its fixtures cover:

- `dPE(..., log=TRUE)`, `pPE()`, and the identity/log/log links;
- all three parameter scores and all six expected second-derivative entries
  supplied by `PE()`;
- R-compatible starts and unrestricted finite response support;
- converged weighted RS and CG fits with separate predictors and offsets for
  `mu`, `sigma`, and `nu`;
- six-coefficient full-Hessian inference, information criteria, conditional
  quantiles, sampling, and continuous quantile residuals.

In the R parameterization, `mu` is the mean and `sigma` is the standard
deviation for every positive `nu`. Values below two give heavier tails,
`nu=2` is exactly Normal, and values above two give lighter tails. The
differentiable density, CDF, inverse CDF, and sampler reuse the untruncated
power-exponential core independently validated for BCPE.

## Box-Cox t family (`BCT`)

BCT is the first four-parameter parity target. Its fixtures cover:

- `dBCT(..., log=TRUE)`, `pBCT()`, and the identity/log/identity/log links;
- all four parameter scores and all ten expected second-derivative entries
  supplied by `BCT()`;
- a converged weighted RS fit with separate predictors for `mu`, `sigma`, and
  `nu`, plus an estimated `tau` intercept;
- formula prediction, seven-coefficient full-Hessian inference, information
  criteria, and continuous quantile residuals.

TorchGAMLSS evaluates the Student t CDF through a differentiable regularized
incomplete beta implementation. Direct CDF values agree with R and SciPy at
float64 precision. For RS, the `tau` working score retains R's finite
difference of `0.01`; autograd of the likelihood uses the differentiable CDF
itself.

## Box-Cox power-exponential family (`BCPE`)

The second four-parameter slice targets `BCPE(mu, sigma, nu, tau)`. Its
fixtures cover:

- `dBCPE(..., log=TRUE)`, `pBCPE()`, and the
  identity/log/identity/log links;
- all four parameter scores and all ten expected second-derivative entries
  supplied by `BCPE()`;
- a converged weighted RS fit with separate predictors for `mu`, `sigma`, and
  `nu`, plus an estimated `tau` intercept;
- formula prediction, seven-coefficient full-Hessian inference, information
  criteria, and continuous quantile residuals.

The power-exponential CDF is evaluated through a differentiable regularized
incomplete gamma implementation. Its values agree with both R and SciPy at
float64 precision, including gradients with respect to the gamma shape. BCPE
uses R's finite difference of `0.001` for the RS `tau` working score, while
autograd differentiates the likelihood CDF directly. Tests also verify the
`nu=0` log-power-exponential limit and the exact `tau=2` BCCG limit.

## Coefficient inference

Inference fixtures compare TorchGAMLSS with `vcov.gamlss(type="all")` and the
default `summary.gamlss(type="vcov")` calculations for weighted, offset models
from the `NO`, `PO`, `NBI`, `BE`, `BCCG`, `BCT`, `BCPE`, `TF`, and `PE`
families. They cover:

- the full observed-Hessian covariance matrix, including cross-parameter
  entries;
- standard errors and coefficient statistics;
- residual degrees of freedom under frequency and case weights;
- two-sided Student t p-values;
- 95% Wald confidence intervals.

R obtains the Hessian numerically with `optimHess`; TorchGAMLSS obtains it
through Torch automatic differentiation. Parity is therefore defined to the
documented numerical tolerance rather than bitwise equality.

Conditional-inference fixtures additionally cover fixed- and ML-lambda Normal
RS fits and a weighted, offset, fixed-lambda Beta CG fit. As in
`gen.likelihood()` and `vcov.gamlss()`, the fitted smooth contributions are
held fixed and the Hessian contains only the linear coefficients. The
fixtures compare their covariance, standard errors, tests, confidence
intervals, and fitted residual degrees of freedom.

Smooth-curve inference fixtures compare the fitted contribution, conditional
variance, pointwise standard error, and 95% interval produced from
`fit$mu.var` and `fit$sigma.var`. They cover fixed and ML smoothing in RS,
simultaneous `mu` and `sigma` smooths in CG, and two smooth terms attached to
one parameter. TorchGAMLSS exposes the corresponding full within-curve
covariance and simulation-based simultaneous band as extensions; the R
fixtures directly validate the covariance diagonal.

Quantile fixtures compare seven probabilities for the ten pre-survival families directly
against `qNO`, `qGA`, `qPO`, `qNBI`, `qBE`, `qBCCG`, `qBCT`, `qBCPE`, `qTF`,
and `qPE`.
Discrete tests additionally verify the smallest-count CDF definition.
Response-scale centile bootstrap bands are a simulate-and-refit extension over
these parity-tested quantiles.

Parametric smooth bootstrap is also an extension: it composes the
parity-tested family distributions, RS/CG fitting or supported whole-model
LAML fitting, and smoothing-selection updates rather than reproducing a single
`gamlss` return value. Seeded
samplers for BCCG, BCT, BCPE, TF, and PE are checked through their fitted CDFs
using the probability integral transform. Joint bootstrap covariance and
multi-smooth max-|t| bands reuse the same aligned refits; they do not claim a
direct R return-value counterpart. Smooth contrasts, numerical derivatives,
grid extrema, and interpolated crossings are likewise derived TorchGAMLSS
extensions over those aligned bootstrap curves.

## Cole-Green fitting

The CG fixtures compare the joint cross-derivative cycles and additive
backfitting in TorchGAMLSS with `gamlss(..., method=CG())`. They cover:

- a weighted Beta model with offsets in both predictors and default starting
  values;
- a weighted BCT model with seven coefficients, explicit parameter-scale
  starts, and all six cross-derivative blocks;
- a weighted TF model with six coefficients, explicit parameter-scale starts,
  and its complete expected derivative matrix;
- a weighted PE model with six coefficients, explicit parameter-scale starts,
  and its complete expected derivative matrix;
- a weighted Beta model combining cross derivatives, offsets, and a
  fixed-lambda `pb()` term;
- Normal `pb()` fits with fixed and ML-selected smoothing parameters;
- target-EDF, local GAIC, and local GCV smoothing-parameter selection;
- simultaneous Beta `mu` and `sigma` smooths, including independent interior
  ML smoothing-parameter estimates;
- two fixed-lambda smooths in one `mu` predictor;
- smooth coefficients and fitted contributions, fitted distribution
  parameters, smoothing parameters, and effective degrees of freedom;
- coefficients, deviance, likelihood, convergence, and outer iteration
  counts.

The Beta results agree at float64 precision. The BCT fixture disables
automatic step halving in both implementations because the R final-iteration
halving path can leave its saved coefficients out of sync with its fitted
predictors. With that path excluded, the four-parameter coefficients agree to
approximately `1e-11` and the deviance to float64 precision.
The TF and PE CG coefficients, likelihood, and deviance agree within `2e-9`.

The fixed-lambda CG fits and the ML case reproduce R's outer iteration counts.
For target-EDF, GAIC, and GCV, parity is based on the selected smoothing
parameter and final fit. Root-finder and optimizer paths can produce different
cycle counts; the same convention is used for the corresponding RS fixtures.
The simultaneous-smooth fixtures additionally compare every separate smooth
contribution and coefficient vector, not only their summed predictors.

## Diagnostics and quantile residuals

Diagnostics fixtures cover all ten pre-survival families and a fixed-lambda
Normal P-spline fit. They compare:

- log likelihood and global deviance;
- model and residual effective degrees of freedom;
- original and effective observation counts under integer frequency weights
  and non-integer case weights;
- AIC, AICc, GAIC with `k=3`, and SBC/BIC.

The effective degrees of freedom for an additive parameter equal its linear
design dimension plus each smooth EDF minus the nullity of that smooth's
penalty. This reproduces `fit$df.fit` without counting the unpenalized
polynomial subspace twice.

Quantile-residual fixtures compare the `pNO`, `pGA`, `pPO`, `pNBI`, `pBE`,
`pBCCG`, `pBCT`, `pBCPE`, `pTF`, and `pPE` CDFs and normal-score
transformations. The discrete PO and NBI fixtures use committed uniform values inside
`[F(y-1), F(y)]`, making the randomized Dunn-Smyth calculation exactly
reproducible.

The four-panel `plot()` fixture additionally compares the residual mean,
sample variance, skewness, kurtosis, and Filliben correlation produced by R
`plot.gamlss()` for the Normal reference fit. Plotting positions follow R
`qqnorm()`.

The worm-plot fixture compares a global plot and four non-overlapping
covariate-conditioned panels against R `wp()`. It checks every interval
boundary and all four coefficients from the cubic detrended-Q-Q regressions.
The theoretical quantiles, 95% pointwise bands, default limits, and interval
construction follow `R/wp.R` and `graphics::co.intervals()`.

Bucket-plot fixtures compare weighted moment, central-centile, and
tail-centile statistics against `momentSK()` and `centileSK()`. A four-panel
conditioned fixture additionally checks interval boundaries, transformed
coordinates, effective weighted counts, and Jarque-Bera values. Bootstrap
resampling follows R's paired resampling of residuals and prior weights;
cross-language parity is asserted for the statistics rather than random
sample indices.

## Cyclic and shrinkage P-splines

The cyclic fixture translates the internal `gamlss::pbc()` `cbase()` and
`Cdiff()` constructions. It checks every element of the closed B-spline basis
and circular difference root, then compares a fixed-lambda Normal fit for
coefficients, EDF, likelihood, and all fitted values. Separate tests verify
that training-boundary designs agree and that predictions repeat exactly one
period above or below the fitted range.

The shrinkage fixture targets the activated double-penalty branch of
`gamlss::pbz()`, with a second-difference roughness penalty and a
first-difference shrinkage penalty. R activates the latter conditionally after
a preliminary EDF check; the committed fixed fixture chooses parameters that
activate it. The centered Torch fit agrees within `9e-5` for fitted means and
`7e-4` for global deviance. LAML then treats the two declared penalties as
independent coordinates and checks joint selection, ten-replicate bootstrap
reselection, constraints, and CUDA.

## Thin-plate regression splines

The thin-plate fixture uses `mgcv::smoothCon()` with a two-dimensional
`bs="tp"`, 15-column pre-constraint basis, second-order penalty, absorbed
sum-to-zero constraint, and penalty scaling disabled. Because truncated
eigenbases are only identifiable up to signs and rotations, parity is asserted
on invariant fitted and prediction operators rather than individual columns.

With unit weights and fixed `lambda=2.5`, the Torch and `mgcv` penalized
smoothers agree for all 90 training values and seven out-of-sample predictions
at approximately machine precision. Separate tests cover the theoretical
penalty nullity, empirical centering, state serialization, automatic LAML
selection, ten-replicate bootstrap reselection, and local CUDA execution. The
R generator records the `mgcv` version and checks these fixtures in the core R
gate.

## Gaussian-process smooths

The Gaussian-process fixtures use `mgcv::smoothCon()` with `bs="gp"`, an
absorbed sum-to-zero constraint, and penalty scaling disabled. Five
two-dimensional cases cover every correlation function, including one
stationary form, and a sixth covers the univariate defaults. With fixed
`lambda=0.8`, 120 fitted values and nine predictions, three of them outside
the training region, agree within `3e-9`.

`mgcv` truncates the basis with a Lanczos solver whose default tolerance is
about `1e-8`; Torch uses an exact eigendecomposition, so the tests allow
`2e-8`. A separate `gaulss()` REML fit checks the selected smoothing
parameter, sigma, and fitted mean.

## Adaptive P-splines

The adaptive fixture uses one-dimensional
`mgcv::s(x, bs="ad", k=20, m=5)`, absorbs its centering constraint, and leaves
penalty scaling disabled. It fixes five distinct positive lambdas, then
compares the invariant penalized smoother rather than basis-dependent
coefficients. Torch and `mgcv` agree within `3e-13` for all 100 fitted values
and eight predictions, including linear extrapolation below and above the
training interval.

The reference construction covers the cubic main P-spline basis, the smaller
penalty-weight basis, and all five `D' diag(v_j) D` components. Separate tests
exercise three-lambda automatic LAML selection, ten-replicate bootstrap
reselection, state serialization, and local CUDA execution.

The two-dimensional fixture uses
`mgcv::s(x, z, bs="ad", k=c(7,6), m=c(3,3))`. Unequal main dimensions make a
transposed or otherwise incorrect coefficient-grid ordering observable. It
fixes nine distinct lambdas over both directional second differences and the
scaled mixed derivative. Torch and `mgcv` agree within `6e-14` for all 120
fitted values and seven in- and out-of-range predictions. Separate tests cover
nine-lambda LAML selection, ten-replicate bootstrap reselection, state
serialization, and CUDA execution.

## Areal MRF smooths

The MRF fixture uses a connected 3-by-3 region grid and supplies the symmetric
neighbour graph to `mgcv::s(region, bs="mrf")`. With constraint absorption and
penalty scaling disabled, TorchGAMLSS constructs the identical full-rank graph
Laplacian smoothing operator. A fixed `lambda=2.4` agrees within `6e-15` for
all 135 fitted values and all nine region predictions.

The low-rank companion uses `k=6`, which retains a complete graph eigenspace,
and `lambda=1.7`. TorchGAMLSS reproduces `mgcv::nat.param(type=0)`, including
its Frobenius scaling and diagonal natural penalty; the invariant fits and
nine predictions agree within `5e-15`. A requested dimension that cuts through
a repeated eigenvalue is rejected because the truncated subspace would depend
on the eigensolver's arbitrary rotation.

Separate tests cover edge validation, state serialization, automatic LAML
selection for both ranks, ten-replicate bootstrap reselection, missing-region
prediction, and local CUDA execution. The R fixture already constructs the
smooth from a factor and named neighbour list; a semantic relabeling test
verifies that categorical formula encoding and named Python adjacency produce
the same design, penalty, fitted smoother, and predictions. Polygon-derived
neighbors remain outside this claim.

A second 3-by-3 fixture replaces the unit-edge Laplacian with twelve distinct
positive edge weights and supplies the resulting matrix through
`xt=list(penalty=S)`. TorchGAMLSS receives the same matrix through
`graph_penalty=`/formula `penalty=`. Full rank and `k=6` fixed-lambda fits and
region predictions agree within `4e-15`, while separate tests cover matrix
validation, labelled ordering, LAML/bootstrap reselection, and CUDA.

The polygon fixture supplies six named triangular areas to
`xt=list(polys=polygons)`. Each consecutive pair shares exactly one vertex,
making every expected edge observable. `polygon_adjacency()` matches all five
`mgcv::pol2nb` pairs; the full-rank and `k=4` fits and predictions agree within
`5e-15`. Corner contact deliberately counts, matching `mgcv`, and separate
tests cover multiple components, malformed geometry, LAML/bootstrap, and
CUDA.

## Tensor-product algebra

The tensor reference fixture compares TorchGAMLSS directly with
`mgcv::tensor.prod.model.matrix()` and
`mgcv::tensor.prod.penalties()`. It checks the complete row-wise Kronecker
design and every entry of the embedded marginal penalties using fixed model
matrices and positive-semidefinite penalties.

The separate tensor LAML fixture is a whole-model numerical check against
`mgcv::gaulss(method="REML")`. It exports the exact `mgcv::te()` design and
both directional penalties, then compares the negative LAML objective,
lambdas, EDF, every coefficient, fitted location and scale, and the outer
Hessian.

The Poisson LAML fixture is the first family-driven non-Normal check. It uses
`mgcv::gam(..., family=poisson(), method="REML")`, exports the exact design and
coefficient-space penalty, and compares the negative LAML objective, selected
lambda, EDF, every coefficient, link predictor, fitted mean, and outer
Hessian. The same Torch core is covered through formula fitting, parametric
smooth bootstrap, and local CUDA execution.

The Gamma LAML fixture then exercises two parameters and cross-information.
It uses `mgcv::gammals(link=list("identity","identity"))` and the identity
`phi = sigma^2`, where `phi` is `mgcv`'s variance scale and `sigma` is the
GAMLSS coefficient of variation. The exported scale design is halved so the
Torch predictor is `eta_sigma = eta_phi / 2`; the tests compare the objective,
both lambdas, EDF, coefficients, predictors, fitted mean/CV, and the complete
outer Hessian on CPU and CUDA.

The Weibull LAML fixture uses the exact transformation `X = -log(Y)` to
`mgcv::gumbls(link=list("identity","identity"))`. Gumbel location and log scale
map to `m = -log(mu)` and `B = -log(sigma)`, so the Torch coefficient blocks
are sign-reversed while penalties, lambdas, and outer derivatives are
unchanged. The test compares the Jacobian-adjusted objective and likelihood,
both lambdas, EDF, all coefficients, fitted scale/shape, and the complete
outer Hessian. This `gumbls` fixture uses unit weights because that extended
family does not apply prior weights to its likelihood; weighted WEI behavior
is checked against `gamlss::gamlss()` and finite-difference derivatives.

The inverse-Gaussian LAML fixture uses the `gamlss.dist::IG` mean/dispersion
parameterization, where `Var(Y) = sigma^2 * mu^3`. It compares a weighted
fixed-lambda fit against `gamlss::gamlss()` for the likelihood and all fitted
parameter values, then audits the implicit outer gradient and analytic
Hessian against finite differences. A direct `mgcv` reference is intentionally
absent: inverse Gaussian corresponds to Tweedie variance power `p=3`, while
`mgcv::Tweedie()` accepts only `1<p<=2`.

The NBI LAML fixture uses `mgcv::nb(theta=4, link="log")`, with
`theta = 1/sigma` under the `gamlss.dist::NBI` variance convention. Torch
supplies an empty `sigma` coefficient design plus the equivalent fixed
log-scale offset, so both implementations optimize the same mean smooth. The
negative LAML, likelihood, lambda, coefficients, predictor, fitted mean, and
analytic outer Hessian agree. The small EDF difference is documented as an
extended-family convention difference. A separate formula test estimates the
NBI dispersion predictor and repeats lambda selection in bootstrap samples;
the conditional fixture also runs on CUDA.

The Student-t LAML fixture uses `mgcv::scat(theta=c(5, 0.8))`. Torch fixes
the log-`sigma` and log-`nu` predictors through empty coefficient designs and
offsets, leaving both implementations to optimize the same identity-link
location smooth. The negative LAML, likelihood, lambda, coefficients,
predictor, fitted location, and analytic outer Hessian agree numerically. The
larger family-specific EDF convention difference is reported explicitly. A
separate formula test estimates all three TF predictors and repeats lambda
selection inside bootstrap samples; the conditional fixture runs on CUDA.

The Beta LAML fixture uses `mgcv::betar(theta=12, link="logit")`. Since
`mgcv` holds its precision fixed, Torch supplies an empty `sigma` coefficient
design and the equivalent fixed offset under
`phi = 1/sigma^2 - 1`. The negative LAML, likelihood, selected mean lambda,
coefficients, predictor, fitted mean, and analytic outer Hessian agree. The
small EDF difference is retained and documented because `mgcv` uses its
extended-family EDF convention. A separate formula test estimates the Beta
dispersion predictor and repeats lambda selection inside bootstrap samples;
the conditional reference also runs on CUDA.

The default implicit outer gradient and fully analytic Hessian are checked
against the retained finite-difference implementation at the same Gamma
profile. Initial and final gradients, the Hessian, accepted lambda update, and
objective agree within the audit path's numerical tolerance. The implicit
route uses 2 rather than 18 unique profile evaluations in the one-iteration
audit and 8 rather than 48 at full convergence.

Fixed tensor lambdas can also be fitted with the generic
dense solver or constructed through formula `te()`/`ti()` terms for
RS/CG/L-BFGS/mini-batch fitting. Formula tests verify construction, exact
absorbed centering, stored interaction transforms, prediction, CUDA RS
execution, external-constraint preservation, and numerical agreement between
RS and CG. They also verify conditional and joint analytic covariance, new
grids, multivariate tables, Gaussian bands, and zero covariance along explicit
constraint directions. Seeded RS/CG bootstrap tests verify fitted-surface
variation, vector-lambda storage, penalty-level labels, and scalar-result
compatibility. Formula LAML tests additionally verify automatic `te()` and
`ti()` selection, state updates, structural constraints, and local CUDA
execution. Seeded LAML bootstrap tests verify repeated joint tensor-lambda
selection, aligned fitted-surface variation, original-state isolation, and
CPU/CUDA execution.

## Reproducing the fixtures

`tools/install_r_dependencies.R` installs the `gamlss` package versions that
generated the committed fixtures. To move to newer releases, change the pinned
versions, regenerate every fixture, and review the numeric diff before
committing. A package update can change results for reasons unrelated to
TorchGAMLSS: `gamlss.dist` 6.1-11 assigns `dZINBI()` values to the wrong
observations when zeros and positive counts are mixed, which turns the ZINBI
fit fixture into the fit of a different likelihood. The checks report a
package-version difference as a warning; the numeric tolerances decide parity.

From the repository root:

```powershell
Rscript tools/install_r_dependencies.R
Rscript tools/generate_r_references.R
Rscript tools/generate_r_references.R --check
Rscript tools/generate_truncated_references.R
Rscript tools/generate_truncated_references.R --check
Rscript tools/generate_censored_references.R
Rscript tools/generate_censored_references.R --check
Rscript tools/generate_mgcv_tensor_reference.R
Rscript tools/generate_mgcv_tensor_reference.R --check
Rscript tools/generate_mgcv_laml_reference.R
Rscript tools/generate_mgcv_laml_reference.R --check
Rscript tools/generate_mgcv_unconditional_reference.R
Rscript tools/generate_mgcv_unconditional_reference.R --check
Rscript tools/generate_mgcv_gp_reference.R
Rscript tools/generate_mgcv_gp_reference.R --check
Rscript tools/generate_mixture_references.R
Rscript tools/generate_mixture_references.R --check
Rscript tools/generate_inflated_references.R
Rscript tools/generate_inflated_references.R --check
python tools/run_parity.py examples/normal_location_scale/parity.json `
  --output-dir work/parity/normal-location-scale
python tools/run_parity.py examples/bccg_centile_curves/parity.json `
  --output-dir work/parity/bccg-centile-curves
python -m pytest
```

The generator reads the small input datasets in `tests/reference/` and writes
the R results back to that directory. `--check` recomputes the results without
changing files and compares them with explicit tolerances.

## Sources

- `gamlss.dist` 6.1-1, `R/NO.r`, distributed by CRAN under GPL-2 or GPL-3:
  <https://cran.r-project.org/package=gamlss.dist>
- `gamlss` 5.5-0, distributed by CRAN under GPL-2 or GPL-3:
  <https://cran.r-project.org/package=gamlss>
- `gamlss.tr` 5.1-9, distributed by CRAN under GPL-2 or GPL-3:
  <https://cran.r-project.org/package=gamlss.tr>
- `gamlss.cens` 5.0-7, distributed by CRAN under GPL-2 or GPL-3:
  <https://cran.r-project.org/package=gamlss.cens>
- `mgcv` 1.9-4, distributed by CRAN under GPL-2 or later:
  <https://cran.r-project.org/package=mgcv>
- `gamlss.mx` 6.0-1, distributed by CRAN under GPL-2 or GPL-3:
  <https://cran.r-project.org/package=gamlss.mx>
- `gamlss.inf` 1.0-2, distributed by CRAN under GPL-2 or GPL-3:
  <https://cran.r-project.org/package=gamlss.inf>
- Rigby and Stasinopoulos (2005),
  <https://doi.org/10.1111/j.1467-9876.2005.00510.x>
- Wood (2006),
  <https://doi.org/10.1111/j.1541-0420.2006.00574.x>

The RS and CG implementations follow the working-response, diagonal, and
cross-parameter Fisher-weight updates in `gamlss` 5.5-0, `R/gamlss-5.R`.
Additive backfitting and P-splines follow `R/add.r` and `R/pb.R`; the latter
is also the reference for ML, target-EDF, GAIC, and GCV smoothing selection.
See [`RS.md`](RS.md), [`CG.md`](CG.md), and [`SMOOTHS.md`](SMOOTHS.md) for the
equations and current scope.

The target-EDF fixture compares final numerical results rather than requiring
the same outer iteration count. R's finite-tolerance `uniroot()` updates can
produce a longer classical-fitting convergence path even when the final fit
agrees.

The GAIC and GCV fixtures follow the same final-result convention.
TorchGAMLSS uses bounded Brent minimization on `log(lambda)`, while R uses
`nlminb()` on `lambda`; optimizer and outer-cycle counts may differ even when
the selected smoothing parameter and final fit agree.

Likelihood criteria follow `GAIC.gamlss()` and `logLik.gamlss()`. Quantile
residuals follow the family `rqres` definitions and the shared `rqres()`
helper in `gamlss.dist`. The four-panel layout and summary statistics follow
`plot.gamlss()`. Worm plots follow `wp()` in `R/wp.R`. Bucket statistics and
conditioning follow `bp()` in `R/bp.R`, `momentSK()`, and `centileSK()`.
