# Migrating from R `gamlss` to TorchGAMLSS

TorchGAMLSS follows the parameterizations and classical fitting equations of
R `gamlss`, but it is not a drop-in syntactic replacement. The main lifecycle
difference is that R constructs and fits one `gamlss` object in a single call,
whereas Python first constructs a `GAMLSS` model and then fits that model.

The current numerical reference is:

- `gamlss` 5.5-0;
- `gamlss.dist` 6.1-1;
- `gamlss.inf` 1.0-2;
- float64 Torch calculations.

See [`PARITY.md`](PARITY.md) for the fixture protocol and verified numerical
tolerances.

## End-to-end translation

This R model:

```r
fit_r <- gamlss(
  y ~ pb(x) + offset(mu_offset),
  sigma.formula = ~ pb(z) + offset(sigma_offset),
  weights = weight,
  family = BE(),
  method = CG(),
  data = data,
  control = gamlss.control(
    c.crit = 1e-8,
    n.cyc = 300,
    trace = FALSE
  ),
  i.control = glim.control(cc = 1e-8, cyc = 300)
)
```

translates to:

```python
from torchgamlss import Beta, CGControl, GAMLSS

model = GAMLSS.from_formula(
    Beta(),
    {
        "mu": "y ~ pb(x) + offset(mu_offset)",
        "sigma": "~ pb(z) + offset(sigma_offset)",
    },
    data,
)

fit = model.fit_cg_data(
    data,
    weights="weight",
    control=CGControl(
        outer_tolerance=1e-8,
        max_outer_iterations=300,
        inner_tolerance=1e-8,
        max_inner_iterations=300,
    ),
)
```

`model` owns the fitted coefficients, smooth terms, links, and formula
encodings. `fit` is an immutable convergence and effective-degrees-of-freedom
summary. Fitting mutates `model`, so predictions are made from `model`, not
from `fit`.

## Family mapping

| R `gamlss.dist` | TorchGAMLSS | Parameters | Default links |
| --- | --- | --- | --- |
| `NO()` | `Normal()` | `mu`, `sigma` | identity, log |
| `GA()` | `Gamma()` | `mu`, `sigma` | log, log |
| `PO()` | `Poisson()` | `mu` | log |
| `NBI()` | `NegativeBinomial()` | `mu`, `sigma` | log, log |
| `BE()` | `Beta()` | `mu`, `sigma` | logit, logit |
| `BCCG()` | `BCCG()` or `BoxCoxColeGreen()` | `mu`, `sigma`, `nu` | identity, log, identity |
| `BCT()` | `BCT()` or `BoxCoxT()` | `mu`, `sigma`, `nu`, `tau` | identity, log, identity, log |
| `BCPE()` | `BCPE()` or `BoxCoxPowerExponential()` | `mu`, `sigma`, `nu`, `tau` | identity, log, identity, log |
| `TF()` | `TF()` or `StudentT()` | `mu`, `sigma`, `nu` | identity, log, log |
| `PE()` | `PE()` or `PowerExponential()` | `mu`, `sigma`, `nu` | identity, log, log |
| `ZIP()` | `ZIP()` or `ZeroInflatedPoisson()` | `mu`, `sigma` | log, logit |
| `ZINBI()` | `ZINBI()` or `ZeroInflatedNegativeBinomial()` | `mu`, `sigma`, `nu` | log, log, logit |
| `BEZI()` | `BEZI()` or `BetaZeroInflated()` | `mu`, `sigma`, `nu` | logit, log, logit |
| `BEOI()` | `BEOI()` or `BetaOneInflated()` | `mu`, `sigma`, `nu` | logit, log, logit |
| `BEINF()` | `BEINF()` or `BetaInflated()` | `mu`, `sigma`, `nu`, `tau` | logit, logit, log, log |

The distribution conventions are the R conventions, not necessarily those
of a similarly named `torch.distributions` class. In particular:

- `Gamma.sigma` is the coefficient of variation;
- `NegativeBinomial.sigma` satisfies
  `Var(Y) = mu + sigma * mu**2`;
- `Beta.sigma` satisfies
  `Var(Y) = sigma**2 * mu * (1 - mu)`.
- `TF.sigma` is a scale parameter, with
  `Var(Y) = sigma**2 * nu / (nu - 2)` when `nu > 2`.
- `PE.sigma` is the standard deviation for every positive `nu`; `nu=2`
  gives the Normal distribution.

Links are supplied as objects rather than strings:

```r
family_r <- NO(mu.link = "log")
```

```python
from torchgamlss import LogLink, Normal

family = Normal(mu_link=LogLink())
```

The public link classes are `IdentityLink`, `LogLink`, `LogitLink`, and
`InverseLink`.

## Translating inflated and adjusted models

A zero-inflated Poisson model translates parameter by parameter:

```r
fit_r <- gamlss(
  count ~ x + offset(log_exposure),
  sigma.formula = ~ treatment,
  family = ZIP(),
  data = data
)
```

```python
from torchgamlss import GAMLSS, ZIP

model = GAMLSS.from_formula(
    ZIP(),
    {
        "mu": "count ~ x + offset(log_exposure)",
        "sigma": "~ treatment",
    },
    data,
)
fit = model.fit_rs_data(data)
```

The specialized aliases preserve the R parameter names. In particular,
`ZIP.sigma` and `ZINBI.nu` are direct zero-inflation probabilities.
`BEZI.nu` and `BEOI.nu` are direct zero/one probabilities, while `BEINF.nu`
and `BEINF.tau` are positive odds normalized with a reference weight of one
for the continuous beta component.

The generic `gamlss.inf` composition:

```r
dBEInf0to1 <- Inf0to1.d("BE", type.of.Inflation = "Zero&One")
```

maps to:

```python
from torchgamlss import Beta, PointMassFamily

family = PointMassFamily(
    Beta(),
    points=(0.0, 1.0),
    mass_parameter_names=("xi0", "xi1"),
    parameterization="odds",
)
```

For `type.of.Inflation="Zero"` or `"One"`, use one point, one `xi`
parameter, and `parameterization="probability"`. See
[`INFLATED.md`](INFLATED.md) for the exact component probabilities and the
important difference between `BEZI.sigma` and `Beta.sigma`.

## Translating `gamlss.tr`

A fixed left-truncated R family:

```r
NOtr <- trun(par = 0, family = "NO", type = "left")
fit_r <- gamlss(y ~ x, sigma.formula = ~ z, family = NOtr, data = data)
```

maps to a composed Python family:

```python
from torchgamlss import GAMLSS, Normal, TruncatedFamily

family = TruncatedFamily(Normal(), lower=0.0)
model = GAMLSS.from_formula(
    family,
    {"mu": "y ~ x", "sigma": "~ z"},
    data,
)
fit = model.fit_rs_data(data)
```

The bound mapping is `type="left"` to `lower=`, `type="right"` to `upper=`,
and `type="both"` to both arguments. For continuous families the endpoints
belong to the support. For discrete families, as in `gamlss.tr`, both supplied
endpoints are excluded. Thus
`TruncatedFamily(Poisson(), lower=0, upper=6)` supports counts 1 through 5.

Observation-specific R bounds use `varying=TRUE`:

```r
NOtr <- trun(
  par = data$lower,
  family = "NO",
  type = "left",
  varying = TRUE
)
```

and map to fixed one-dimensional tensors:

```python
import torch

lower = torch.as_tensor(data["lower"].to_numpy(), dtype=torch.float64)
family = TruncatedFamily(Normal(), lower=lower)
```

For `type="both"`, the R `par` value is an `n x 2` matrix created with
`cbind(lower, upper)`; Python receives the same columns as separate `lower=`
and `upper=` tensors. These tensors are fixed data rather than learned model
parameters and must remain aligned with the response or prediction rows.
All ten translated families are verified against `gamlss.tr` for scalar and
varying truncation. Normal and Poisson cover left, right, and two-sided cases;
the remaining families cover scalar and varying two-sided cases. Varying
bounds currently require full-batch fitting; mini-batch and streaming fitting
require scalar bounds.

## Translating `gamlss.cens`

A right-censored Weibull model in R:

```r
library(gamlss.cens)
library(survival)

WEIrc <- cens("WEI", type = "right")
fit_r <- gamlss(
  Surv(time, event) ~ x,
  sigma.formula = ~ 1,
  family = WEIrc,
  data = data
)
```

maps to fixed censoring metadata plus a composed family:

```python
import torch

from torchgamlss import CensoredFamily, CensoredResponse, GAMLSS, Weibull

time = torch.as_tensor(data["time"].to_numpy(), dtype=torch.float64)
event = torch.as_tensor(data["event"].to_numpy())
response = CensoredResponse.right(time, event)
family = CensoredFamily(Weibull(), response)

model = GAMLSS.from_formula(
    family,
    {"mu": "time ~ x", "sigma": "~ 1"},
    data,
)
fit = model.fit_rs_data(data)
```

Use `CensoredResponse.left(time, event)` for `type="left"`.
`CensoredResponse.interval(lower, upper)` represents rows known to lie in
`(lower, upper]`; a mixed interval dataset can pass status codes `0`, `1`,
`2`, and `3` directly to `CensoredResponse`. Those codes match the
`survival::Surv(..., type="interval2")` representation.

The response column used by the formula must equal `response.observed` row for
row. Censoring tensors are fixed data, so the current implementation uses
full-batch RS, CG, or L-BFGS rather than mini-batch/streaming fitting. See
[`CENSORING.md`](CENSORING.md) for interval construction and survival
prediction.

## Quantile and centile prediction

R family quantile functions map to one common model API:

| R | TorchGAMLSS |
| --- | --- |
| `qNO()`, `qGA()`, `qBE()` | `model.predict_quantiles_data(...)` |
| `qPO()`, `qNBI()` | `model.predict_quantiles_data(...)` |
| `qBCCG()`, `qBCT()`, `qBCPE()` | `model.predict_quantiles_data(...)` |
| `qTF()` | `model.predict_quantiles_data(...)` |
| `qPE()` | `model.predict_quantiles_data(...)` |
| centile percentages | `model.predict_centiles_data(...)` |

```python
centiles = model.predict_centiles_data(
    new_data,
    centiles=[3, 10, 50, 90, 97],
)
```

Unlike calling one R `q*` function with manually assembled parameters, the
model method predicts every parameter from its own formula before evaluating
the response quantile. `centile_bootstrap_data()` repeats the complete RS or
CG fit and returns pointwise intervals plus max-|t| bands.

## Parameter formulas

R gives the first parameter the main formula and uses named formula arguments
for the others. Python uses one mapping keyed by the family parameter names:

```r
fit_r <- gamlss(
  y ~ x + C(group),
  sigma.formula = ~ z,
  nu.formula = ~ w,
  tau.formula = ~ 1,
  family = BCT(),
  data = data
)
```

```python
from torchgamlss import BCT, GAMLSS

model = GAMLSS.from_formula(
    BCT(),
    {
        "mu": "y ~ x + C(group)",
        "sigma": "~ z",
        "nu": "~ w",
        "tau": "~ 1",
    },
    data,
)
```

Only the first parameter formula contains the response. Every family
parameter must have a formula, even when its predictor is intercept-only.

Formulaic supplies the Wilkinson formula implementation. Common numerical
terms, `x:z`, `x * z`, intercept control, and `C(group)` are available.
Formula syntax is deliberately not assumed to be identical for every advanced
R expression.

### Weights and offsets

For tabular methods, `weights=` can be a column name or array-like object:

```python
fit = model.fit_rs_data(data, weights="weight")
```

Offsets remain standalone formula terms:

```python
{
    "mu": "y ~ x + offset(mu_offset)",
    "sigma": "~ z + offset(sigma_offset)",
}
```

The low-level tensor methods instead accept a weight tensor and a mapping of
parameter-specific offset tensors.

### Missing values and categorical levels

TorchGAMLSS does not silently drop rows containing missing or non-finite
values. Clean or impute them before model construction. New categorical
levels are rejected during prediction rather than being silently mapped to a
reference level.

## Translating `pb()`

`pb()` is represented directly inside a Python formula. Python reserves the
word `lambda`, so use `smoothing_parameter` or the `lambda_` alias.

| R | Python formula |
| --- | --- |
| `pb(x)` | `pb(x)` |
| `pb(x, lambda=12)` | `pb(x, smoothing_parameter=12)` |
| `pb(x, lambda=12)` | `pb(x, lambda_=12)` |
| `pb(x, df=3)` | `pb(x, df=3)` |
| `pb(x, control=pb.control(method="GAIC", k=2))` | `pb(x, method='GAIC', k=2)` |
| `pb(x, control=pb.control(method="GCV", k=2))` | `pb(x, method='GCV', k=2)` |
| `pb(x, control=pb.control(inter=10, start=8))` | `pb(x, inter=10, initial_smoothing_parameter=8)` |

Canonical Python option names are:

- `smoothing_parameter`;
- `degrees_of_freedom`;
- `initial_smoothing_parameter`;
- `smoothing_method`;
- `criterion_penalty`;
- `intervals`, `degree`, and `penalty_order`;
- `name`.

The aliases `lambda_`, `df`, `method`, `k`, and `inter` are accepted in
formulas. Use `penalty_order` for R's `order`.

The current `pb()` scope is one-dimensional P-splines. A `pb()` call must be a
standalone additive term over a simple numeric column. Multiple `pb()` terms
can be attached to one predictor, and different distribution parameters can
contain smooths simultaneously.

The fitted state corresponding to `getSmo()` is available through both the
model and result:

```python
term = model.smooth_terms["mu"]["x"]

term.coefficients
term.smoothing_parameter
fit.smoothing_parameters["mu"]["x"]
fit.smooth_effective_degrees_of_freedom["mu"]["x"]
fit.smoothing_iterations["mu"]["x"]
```

See [`SMOOTHS.md`](SMOOTHS.md) for the tensor-level `PSpline` API.

## Translating `pbc()` and `pbz()`

Periodic P-splines map directly to `pbc()`:

| R | Python formula |
| --- | --- |
| `pbc(x)` | `pbc(x)` |
| `pbc(x, lambda=12, inter=12)` | `pbc(x, lambda_=12, intervals=12)` |
| `pbc(x, df=4)` | `pbc(x, df=4)` |
| `pbc(x, sin=FALSE)` | `pbc(x, sin=False)` |

Torch prediction wraps new values by the fitted period. The stored
`CyclicPSpline` therefore gives identical predictions at `x`, `x+period`, and
`x-period`, including outside the original range.

`pbz()` exposes both its ordinary roughness penalty and its additional
first-difference shrinkage penalty. Supply both lambdas for a fixed RS/CG fit:

```python
"y ~ pbz(x, lambda_=(100000, 50), intervals=20)"
```

or supply LAML starting values and select both jointly:

```python
"y ~ pbz(x, initial_lambda_=(10, 10), intervals=10)"
```

R's `pbz()` activates the second penalty conditionally when a preliminary fit
falls below its EDF limit. Torch reproduces an activated fixed-R fixture, but
its LAML model treats the two declared penalties as jointly active throughout
selection. This distinction is intentional and visible through the two
penalty-indexed smoothing parameters.

## Translating `mgcv` thin-plate smooths

The default isotropic `mgcv` thin-plate basis maps to `tp()`:

| `mgcv` formula | TorchGAMLSS formula |
| --- | --- |
| `s(x, bs="tp")` | `tp(x)` |
| `s(x, z, bs="tp", k=15, m=2)` | `tp(x, z, k=15, m=2)` |
| fixed smoothing parameter | `tp(x, z, lambda_=2.5)` |
| automatic LAML from a chosen start | `tp(x, z, initial_lambda_=1)` |

`tp()` absorbs its sum-to-zero constraint when the formula model is built.
The fixed-lambda term can therefore use RS, CG, L-BFGS, or mini-batch fitting;
automatic selection uses `fit_laml_data()`. The stored training shift, knot
locations, spectral transform, polynomial null space, and penalty are reused
for prediction.

The current dense Torch constructor uses an exact eigendecomposition and a
default cap of 500 unique knot locations. `mgcv` defaults to a larger cap and
uses randomized knot subsampling plus a Lanczos eigensolver. Below the cap the
resulting smoothing and prediction operators agree at floating-point
precision; matching individual basis columns is neither required nor stable
because eigenvector signs and rotations are arbitrary.

## Translating `mgcv` Gaussian-process smooths

| `mgcv` formula | TorchGAMLSS formula |
| --- | --- |
| `s(x, z, bs="gp")` | `gp(x, z)` |
| `s(x, z, bs="gp", k=30, m=c(4, 0.5))` | `gp(x, z, k=30, m=(4, 0.5))` |
| `s(x, z, bs="gp", m=c(2, 0.5, 1.5))` | `gp(x, z, m=(2, 0.5, 1.5))` |
| stationary, `m=c(-3, 0.5)` | `gp(x, z, m=(-3, 0.5))` |
| fixed smoothing parameter | `gp(x, z, lambda_=2.5)` |

The named options `correlation`, `range`, `power`, and `stationary` are an
alternative to `m`.

## Translating `mgcv` adaptive smooths

The one-dimensional adaptive P-spline maps to `ad()`:

| `mgcv` formula | TorchGAMLSS formula |
| --- | --- |
| `s(x, bs="ad")` | `ad(x)` |
| `s(x, bs="ad", k=20, m=5)` | `ad(x, k=20, m=5)` |
| fixed five-component penalty | `ad(x, m=5, lambda_=(a, b, c, d, e))` |
| automatic LAML starts | `ad(x, m=5, initial_lambda_=(a, b, c, d, e))` |
| `s(x, z, bs="ad", k=c(7,6), m=c(3,3))` | `ad(x, z, k=(7,6), m=(3,3))` |

As in `mgcv`, `k` controls the main cubic P-spline dimension and `m` controls
the dimension of the smoother over the local penalty weights. Consequently,
an `m=5` term contributes five coefficient-space penalties and five lambda
coordinates. The sum-to-zero constraint is absorbed during construction.

TorchGAMLSS reproduces the `mgcv::ps` knot expansion, the adaptive penalty
basis, `D' diag(v_j) D` matrices, and linear extrapolation outside the boundary
knots. For two covariates it additionally reproduces the coefficient-grid
second differences in both directions and the scaled mixed derivative. Fixed
fits can use RS, CG, L-BFGS, or mini-batch fitting; automatic multi-lambda terms
use `fit_laml_data()`.

## Translating `mgcv` areal MRF smooths

The graph slice accepts either zero-based integer codes with explicit edges or
categorical labels with a named adjacency mapping:

| `mgcv` formula/input | TorchGAMLSS formula/input |
| --- | --- |
| `s(region, bs="mrf", xt=list(nb=nb))` | `mrf(region, edges=edges, area_count=n)` |
| named factor plus `xt=list(nb=nb)` | `mrf(region, adjacency=neighbors)` |
| `xt=list(polys=polygons)` | `mrf(region, polygons=polygons)` |
| `xt=list(penalty=S)` | `mrf(region, penalty=S)` |
| `s(region, bs="mrf", k=6, xt=list(nb=nb))` | `mrf(region, edges=edges, area_count=n, k=6)` |
| fixed graph penalty | `mrf(region, edges=edges, lambda_=a)` |
| REML/LAML graph penalty | `mrf(region, edges=edges, initial_lambda_=a)` |

Each edge contributes `(beta_a-beta_b)^2`, exactly producing the `mgcv`
neighbour-list Laplacian. TorchGAMLSS absorbs the empirical intercept
constraint and stores the mapping needed for region-level prediction. An
`area_count` larger than the observed maximum can reserve unobserved regions
whose values are informed through graph neighbours.

For categorical data, adjacency keys define the factor-level order and values
list neighboring labels. The fitted encoder stores that order for prediction,
including graph levels absent from the training observations. `nb=` is an
alias for `adjacency=`. Labelled edge pairs are also accepted when their order
is declared explicitly with `levels=(...)`.

A supplied penalty replaces edge/adjacency construction and must be square,
finite, symmetric, positive semidefinite, and ordered exactly like the region
codes or declared `levels`. Formula matrices are nested numeric literals;
direct use accepts tensors and array-like matrices through
`graph_penalty=`. The same matrix supports full rank or `k`-truncated natural
parameterization.

Polygon mappings use region labels as keys. Each value is either one sequence
of `(x, y)` vertices or a sequence of polygon components. Matching
`mgcv::pol2nb`, two regions are neighbors when any vertex pair is exactly
equal; corner-only contact counts, repeated closing vertices are harmless,
and no coordinate tolerance or general segment-intersection rule is applied.
For noisy GIS coordinates, normalize/snap boundaries before construction.

Supplying `k < area_count` reproduces the `nat.param(type=0)` low-rank
construction and retains the least-penalized graph coordinates. Choose `k` so
that the truncation does not split an exactly repeated eigenvalue; otherwise
the retained subspace is not uniquely defined across numerical libraries and
TorchGAMLSS raises an explicit error.

Explicit edge lists and polygon-derived pairs are normalized as undirected, so
reversed duplicates do not change the penalty. Reading shapefiles or repairing
invalid geometries remains the caller's responsibility; the core deliberately
does not require a heavyweight GIS dependency.

## Translating `mgcv::te()` and `mgcv::ti()`

TorchGAMLSS formula tensor terms use equally spaced P-spline marginals and
support fixed or jointly LAML-selected smoothing parameters:

| `mgcv` concept | TorchGAMLSS formula |
| --- | --- |
| automatic full tensor surface | `te(x, z)` |
| automatic pure tensor interaction | `ti(x, z)` |
| fixed tensor lambdas | `te(x, z, lambda_=(2, 8))` |
| LAML starting lambdas | `te(x, z, initial_lambda_=(2, 8))` |
| marginal basis sizes | `intervals=(6, 4)` |
| named contribution | `name='surface'` |

`te()` contains the complete surface and absorbs a global sum-to-zero
constraint when constructed from a formula. `ti()` removes the marginal
main-effect directions, so include the desired lower-order terms explicitly:

```python
formulas = {
    "mu": "y ~ x + z + ti(x, z, intervals=(6, 4))",
    "sigma": "~ 1",
}
model = GAMLSS.from_formula(Normal(), formulas, data)
fit = model.fit_laml_data(data)
```

`fit_laml_data()` selects all automatic scalar and tensor lambdas jointly for
the current Normal location-scale slice. Formula `te()`/`ti()` also works
through RS, CG, L-BFGS, or mini-batch Adam when `lambda_=` fixes each margin.
RS and CG use the generic constrained solver for the tensor update and retain
the GAMLSS-compatible scalar solver for `pb()`. See
[`TENSOR_SMOOTHS.md`](TENSOR_SMOOTHS.md).

## Translating `gamlssMX()`

R supplies one formula or list of formulas for the component models and an
optional `pi.formula`. TorchGAMLSS makes every component and mixing predictor
explicit:

```r
fit_r <- gamlssMX(
  y ~ x,
  pi.formula = ~ z,
  family = NO,
  K = 2,
  data = data
)
```

```python
from torchgamlss import FiniteMixture, GAMLSS, Normal

family = FiniteMixture([Normal(), Normal()])
model = GAMLSS.from_formula(
    family,
    {
        "component_1_mu": "y ~ x",
        "component_1_sigma": "~ 1",
        "component_2_mu": "~ x",
        "component_2_sigma": "~ 1",
        "mixing_1": "~ z",
    },
    data,
)
fit = model.fit_mixture_data(data)
```

`mixing_1` is the log-odds of component 1 against reference component 2. With
three components, `mixing_1` and `mixing_2` both use component 3 as reference.
Normalized probabilities are returned by
`family.component_weights(model.predict_data(data))`.

| `gamlss.mx` | TorchGAMLSS |
| --- | --- |
| `K` | number of families passed to `FiniteMixture` |
| `prob` | `initial_parameters={"mixing_1": log(pi_1 / pi_K), ...}` |
| `pi.formula` | formulas for `mixing_1`, ..., `mixing_{K-1}` |
| `MX.control(cc=...)` | `MixtureControl(tolerance=...)` |
| `MX.control(n.cyc=...)` | `MixtureControl(max_iterations=...)` |
| `fit$G.deviance` | `fit.global_deviance` |
| `fit$post.prob` | `fit.posterior_probabilities` |
| `fit$prob` | `family.component_weights(parameters)` |

TorchGAMLSS uses deterministic response partitions for initialization instead
of `gamlssMX()`'s seeded random subsamples. Its M-step jointly optimizes the
expected complete-data objective with Torch L-BFGS. Final likelihood and
parameters are parity targets; EM and inner-optimizer iteration counts need
not match.

See [`MIXTURES.md`](MIXTURES.md) for shared parameters, label ordering,
diagnostics, and current restrictions.

## Fitting algorithm mapping

| R | TorchGAMLSS |
| --- | --- |
| `method=RS()` | `model.fit_rs_data(...)` |
| `method=CG()` | `model.fit_cg_data(...)` |
| `mgcv` REML/LAML smoothing selection | `model.fit_laml_data(...)` |
| `gamlssMX()` | `model.fit_mixture_data(...)` |
| no direct equivalent | `model.fit_data(...)` using Torch L-BFGS |

The methods without the `_data` suffix are the low-level tensor equivalents:
`fit_rs()`, `fit_cg()`, `fit_laml()`, and `fit()`.

RS and CG support fixed, ML, target-EDF, GAIC, and GCV smoothing-parameter
selection. The L-BFGS path requires fixed smoothing parameters.

### Control mapping

| R control | `RSControl` | `CGControl` | Notes |
| --- | --- | --- | --- |
| `gamlss.control(c.crit=...)` | `outer_tolerance` | `outer_tolerance` | Outer deviance tolerance |
| `gamlss.control(n.cyc=...)` | `max_outer_iterations` | `max_outer_iterations` | Outer cycle limit |
| `glim.control(cc=...)` | `inner_tolerance` | `inner_tolerance` | Inner deviance tolerance |
| `glim.control(cyc=...)` | `max_inner_iterations` | `max_inner_iterations` | Inner cycle limit |
| `glim.control(bf.tol=...)` | `backfitting_tolerance` | `backfitting_tolerance` | CG performs one additive pass per joint update |
| `glim.control(bf.cyc=...)` | `max_backfitting_iterations` | no direct option | R CG also requests one additive pass |
| all four `*.step` equal | `step` | parameter-specific fields | RS currently exposes one shared step |
| `mu.step` | shared `step` | `mu_step` | |
| `sigma.step` | shared `step` | `sigma_step` | |
| `nu.step` | shared `step` | `nu_step` | |
| `tau.step` | shared `step` | `tau_step` | |
| `autostep` | `autostep` | `autostep` | |
| `gd.tol` | `deviance_tolerance` | `deviance_tolerance` | Allowed deviance increase |
| `trace`, `glm.trace`, `bf.trace` | no equivalent | no equivalent | No iterative console tracing yet |

TorchGAMLSS additionally exposes numerical tolerances and limits for ML
smoothing updates, target-EDF root finding, and GAIC/GCV optimization:

```python
control = RSControl(
    smoothing_tolerance=1e-7,
    max_smoothing_iterations=50,
    edf_tolerance=1.220703125e-4,
    max_edf_iterations=1000,
    criterion_tolerance=1e-8,
    max_criterion_iterations=100,
)
```

The same fields are available on `CGControl`.

## Starting values

R-compatible family defaults are used automatically by `fit_rs_data()` and
`fit_cg_data()`. Override selected parameters on the response-parameter
scale:

```python
fit = model.fit_rs_data(
    data,
    initial_parameters={
        "mu": "mu_start",
        "sigma": 0.5,
    },
)
```

A value may be a scalar, an observation-length array, or, for formula methods,
a column name. These are parameter values such as positive `sigma`, not link
predictors or coefficient starts.

## Accessing fitted results

| R fitted object | TorchGAMLSS |
| --- | --- |
| `fit$converged` | `fit.converged` |
| `fit$iter` | `fit.outer_iterations` |
| `deviance(fit)` or `fit$G.deviance` | `fit.global_deviance` |
| `-as.numeric(logLik(fit))` | `fit.negative_log_likelihood` |
| `fit$df.fit` | `fit.effective_degrees_of_freedom` |
| `fit$mu.df` | `fit.parameter_effective_degrees_of_freedom["mu"]` |
| `coef(fit, what="mu")` | `model.coefficients["mu"]` |
| `fitted(fit, what="mu")` | `model.predict_data(data)["mu"]` |
| `getSmo(fit, parameter="mu", which=1)` | `model.smooth_terms["mu"][term_name]` and the smooth fields on `fit` |

Formula column names can be paired with the linear coefficient tensor:

```python
names = model.formula_column_names["mu"]
values = model.coefficients["mu"].detach().cpu().tolist()
mu_coefficients = dict(zip(names, values))
```

RS and CG result objects also expose:

```python
fit.deviance_history
fit.inner_iterations
fit.backfitting_iterations
fit.smoothing_parameters
fit.smooth_effective_degrees_of_freedom
fit.parameter_effective_degrees_of_freedom
```

## Prediction and term decomposition

Response-scale fitted parameters:

```python
parameters = model.predict_data(new_data)
mu = parameters["mu"]
sigma = parameters["sigma"]
```

Link-scale predictors:

```python
eta = model.predict_data(new_data, type="link")
```

Individual linear, smooth, and offset contributions:

```python
terms = model.predict_data(new_data, type="terms")
mu_terms = terms["mu"]

mu_terms.linear
mu_terms.smooth
mu_terms.offset
mu_terms.total
```

`mu_terms.total` reconstructs `eta["mu"]` up to floating-point rounding.
Stored P-spline knots and smoothing parameters are reused for new data.
Exact R extrapolation behavior outside the fitted covariate range has not yet
been established.

See [`PREDICTION.md`](PREDICTION.md) for the complete interface.

## Diagnostics, residuals, and inference

For a linear model:

```python
diagnostics = model.diagnostics_data(data, weights="weight")

diagnostics.log_likelihood
diagnostics.global_deviance
diagnostics.aic
diagnostics.aicc
diagnostics.gaic(3)
diagnostics.sbc
```

For a model with smooth terms, pass the fitted EDF:

```python
diagnostics = model.diagnostics_data(
    data,
    weights="weight",
    degrees_of_freedom=fit.effective_degrees_of_freedom,
)
```

Quantile residuals correspond to the R quantile-residual workflow:

```python
residuals = model.quantile_residuals_data(data)
```

For discrete families, pass a seeded `torch.Generator` or explicit uniforms
when reproducibility across languages matters.

The four-panel `plot.gamlss()` diagnostic has a direct formula-data method:

```python
diagnostic_plot = model.plot_data(data, x_variable="age")
diagnostic_plot.figure.show()
```

Use `time_series=True` to replace the first two panels with residual ACF and
PACF. Summary statistics are returned in `diagnostic_plot.summary` rather than
printed.

The worm-plot workflow maps to `wp_data()`:

```r
wp(fit)
wp(fit, xvar = age, n.inter = 4, overlap = 0)
```

```python
global_worm = model.wp_data(data)
age_worms = model.wp_data(
    data,
    x_variable="age",
    n_intervals=4,
    overlap=0,
)
```

The R return values `classes` and `coef` are available as
`age_worms.intervals` and `age_worms.coefficients`. The standalone
`worm_plot(residuals, ...)` corresponds to `wp(resid=residuals, ...)`.

Bucket plots map to `bp_data()`:

```r
bp(fit, type = "moment", no.bootstrap = 99)
bp(fit, type = "centile.tail", xvar = age, n.inter = 4)
```

```python
moment_bucket = model.bp_data(
    data,
    kind="moment",
    bootstrap_replicates=99,
)
tail_buckets = model.bp_data(
    data,
    kind="centile.tail",
    x_variable="age",
    n_intervals=4,
)
```

The standalone `bucket_plot(residuals, ...)` accepts arbitrary residuals and
optional prior weights. Numerical statistics are available in each returned
panel instead of being hidden behind the plotting side effect.

Joint observed-Hessian Wald inference is available for models without smooth
terms:

```python
inference = model.inference_data(data, weights="weight")
coefficient_table = inference.to_dataframe()
covariance = inference.covariance_matrix
```

For a fitted additive model, the R-compatible conditional calculation holds
the smooth contributions fixed and infers only the linear coefficients:

```python
inference = model.inference_data(
    data,
    weights="weight",
    conditional_on_smooths=True,
    degrees_of_freedom=effective_observations
    - fit.effective_degrees_of_freedom,
)
```

This corresponds to `vcov.gamlss(type="all")` and
`summary.gamlss(type="vcov")`. It excludes uncertainty in the spline
coefficients and smoothing parameters. Use the separate joint penalized API
below for fixed-lambda spline-coefficient uncertainty.

Pointwise uncertainty for the smooth contributions corresponds to the
`se.fit=TRUE` term calculation in R:

```python
import torch

smooth_curves = model.smooth_inference_data(data, weights="weight")
mu_x = smooth_curves["mu"]["x"]
mu_x_table = mu_x.to_dataframe()
```

The intervals are conditional on the fitted `lambda` and use normal critical
values. TorchGAMLSS additionally exposes the implied full within-curve
covariance and can construct a conditional simultaneous band:

```python
covariance = mu_x.covariance_matrix
band = mu_x.simultaneous_confidence_band(
    generator=torch.Generator().manual_seed(2026),
)
```

The covariance and band extend the same fixed-`lambda` calculation; R parity
fixtures directly compare its diagonal (the pointwise variances). The band
does not account for smoothing-parameter selection uncertainty.

For several smooths, TorchGAMLSS can assemble the complete expected
penalized-information system:

```python
joint_analytic = model.smooth_joint_inference_data(
    data,
    weights="weight",
    new_data=new_data,
)
cross_covariance = joint_analytic.covariance_block(
    ("mu", "x"),
    ("sigma", "z"),
)
coefficient_covariance = joint_analytic.coefficient_covariance_matrix
joint_bands = joint_analytic.simultaneous_confidence_bands(
    generator=torch.Generator().manual_seed(2026),
)
```

Spline null spaces are constrained using the same working-weight
identifiability implied by `gamlss.pb()`. For one Normal `pb()` term, R
fixtures reconstruct and compare the complete coefficient and curve
covariance. Cross-smooth and cross-parameter blocks are a TorchGAMLSS
extension, conditional on the fitted lambdas.

TorchGAMLSS provides an explicit parametric-bootstrap path when lambda
selection uncertainty matters:

```python
bootstrap = model.smooth_bootstrap_data(
    data,
    weights="weight",
    replicates=999,
    algorithm="rs",
    generator=torch.Generator().manual_seed(2026),
)
mu_x_bootstrap = bootstrap["mu"]["x"]
```

Every replicate simulates from the fitted family and reruns the selected
complete estimator. RS and CG repeat their available `pb()` lambda updates.
Fixed-lambda `te()`/`ti()` models use the same workflow and store one lambda
column per marginal penalty; those columns have zero variance. For an
automatic tensor model fitted by LAML, pass `algorithm="laml"` and
`control=LAMLControl()` to repeat joint scalar/tensor selection in every
successful sample. This is a TorchGAMLSS extension rather than a claim of
direct `gamlss` output parity; the underlying fit and conditional variance
remain covered by the R fixtures.

Whole-model LAML uses implicit-function outer gradients and Hessians by
default, matching the outer-derivative strategy used by `mgcv`. Set
`LAMLControl(outer_derivative_method="finite_difference")` only to audit
against the original profile-difference implementation.

The low-level `fit_gamlss_laml()` API can condition on a fixed distribution
parameter by pairing an `n x 0` design with its link-scale offset. This is used
for direct Beta parity with `mgcv::betar(theta=...)`; regular Beta formula
models estimate both `mu` and `sigma` predictors.

Use `smooth_joint_bootstrap_data()` when several fitted smooths must remain
aligned within each replicate:

```python
joint = model.smooth_joint_bootstrap_data(
    data,
    weights="weight",
    replicates=999,
    generator=torch.Generator().manual_seed(2026),
)
mu_sigma_covariance = joint.covariance_block(
    ("mu", "x"),
    ("sigma", "z"),
)
joint_bands = joint.simultaneous_confidence_bands()
```

This exposes empirical covariance across curve points and selected `lambda`
values and calibrates a single max-|t| band over several smooth terms.

The same aligned result supports derived quantities:

```python
difference = joint.difference(("mu", "x"), ("sigma", "x"))
slope = joint.derivative(("mu", "x"))
peak = difference.extremum()
crossing = difference.crossing(level=0.0)
```

These are TorchGAMLSS extensions built from the simulate-and-refit
distribution, not direct translations of an R `gamlss` return object.

See [`DIAGNOSTICS.md`](DIAGNOSTICS.md) and
[`INFERENCE.md`](INFERENCE.md).

## Torch-native mini-batch fitting

Large fixed-lambda designs can use Adam mini-batches:

```python
import torch
from torchgamlss import MiniBatchControl

fit = model.fit_minibatch_data(
    data,
    validation_data=validation_data,
    weights="weight",
    control=MiniBatchControl(
        batch_size=2048,
        epochs=100,
        learning_rate_decay=0.99,
        validation_patience=5,
    ),
    generator=torch.Generator().manual_seed(2026),
)
```

This is a TorchGAMLSS extension rather than an R `gamlss` algorithm
translation. It optimizes the same fixed-lambda weighted penalized likelihood
with an unbiased row-sampled likelihood gradient. RS, CG, and L-BFGS remain
the numerical-reference paths. A fixed holdout can drive out-of-sample early
stopping and best-state restoration. See [`MINIBATCH.md`](MINIBATCH.md).

For data that should not reside completely in memory, construct a Torch
`Dataset` that returns the response, per-parameter design rows, and optional
weights or predictor inputs. Wrap it in a `DataLoader` and call
`model.fit_minibatch_loader()`. This streaming path is also a TorchGAMLSS
extension; R formula encoding is not performed lazily.

## Low-level tensor API

Advanced Torch workflows can bypass formulas:

```python
import torch
from torchgamlss import GAMLSS, Normal

response = torch.as_tensor(y, dtype=torch.float64)
design = {
    "mu": torch.column_stack((torch.ones_like(x), x)),
    "sigma": torch.ones((x.numel(), 1), dtype=torch.float64),
}
model = GAMLSS(Normal(), {"mu": 2, "sigma": 1})
fit = model.fit_rs(response, design)
```

Every parameter receives its own design matrix. Offsets and smooth covariates
are mappings keyed by parameter, matching the structure produced by
`prepare_formula_data()`.

## Numerical compatibility is not iteration identity

The translated RS and CG equations match the pinned R versions, but some
numerical paths intentionally use different primitives:

- Torch linear algebra replaces `lm.wfit`;
- target EDF uses log-scale root finding rather than R `uniroot()` on
  `lambda`;
- GAIC and GCV use bounded Brent minimization on `log(lambda)` rather than
  `nlminb()` on `lambda`;
- TorchGAMLSS keeps coefficients synchronized during CG step halving, while
  an R edge path can leave stored coefficients out of sync with fitted
  predictors.

Consequently, convergence-cycle and optimizer iteration counts can differ
even when the selected smoothing parameter, fitted predictors, deviance, and
effective degrees of freedom agree. The committed parity tests compare the
appropriate final quantities with explicit tolerances.

## Current non-equivalences

TorchGAMLSS is pre-alpha and currently covers a focused subset of R `gamlss`.
Important exclusions include:

- response families outside the currently documented base and composed
  family catalog;
- smoothers other than the implemented `pb()`, `pbc()`, `pbz()`, one- and
  two-dimensional `ad()`, full-rank `mrf()`, `tp()`, `gp()`, and P-spline
  `te()`/`ti()` slices;
- transformed smooth covariates and tensor LAML beyond the standard Normal
  location-scale, Poisson log-mean, NBI mean/dispersion, Gamma mean/CV, and
  Beta mean/dispersion, Student-t location/scale/shape, BCCG
  location/scale/shape, BCT location/scale/skewness/tail-shape, and BCPE
  location/scale/skewness/kurtosis, PE location/scale/shape, and uncensored GG
  positive-location/scale/shape, uncensored IG mean/dispersion, uncensored
  LOGNO mean-log/scale, and uncensored WEI scale/shape families;
- automatic missing-value row removal;
- profile-likelihood and robust covariance workflows;
- nonparametric and cluster bootstrap intervals;
- graphical diagnostics beyond the current four-panel residual plot;
- exact P-spline extrapolation parity outside the training range;
- automatic smoothing selection and neural predictors inside finite-mixture
  EM M-steps.

When translating an existing analysis, first reproduce the family,
parameter formulas, weights, offsets, starting values, algorithm, and control
tolerances. Then compare fitted parameter vectors and global deviance before
porting downstream inference or diagnostics.
