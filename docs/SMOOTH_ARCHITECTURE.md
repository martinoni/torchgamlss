# Generic smooth architecture

TorchGAMLSS should combine the distributional scope of GAMLSS with the
basis--penalty architecture and whole-model smoothing selection developed for
general smooth models. It should not attempt to clone every `mgcv` feature.

The first implementation rule is backward compatibility: the existing
`PSpline`, local ML/EDF/GAIC/GCV selection, RS/CG fits, R parity fixtures, and
fixed-lambda inference remain supported throughout the migration.

## Current limitation

`SmoothTerm` already separates a smooth from the model and fitter. Its original
contract nevertheless encodes the assumptions of `gamlss::pb()`:

- one covariate tensor;
- one square-root difference penalty `D`;
- one smoothing parameter;
- no explicit coefficient constraints.

The current objective is

```text
lambda * ||D beta||^2
```

which is equivalent to

```text
beta.T @ (lambda * S) @ beta,  where S = D.T @ D.
```

The second form is the canonical representation for the generic architecture.
It naturally extends to

```text
beta.T @ (sum_j lambda_j * S_j) @ beta.
```

Tensor products, adaptive smooths, shrinkage penalties, structured random
effects, and global Laplace approximate marginal likelihood (LAML) selection
all require that extension.

## Term contract

The public term-level concepts are:

```python
design = term.design(covariates)
penalties = term.penalty_matrices()
constraints = term.constraints(covariates)
prediction_design = term.predict_design(new_covariates)
lambdas = term.smoothing_parameters
```

Each `S_j` returned by `penalty_matrices()` is an unscaled, symmetric
positive-semidefinite matrix in coefficient space. `constraints()` returns a
matrix `C` defining `C @ beta = 0`. Constraints will be imposed by a null-space
reparameterization rather than by adding a numerically large penalty.

During the compatibility transition:

- `basis()` remains the implementation hook for `PSpline`;
- `penalty_matrix()` continues to return its difference-penalty root `D`;
- scalar `smoothing_parameter` remains available;
- the generic methods delegate to those legacy methods.

## Architectural layers

The implementation is separated into five layers.

1. **Term construction** creates design, penalty, constraint, and prediction
   mappings without fitting a response.
2. **Penalized coefficient solving** consumes arbitrary design blocks,
   coefficient-space penalties, and constraints.
3. **Smoothness selection** treats `rho_j = log(lambda_j)` as a whole-model
   vector rather than updating one working smoother in isolation.
4. **Formula construction** maps current `pb()`, `te()`, and `ti()` syntax,
   plus future generic `s()` and additional term constructors, to term
   objects.
5. **Execution backends** choose dense, chunked, discretized, CPU, or CUDA
   operations without changing the statistical model.

This separation prevents tensor products, LAML, and large-data execution from
becoming special cases inside the RS or CG loops.

## Staged delivery

### 12A — representation without behavior changes

- expose the generic contract on `SmoothTerm`;
- verify `PSpline.penalty_matrices()[0] == D.T @ D`;
- retain all existing R parity and public scalar-lambda results.

### 12B — generic penalized solver

Implementation status: complete on `agent/generic-penalized-solver`.

- accept multiple fixed penalties per term;
- validate symmetry, positive semidefiniteness, rank, dtype, and device;
- impose linear constraints through null-space reparameterization;
- report term and penalty-level effective degrees of freedom;
- retain the current square-root augmented least-squares path for `pb()`
  parity.

### 12C — whole-model LAML prototype

The first prototype is complete locally on `agent/laml-prototype`. It uses
existing one-dimensional P-splines and a comparable Gaussian location-scale
model. For a trial vector `rho`, it does the following:

1. converge the penalized coefficient fit;
2. form the joint observed information across all distribution parameters;
3. evaluate the Laplace approximate marginal likelihood using generalized
   determinants for rank-deficient penalties;
4. update all free `rho` values jointly;
5. expose gradients, Hessian conditioning, boundary status, and convergence.

Autograd can supply likelihood derivatives, but it is not a substitute for a
stable outer algorithm. Differentiating through an arbitrary number of RS/CG
iterations is not the primary implementation route. The prototype matches
`mgcv` for an overlapping model and the current GAMLSS path for fixed lambdas.
The tensor branch now connects this kernel to `GAMLSS.fit_laml()` and formula
`fit_laml_data()`, assembles scalar and tensor penalties automatically, and
matches a direct two-penalty `mgcv::te()` REML fixture.

The integrated branch now obtains coefficient sensitivities from the
converged penalized score by the implicit function theorem. Its default outer
gradient is analytic, including the autograd third-order contraction required
by the information determinant. The outer Hessian uses second-order implicit
coefficient sensitivities and exact autograd partials through fourth order;
the original profile-objective finite differences remain an explicit audit
fallback.

`LAML` is the generic name in the implementation. A `REML` alias should only be
advertised where its fixed-effect and scale interpretation is well defined.

### 12D — richer terms

Implementation status: tensor-product and random-effect portions are complete
in their separate sibling worktrees; remaining term families are pending.

- [x] tensor-product smooth with one penalty per marginal direction;
- [x] tensor interaction with explicit main-effect separation;
- [x] fixed-lambda formula construction plus L-BFGS/mini-batch execution;
- [x] classical RS/CG integration for fixed multiply penalized terms;
- [x] whole-model LAML selection for each tensor marginal penalty;
- [x] random intercept and slope terms with full-rank ridge penalties,
  complete in the sibling `agent/random-effect-terms` worktree;
- [x] cyclic P-splines with circular differences and periodic prediction;
- [x] sum-to-zero constraints and shrinkage/double penalties for `pbz()`;
- [x] isotropic low-rank thin-plate regression splines with absorbed
  centering, prediction mapping, LAML/bootstrap, and CUDA execution;
- [x] one-dimensional adaptive P-splines with a low-rank penalty basis and
  jointly selected local roughness components;
- [x] two-dimensional adaptive tensor P-splines with directional and
  mixed-derivative local penalty components;
- [x] full-rank areal MRF smooths with explicit graph edges and a Laplacian
  penalty;
- [x] low-rank MRF natural parameterization with reproducible eigenspace
  truncation and unobserved-region support;
- [x] textual/factor MRF levels and named adjacency mappings with stable
  train/prediction encoding;
- [x] user-supplied positive-semidefinite MRF penalty matrices in full and
  natural low-rank parameterizations;
- [x] polygon-derived MRF adjacency with exact shared-vertex `mgcv::pol2nb`
  semantics and multiple region components;
- [x] low-rank Gaussian-process smooths with fixed correlation range,
  absorbed centering, and direct `mgcv` REML parity.

### 12E — structured large-data backend

The large-data route is not synonymous with stochastic Adam. It will:

- evaluate marginal bases at unique or discretized values;
- retain observation-to-basis index vectors;
- aggregate changing working weights and responses by index;
- calculate structured crossproducts without materializing dense full-data
  design matrices;
- benchmark dense CPU, dense CUDA, and discretized CPU/CUDA paths.

The low-level design, crossproducts, solver, and opt-in RS integration are
described in [`DISCRETIZATION.md`](DISCRETIZATION.md) with CPU benchmarks. CG
and LAML integration and CUDA measurements remain open.

GPU execution is selected by measured workload. For modest basis dimensions,
dense factorizations can remain latency- or memory-bandwidth-bound and may be
faster on CPU.

### 12F — inference and diagnostics

- covariance of estimated log smoothing parameters from the LAML Hessian;
- unconditional coefficient and smooth covariance;
- smoothing-uncertainty-aware information criteria;
- basis-dimension checks;
- concurvity, rank, and conditioning diagnostics.

## Validation gates

A vertical slice is supported only when it includes:

- deterministic CPU float64 tests;
- CUDA coverage where the operation has a CUDA backend;
- gradient checks for differentiable criteria;
- invariance to covariate rescaling for tensor products;
- fitted-value and criterion comparisons with `mgcv` for overlapping models;
- unchanged `gamlss` parity for `pb()` compatibility;
- numerical tests near rank deficiency and extreme smoothing parameters;
- benchmark evidence before claiming a large-data or GPU advantage.

## Primary references

- Wood, Pya, and Säfken (2016), *Smoothing parameter and model selection for
  general smooth models*, <https://doi.org/10.1080/01621459.2016.1180986>.
- `mgcv::gam()` documentation:
  <https://stat.ethz.ch/R-manual/R-devel/library/mgcv/html/gam.html>.
- `mgcv::bam()` documentation:
  <https://stat.ethz.ch/R-manual/R-devel/library/mgcv/html/bam.html>.
- `mgcv` smooth constructor documentation:
  <https://stat.ethz.ch/R-manual/R-devel/library/mgcv/html/smooth.construct.html>.
- `mgcv` tensor-product documentation:
  <https://stat.ethz.ch/R-manual/R-devel/library/mgcv/html/te.html>.
