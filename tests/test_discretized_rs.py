import numpy as np
import pandas as pd
import pytest
import torch

from torchgamlss import BCT, GAMLSS, ZIP, Gamma, Normal, Poisson, RSControl

FORMULAS = (
    "w + pb(x, lambda_=5)",
    "w + pb(x)",
    "pb(x, df=4)",
    "pb(x, method='GAIC')",
    "pb(x, method='GCV')",
    "w + te(x, z, lambda_=(1, 2), intervals=(4, 5)) + pb(v)",
    "x + z + ti(x, z, lambda_=(1, 2), intervals=(4, 4))",
    "pbz(x, lambda_=(5, 1), intervals=8) + pbc(v, lambda_=2)",
    "tp(x, z, k=12, lambda_=1) + pb(v, lambda_=3)",
    "gp(x, z, k=12, lambda_=1)",
    "mrf(g, edges=((0, 1), (1, 2), (2, 3)), lambda_=1) + pb(x)",
)


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    generator = np.random.default_rng(12)
    count = 500

    def covariate() -> np.ndarray:
        return generator.integers(0, 25, count) / 24

    frame = pd.DataFrame({name: covariate() for name in ("x", "z", "v")})
    frame["g"] = generator.integers(0, 4, count)
    frame["w"] = generator.normal(size=count)
    frame["o"] = 0.1 * generator.normal(size=count)
    effect = (
        np.sin(6 * frame.x) * frame.z
        + 0.3 * np.cos(5 * frame.v)
        + 0.2 * frame.w
    )
    frame["y"] = effect + np.exp(-1 + 0.5 * frame.v) * generator.normal(size=count)
    frame["counts"] = generator.poisson(np.exp(0.5 + effect)).astype(float)
    frame["positive"] = generator.gamma(5, np.exp(effect) / 5)
    # Heavy tails keep the BCT tail parameter identifiable.
    frame["heavy"] = np.exp(0.2 * effect) * np.exp(
        0.08 * generator.standard_t(4, count)
    )
    frame["case_weight"] = generator.integers(0, 3, count).astype(float)
    return frame


def _fit(family, formulas, data, **kwargs):
    models = []
    fits = []
    for discretize in (False, True):
        model = GAMLSS.from_formula(family, formulas, data)
        fits.append(
            model.fit_rs_data(
                data, control=RSControl(discretize=discretize), **kwargs
            )
        )
        models.append(model)
    return models, fits


def _assert_same_fit(models, fits, data, tolerance):
    dense, structured = fits
    assert structured.converged == dense.converged
    assert structured.outer_iterations == dense.outer_iterations
    assert structured.inner_iterations == dense.inner_iterations
    assert structured.backfitting_iterations == dense.backfitting_iterations
    assert structured.global_deviance == pytest.approx(
        dense.global_deviance, rel=1e-8
    )
    assert structured.effective_degrees_of_freedom == pytest.approx(
        dense.effective_degrees_of_freedom, rel=tolerance
    )
    with torch.no_grad():
        expected = models[0].predict_data(data)
        actual = models[1].predict_data(data)
    for name in expected:
        torch.testing.assert_close(
            actual[name], expected[name], rtol=tolerance, atol=tolerance
        )


@pytest.mark.parametrize("formula", FORMULAS)
def test_discretized_rs_reproduces_dense_iterations(formula, data):
    formulas = {"mu": f"y ~ {formula}", "sigma": "~ pb(v, lambda_=20)"}
    models, fits = _fit(Normal(), formulas, data)
    # Criterion minimizers stop within a flat neighborhood of the optimum.
    tolerance = 1e-5 if "method=" in formula else 1e-8
    _assert_same_fit(models, fits, data, tolerance)
    for parameter, terms in models[0].smooth_terms.items():
        for name, term in terms.items():
            assert models[1].smooth_terms[parameter][
                name
            ].smoothing_parameters == pytest.approx(
                term.smoothing_parameters, rel=1e-3 if "method=" in formula else 1e-6
            )


@pytest.mark.parametrize(
    ("family", "response"),
    (
        (Poisson, "counts"),
        (ZIP, "counts"),
        (Gamma, "positive"),
        (BCT, "heavy"),
    ),
)
def test_other_families_weights_and_offsets(family, response, data):
    formulas = {name: "~ 1" for name in family().parameter_names}
    formulas["mu"] = f"{response} ~ w + pb(x) + pb(z, lambda_=4) + offset(o)"
    models, fits = _fit(family(), formulas, data, weights="case_weight")
    _assert_same_fit(models, fits, data, 1e-7)


def test_rounding_continuous_covariates_approaches_the_dense_fit(data):
    generator = np.random.default_rng(3)
    x = generator.random(3_000)
    frame = pd.DataFrame(
        {"x": x, "y": np.sin(6 * x) + 0.3 * generator.normal(size=3_000)}
    )
    formulas = {"mu": "y ~ pb(x, lambda_=1)", "sigma": "~ 1"}
    means = []
    for control in (
        RSControl(),
        RSControl(discretize=True),
        RSControl(discretize=True, max_values=20),
        RSControl(discretize=True, max_values=400),
    ):
        model = GAMLSS.from_formula(Normal(), formulas, frame)
        model.fit_rs_data(frame, control=control)
        with torch.no_grad():
            means.append(model.predict_data(frame)["mu"])
    exact, coarse, fine = (
        float((value - means[0]).abs().max()) for value in means[1:]
    )
    assert exact < 1e-8
    assert fine < coarse
    # The pointwise standard error of this fit is about 0.02.
    assert fine < 5e-3


def test_dense_basis_is_not_built(data, monkeypatch):
    model = GAMLSS.from_formula(
        Normal(), {"mu": "y ~ pb(x, lambda_=5)", "sigma": "~ 1"}, data
    )
    prepared = model.prepare_formula_data(data, include_response=True)
    term = model.smooth_terms["mu"]["x"]
    rows = []
    original = type(term).basis

    def recorded(self, covariate):
        rows.append(covariate.shape[0])
        return original(self, covariate)

    monkeypatch.setattr(type(term), "basis", recorded)
    model.fit_rs(
        prepared.response,
        prepared.design_matrices,
        smooth_covariates=prepared.smooth_covariates,
        control=RSControl(discretize=True),
    )
    assert max(rows) == 25


def test_bootstrap_refits_accept_discretized_control(data):
    bands = []
    for discretize in (False, True):
        model = GAMLSS.from_formula(
            Normal(), {"mu": "y ~ pb(x, lambda_=5)", "sigma": "~ 1"}, data
        )
        control = RSControl(discretize=discretize)
        model.fit_rs_data(data, control=control)
        bands.append(
            model.smooth_bootstrap_data(
                data,
                replicates=10,
                algorithm="rs",
                control=control,
                generator=torch.Generator().manual_seed(2),
            )["mu"]["x"].bootstrap_estimates
        )
    torch.testing.assert_close(bands[0], bands[1], rtol=1e-7, atol=1e-7)


def test_rank_deficient_linear_block_is_rejected(data):
    model = GAMLSS.from_formula(
        Normal(), {"mu": "y ~ w + pb(x, lambda_=5)", "sigma": "~ 1"}, data
    )
    prepared = model.prepare_formula_data(data, include_response=True)
    designs = dict(prepared.design_matrices)
    designs["mu"] = torch.ones_like(designs["mu"])
    with pytest.raises(ValueError, match="rank deficient"):
        model.fit_rs(
            prepared.response,
            designs,
            smooth_covariates=prepared.smooth_covariates,
            control=RSControl(discretize=True),
        )


def test_mismatched_smooth_rows_are_rejected(data):
    model = GAMLSS.from_formula(
        Normal(), {"mu": "y ~ pb(x, lambda_=5)", "sigma": "~ 1"}, data
    )
    prepared = model.prepare_formula_data(data, include_response=True)
    with pytest.raises(ValueError, match="one row per observation"):
        model.fit_rs(
            prepared.response,
            prepared.design_matrices,
            smooth_covariates={
                "mu": {"x": prepared.smooth_covariates["mu"]["x"][:-1]}
            },
            control=RSControl(discretize=True),
        )


@pytest.mark.parametrize(
    ("options", "message"),
    (
        ({"max_values": 50}, "requires discretize"),
        ({"discretize": True, "max_values": 1}, "at least 2"),
        ({"discretize": 1}, "boolean"),
    ),
)
def test_invalid_controls_are_rejected(options, message):
    with pytest.raises(ValueError, match=message):
        RSControl(**options)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_discretized_rs_runs_on_cuda(data):
    model = GAMLSS.from_formula(
        Normal(),
        {"mu": f"y ~ {FORMULAS[5]}", "sigma": "~ 1"},
        data,
        device="cuda",
    )
    fit = model.fit_rs_data(data, control=RSControl(discretize=True))
    assert fit.converged
    assert model.coefficients["mu"].device.type == "cuda"
