from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from torchgamlss import (
    GAMLSS,
    ZIP,
    FiniteMixture,
    GaussianProcessSmooth,
    LAMLControl,
    MiniBatchControl,
    Normal,
    solve_penalized_least_squares,
)

REFERENCE_DIR = Path(__file__).parent / "reference"
CASES = {
    "matern32_default": {"basis_size": 20},
    "spherical": {
        "basis_size": 20,
        "correlation": "spherical",
        "correlation_range": 0.6,
    },
    "power_exponential": {
        "basis_size": 20,
        "correlation": "power_exponential",
        "correlation_range": 0.5,
        "power": 1.5,
    },
    "matern52_stationary": {
        "basis_size": 20,
        "correlation": "matern52",
        "correlation_range": 0.3,
        "stationary": True,
    },
    "matern72": {
        "basis_size": 20,
        "correlation": "matern72",
        "correlation_range": 0.2,
    },
    "univariate": {"correlation_range": 0.4},
}


def _frame(name: str) -> pd.DataFrame:
    return pd.read_csv(REFERENCE_DIR / f"gp_{name}.csv")


def _tensor(values) -> torch.Tensor:
    return torch.tensor(values.to_numpy(), dtype=torch.float64)


@pytest.mark.parametrize("case", CASES)
def test_fixed_smoother_and_prediction_match_mgcv(case):
    data = _frame("fit_data")
    columns = ["x"] if case == "univariate" else ["x", "z"]
    reference = _frame("fixed_reference").set_index("case").loc[case]
    covariates = _tensor(data[columns])
    response = _tensor(data["y"])
    smoothing_parameter = float(reference["smoothing_parameter"])
    term = GaussianProcessSmooth.from_data(
        covariates,
        smoothing_parameter,
        **CASES[case],
    )
    smooth_design = term.design(covariates)
    design = torch.cat((torch.ones_like(response)[:, None], smooth_design), 1)
    penalty = torch.zeros((design.shape[1],) * 2, dtype=torch.float64)
    penalty[1:, 1:] = term.penalty_matrices()[0]
    fit = solve_penalized_least_squares(
        design,
        response,
        torch.ones_like(response),
        (penalty,),
        (smoothing_parameter,),
    )
    new_design = term.predict_design(_tensor(_frame("prediction_data")[columns]))

    assert term.coefficients.numel() == reference["coefficients"]
    assert term.penalty_nullity == reference["penalty_nullity"]
    assert term.correlation_range == pytest.approx(
        reference["correlation_range"], rel=1e-14
    )
    assert float(smooth_design.sum(dim=0).abs().max()) < 1e-11
    torch.testing.assert_close(
        term.penalty_matrix().mT @ term.penalty_matrix(),
        term.penalty_matrices()[0],
    )
    # mgcv truncates with a Lanczos solver whose default tolerance is about
    # 1e-8; an exact eigendecomposition agrees with Torch near 1e-14.
    torch.testing.assert_close(
        design @ fit.coefficients,
        _tensor(_frame("fixed_fitted_reference")[case]),
        rtol=0,
        atol=2e-8,
    )
    torch.testing.assert_close(
        fit.coefficients[0] + new_design @ fit.coefficients[1:],
        _tensor(_frame("fixed_prediction_reference")[case]),
        rtol=0,
        atol=2e-8,
    )


def _laml_model(data: pd.DataFrame, **kwargs) -> GAMLSS:
    return GAMLSS.from_formula(
        Normal(),
        {
            "mu": (
                "y ~ gp(x, z, k=20, m=(3, 0.5), initial_lambda_=1, "
                "name='surface')"
            ),
            "sigma": "~ 1",
        },
        data,
        **kwargs,
    )


def test_formula_laml_matches_mgcv_reml_and_bootstraps():
    data = _frame("fit_data")
    reference = _frame("reml_reference").iloc[0]
    model = _laml_model(data)

    result = model.fit_laml_data(data)
    fitted = {
        name: values.detach()
        for name, values in model.predict_data(data).items()
    }

    assert result.outer_converged
    assert result.inner_converged
    assert result.smoothing_parameter_labels == (("mu", "surface", 0),)
    assert float(result.smoothing_parameters[0]) == pytest.approx(
        reference["smoothing_parameter"], rel=1e-4
    )
    assert float(fitted["sigma"][0]) == pytest.approx(
        reference["sigma"], rel=1e-5
    )
    torch.testing.assert_close(
        fitted["mu"],
        _tensor(_frame("reml_fitted_reference")["mu"]),
        rtol=0,
        atol=1e-5,
    )

    bootstrap = model.smooth_bootstrap_data(
        data,
        new_data=data.iloc[::20].drop(columns="y"),
        replicates=10,
        max_attempts=30,
        algorithm="laml",
        control=LAMLControl(
            inner_gradient_tolerance=1e-6,
            outer_max_iterations=30,
            outer_gradient_tolerance=5e-4,
        ),
        generator=torch.Generator().manual_seed(733),
    )["mu"]["surface"]
    assert bootstrap.bootstrap_estimates.shape == (10, 6)
    assert (bootstrap.bootstrap_smoothing_parameters > 0).all()
    assert torch.isfinite(bootstrap.bootstrap_estimates).all()


def test_stationary_smooth_has_full_rank_penalty_under_laml():
    data = _frame("fit_data")
    model = GAMLSS.from_formula(
        Normal(),
        {"mu": "y ~ gp(x, z, k=15, m=(-3, 0.5), name='s')", "sigma": "~ 1"},
        data,
    )

    result = model.fit_laml_data(data)
    term = model.smooth_terms["mu"]["s"]

    assert result.outer_converged
    assert term.stationary
    assert term.penalty_nullity == 0
    assert int(torch.linalg.matrix_rank(term.penalty_matrices()[0])) == 14


@pytest.mark.parametrize("method", ("rs", "cg", "lbfgs", "minibatch"))
def test_fixed_lambda_fitting_paths(method):
    data = _frame("fit_data")
    formulas = {
        "mu": "y ~ gp(x, z, k=12, lambda_=0.5, name='surface')",
        "sigma": "~ 1",
    }
    model = GAMLSS.from_formula(Normal(), formulas, data)
    if method == "rs":
        fit = model.fit_rs_data(data)
    elif method == "cg":
        fit = model.fit_cg_data(data)
    elif method == "lbfgs":
        fit = model.fit_data(data)
    else:
        model.fit_minibatch_data(
            data,
            control=MiniBatchControl(batch_size=40, epochs=5),
        )
    if method != "minibatch":
        assert fit.converged
        reference = GAMLSS.from_formula(Normal(), formulas, data)
        reference.fit_rs_data(data)
        torch.testing.assert_close(
            model.predict_data(data)["mu"].detach(),
            reference.predict_data(data)["mu"].detach(),
            rtol=0,
            atol=2e-3,
        )
    assert torch.isfinite(model.predict_data(data)["mu"]).all()


def test_inflated_and_mixture_families_accept_gp():
    data = _frame("fit_data")
    rng = np.random.default_rng(5)
    data["counts"] = np.where(
        rng.random(len(data)) < 0.2, 0, rng.poisson(np.exp(1 + 0.4 * data["y"]))
    ).astype(float)
    data["mixed"] = data["y"] + np.where(rng.random(len(data)) < 0.4, -4, 4)
    for family, response, fit in (
        (ZIP(), "counts", "fit_rs_data"),
        (FiniteMixture([Normal(), Normal()]), "mixed", "fit_mixture_data"),
    ):
        formulas = {name: "~ 1" for name in family.parameter_names}
        formulas[family.parameter_names[0]] = (
            f"{response} ~ gp(x, z, k=10, lambda_=1)"
        )
        model = GAMLSS.from_formula(family, formulas, data)
        assert getattr(model, fit)(data).converged


def test_defaults_state_and_knot_cap():
    covariate = torch.linspace(-1.0, 1.0, 80, dtype=torch.float64)
    term = GaussianProcessSmooth.from_data(covariate)

    assert term.basis_size == 12
    assert term.correlation == "matern32"
    assert term.correlation_range == pytest.approx(2.0)
    assert term.smoothing_method == "LAML"
    assert term.predict_design(covariate[:1]).shape == (1, 11)

    term._set_fitted_smoothing_parameter(3.25)
    restored = GaussianProcessSmooth.from_data(covariate + 5.0)
    restored.load_state_dict(term.state_dict())
    assert restored.smoothing_parameter == pytest.approx(3.25)
    torch.testing.assert_close(
        restored.design(covariate), term.design(covariate)
    )

    capped = GaussianProcessSmooth.from_data(covariate, max_knots=30)
    assert capped.knots.shape == (30, 1)


def test_smoother_is_invariant_to_translation():
    data = _frame("fit_data")
    covariates = _tensor(data[["x", "z"]])
    first = GaussianProcessSmooth.from_data(covariates, basis_size=20)
    second = GaussianProcessSmooth.from_data(covariates + 50.0, basis_size=20)
    operators = []
    for term, values in ((first, covariates), (second, covariates + 50.0)):
        design = term.design(values)
        system = design.mT @ design + term.penalty_matrices()[0]
        operators.append(design @ torch.linalg.solve(system, design.mT))
    torch.testing.assert_close(*operators, rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    ("options", "message"),
    (
        ({"correlation": "gaussian"}, "correlation must be one of"),
        ({"correlation_range": 0.0}, "correlation_range"),
        ({"power": 1.5}, "only used by"),
        ({"correlation": "power_exponential", "power": 2.5}, "interval"),
        ({"basis_size": 3}, "covariates plus 2"),
        ({"basis_size": 40, "max_knots": 20}, "max_knots"),
        ({"basis_size": 200}, "fewer unique"),
        (
            {
                "correlation": "power_exponential",
                "power": 2.0,
                "correlation_range": 50.0,
                "basis_size": 60,
            },
            "rank deficient",
        ),
    ),
)
def test_invalid_construction_is_rejected(options, message):
    covariates = _tensor(_frame("fit_data")[["x", "z"]])
    with pytest.raises(ValueError, match=message):
        GaussianProcessSmooth.from_data(covariates, **options)


def test_collinear_or_constant_coordinates_are_rejected():
    x = torch.linspace(0.0, 1.0, 40, dtype=torch.float64)
    with pytest.raises(ValueError, match="constant"):
        GaussianProcessSmooth.from_data(
            torch.stack((x, torch.ones_like(x)), 1), basis_size=8
        )
    with pytest.raises(ValueError, match="linear trend"):
        GaussianProcessSmooth.from_data(torch.stack((x, 2 * x), 1), basis_size=8)


@pytest.mark.parametrize(
    ("arguments", "message"),
    (
        ("x, z, m=6", "1 to 5"),
        ("x, z, m=(2, 0.5, 1, 1)", "tuple"),
        ("x, z, m=3, stationary=True", "either m or"),
        ("x, z, lambda_=1, initial_lambda_=1", "either lambda_"),
        ("x, z, nugget=1", "unsupported"),
    ),
)
def test_invalid_formula_options_are_rejected(arguments, message):
    with pytest.raises(ValueError, match=message):
        GAMLSS.from_formula(
            Normal(),
            {"mu": f"y ~ gp({arguments})", "sigma": "~ 1"},
            _frame("fit_data"),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_formula_laml_runs_on_cuda():
    data = _frame("fit_data")
    model = _laml_model(data, device="cuda")

    result = model.fit_laml_data(data)

    assert result.outer_converged
    assert result.smoothing_parameters.device.type == "cuda"
    assert model.smooth_terms["mu"]["surface"].coefficients.device.type == "cuda"
