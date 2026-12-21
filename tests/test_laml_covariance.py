import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from torchgamlss import GAMLSS, LAMLControl, Normal, laml_covariance

REFERENCE_DIR = Path(__file__).parent / "reference"
FORMULAS = {
    "mu": "y ~ tp(x, k=10, m=2, name='x') + gp(z, k=10, m=(3, 0.5), name='z')",
    "sigma": "~ x",
}
CONTROL = LAMLControl(inner_gradient_tolerance=1e-10, outer_gradient_tolerance=1e-6)


def _frame(name: str) -> pd.DataFrame:
    return pd.read_csv(REFERENCE_DIR / f"unconditional_{name}.csv")


def _tensor(values) -> torch.Tensor:
    return torch.tensor(np.asarray(values), dtype=torch.float64)


@pytest.fixture(scope="module")
def fitted():
    data = _frame("fit_data")
    model = GAMLSS.from_formula(Normal(), FORMULAS, data)
    result = model.fit_laml_data(data, control=CONTROL)
    return data, model, result


def _load(model, result, coefficients):
    with torch.no_grad():
        for parameter, block in result.linear_coefficient_slices.items():
            model.coefficients[parameter].copy_(coefficients[block])
        for (parameter, name), block in result.smooth_coefficient_slices.items():
            model.smooth_terms[parameter][name].coefficients.copy_(
                coefficients[block]
            )


def _predictor_designs(data, model, result):
    """Columns of each linear predictor, which is linear in the coefficients."""
    prepared = model.prepare_formula_data(data, include_response=True)

    def predictors(coefficients):
        _load(model, result, coefficients)
        with torch.no_grad():
            return model.linear_predictors(
                prepared.design_matrices,
                smooth_covariates=prepared.smooth_covariates,
            )

    count = result.coefficients.numel()
    basis = torch.eye(count, dtype=torch.float64)
    origin = predictors(torch.zeros(count, dtype=torch.float64))
    designs = {
        name: torch.stack(
            [predictors(column)[name] - origin[name] for column in basis], dim=1
        )
        for name in origin
    }
    _load(model, result, result.coefficients)
    return designs


def _standard_errors(design, covariance):
    return torch.einsum("ij,jk,ik->i", design, covariance, design).sqrt()


def test_standard_errors_match_mgcv(fitted):
    data, model, result = fitted
    reference = _frame("standard_error_reference")
    smoothing = _frame("smoothing_reference")
    covariance = laml_covariance(result)
    designs = _predictor_designs(data, model, result)

    assert result.outer_converged
    torch.testing.assert_close(
        result.log_smoothing_parameters,
        _tensor(smoothing["log_smoothing_parameter"]),
        rtol=0,
        atol=1e-4,
    )
    torch.testing.assert_close(
        result.outer_hessian.diagonal(),
        _tensor(smoothing["outer_hessian_diagonal"]),
        rtol=1e-3,
        atol=0,
    )
    for name in ("mu", "sigma"):
        torch.testing.assert_close(
            _standard_errors(designs[name], covariance.bayesian),
            _tensor(reference[f"conditional_{name}"]),
            rtol=2e-5,
            atol=0,
        )
    # J V_rho J' does not depend on the basis. The second-order term does,
    # through the Cholesky factor, and the two packages use different bases.
    torch.testing.assert_close(
        _standard_errors(designs["sigma"], covariance.unconditional),
        _tensor(reference["unconditional_sigma"]),
        rtol=1e-5,
        atol=0,
    )
    unconditional_mu = _tensor(reference["unconditional_mu"])
    torch.testing.assert_close(
        _standard_errors(designs["mu"], covariance.unconditional),
        unconditional_mu,
        rtol=5e-4,
        atol=0,
    )
    first_order_only = _standard_errors(
        designs["mu"], covariance.bayesian + covariance.first_order_correction
    )
    relative = (first_order_only - unconditional_mu) / unconditional_mu
    assert float(relative.abs().max()) > 3e-3


def test_sensitivity_matches_refits_at_perturbed_lambdas(fitted):
    data, _, result = fitted
    covariance = laml_covariance(result)
    step = 1e-4
    for column, (parameter, name, _) in enumerate(
        result.smoothing_parameter_labels
    ):
        refits = []
        for sign in (1.0, -1.0):
            lambdas = result.smoothing_parameters.clone()
            lambdas[column] *= np.exp(sign * step)
            formulas = {
                "mu": (
                    f"y ~ tp(x, k=10, m=2, name='x', lambda_={float(lambdas[0])})"
                    f" + gp(z, k=10, m=(3, 0.5), name='z', "
                    f"lambda_={float(lambdas[1])})"
                ),
                "sigma": "~ x",
            }
            model = GAMLSS.from_formula(Normal(), formulas, data)
            refits.append(
                model.fit_laml_data(data, control=CONTROL).coefficients
            )
        difference = (refits[0] - refits[1]) / (2.0 * step)
        torch.testing.assert_close(
            covariance.coefficient_sensitivity[:, column],
            difference,
            rtol=1e-4,
            atol=1e-6,
            msg=lambda message, label=(parameter, name): f"{label}: {message}",
        )


def test_covariances_are_symmetric_and_ordered(fitted):
    _, _, result = fitted
    covariance = laml_covariance(result)
    for matrix in (
        covariance.bayesian,
        covariance.unconditional,
        covariance.first_order_correction,
        covariance.second_order_correction,
    ):
        torch.testing.assert_close(matrix, matrix.mT, rtol=0, atol=1e-12)
    for correction in (
        covariance.first_order_correction,
        covariance.second_order_correction,
    ):
        assert float(torch.linalg.eigvalsh(correction).min()) > -1e-10
    assert covariance.smoothing_parameter_covariance.shape == (2, 2)
    assert covariance.coefficient_sensitivity.shape == (
        result.coefficients.numel(),
        2,
    )


def test_fixed_smoothing_parameters_add_no_uncertainty():
    data = _frame("fit_data")
    model = GAMLSS.from_formula(
        Normal(),
        {"mu": "y ~ tp(x, k=10, m=2, lambda_=0.01)", "sigma": "~ x"},
        data,
    )
    result = model.fit_laml_data(data, control=CONTROL)
    covariance = laml_covariance(result)
    torch.testing.assert_close(covariance.unconditional, covariance.bayesian)
    assert covariance.coefficient_sensitivity.shape[1] == 0


def test_result_without_penalties_is_rejected(fitted):
    _, _, result = fitted
    with pytest.raises(ValueError, match="penalty matrices"):
        laml_covariance(dataclasses.replace(result, penalty_matrices=()))
