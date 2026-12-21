import numpy as np
import pandas as pd
import pytest
import torch

from torchgamlss import (
    BCCG,
    GAMLSS,
    Beta,
    DiscretizedCovariate,
    DiscretizedDesign,
    DiscretizedTerm,
    Gamma,
    LAMLControl,
    NegativeBinomial,
    Normal,
    Poisson,
    Weibull,
)


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    generator = np.random.default_rng(1)
    count = 300
    frame = pd.DataFrame(
        {name: generator.integers(0, 20, count) / 19 for name in ("x", "z", "v")}
    )
    frame["w"] = generator.normal(size=count)
    frame["o"] = 0.1 * generator.normal(size=count)
    effect = np.sin(6 * frame.x) * np.cos(4 * frame.z) + 0.2 * frame.w
    frame["y"] = effect + np.exp(-1 + 0.5 * frame.v) * generator.normal(size=count)
    frame["counts"] = generator.poisson(np.exp(1 + effect)).astype(float)
    # Overdispersion keeps the NBI scale away from its Poisson limit.
    frame["dispersed"] = generator.negative_binomial(
        2, 2 / (2 + np.exp(1 + effect))
    ).astype(float)
    frame["positive"] = generator.gamma(5, np.exp(effect) / 5)
    frame["skewed"] = np.exp(0.2 * effect + 0.1 * generator.normal(size=count))
    frame["unit"] = generator.beta(4, 4, count)
    frame["case_weight"] = generator.integers(0, 3, count).astype(float)
    return frame


def _fits(family, formulas, data, *, weights=None, **options):
    results = []
    models = []
    for discretize in (False, True):
        model = GAMLSS.from_formula(family, formulas, data)
        results.append(
            model.fit_laml_data(
                data,
                weights=weights,
                control=LAMLControl(discretize=discretize, **options),
            )
        )
        models.append(model)
    return results, models


@pytest.mark.parametrize(
    ("family", "response"),
    (
        (Normal, "y"),
        (Gamma, "positive"),
        (NegativeBinomial, "dispersed"),
        (Beta, "unit"),
        (Weibull, "positive"),
        (BCCG, "skewed"),
    ),
)
def test_criterion_and_derivatives_match_at_one_iterate(family, response, data):
    formulas = {name: "~ 1" for name in family().parameter_names}
    formulas["mu"] = (
        f"{response} ~ w + te(x, z, intervals=(3, 3), initial_lambda_=(1, 2))"
        " + offset(o)"
    )
    formulas["sigma"] = "~ pb(v, lambda_=3)"
    (dense, structured), _ = _fits(
        family(),
        formulas,
        data,
        weights="case_weight",
        outer_max_iterations=1,
        inner_gradient_tolerance=1e-8,
    )

    assert float(structured.objective) == pytest.approx(
        float(dense.objective), rel=1e-9
    )
    for name in ("coefficients", "outer_gradient", "outer_hessian"):
        expected = getattr(dense, name)
        torch.testing.assert_close(
            getattr(structured, name),
            expected,
            rtol=0,
            atol=1e-6 * float(expected.abs().max()),
        )
    # The reduced coordinates may rotate, so compare in coefficient space.
    information = [
        result.coefficient_transform
        @ result.reduced_observed_information
        @ result.coefficient_transform.mT
        for result in (dense, structured)
    ]
    torch.testing.assert_close(
        *information, rtol=0, atol=1e-6 * float(information[0].abs().max())
    )


@pytest.mark.parametrize(
    ("family", "formulas"),
    (
        (
            Normal,
            {
                "mu": "y ~ w + te(x, z, intervals=(4, 4))",
                "sigma": "~ pb(v, lambda_=5)",
            },
        ),
        (Poisson, {"mu": "counts ~ w + tp(x, z, k=12)"}),
        (Poisson, {"mu": "counts ~ gp(x, z, k=12)"}),
        (Poisson, {"mu": "counts ~ pbz(x, initial_lambda_=(1, 1), intervals=8)"}),
    ),
)
def test_selected_fit_matches_dense_laml(family, formulas, data):
    (dense, structured), models = _fits(family(), formulas, data)

    assert dense.outer_converged
    assert structured.outer_converged
    assert float(structured.objective) == pytest.approx(
        float(dense.objective), abs=1e-6
    )
    with torch.no_grad():
        expected = models[0].predict_data(data)
        actual = models[1].predict_data(data)
    for name in expected:
        torch.testing.assert_close(actual[name], expected[name], rtol=1e-4, atol=1e-4)


def test_finite_difference_derivatives_agree(data):
    results = []
    for method in ("implicit", "finite_difference"):
        model = GAMLSS.from_formula(
            Normal(), {"mu": "y ~ tp(x, z, k=10)", "sigma": "~ 1"}, data
        )
        results.append(
            model.fit_laml_data(
                data,
                control=LAMLControl(
                    discretize=True,
                    outer_max_iterations=1,
                    outer_derivative_method=method,
                ),
            )
        )
    torch.testing.assert_close(
        results[0].outer_gradient, results[1].outer_gradient, rtol=1e-4, atol=1e-4
    )
    torch.testing.assert_close(
        results[0].outer_hessian, results[1].outer_hessian, rtol=1e-2, atol=1e-3
    )


def test_bootstrap_and_rounding_accept_the_control(data):
    generator = np.random.default_rng(6)
    frame = pd.DataFrame({"x": generator.random(600)})
    frame["y"] = np.sin(6 * frame.x) + 0.3 * generator.normal(size=600)
    formulas = {"mu": "y ~ tp(x, k=10, name='x')", "sigma": "~ 1"}
    means = []
    for control in (
        LAMLControl(),
        LAMLControl(discretize=True, max_values=20),
        LAMLControl(discretize=True, max_values=300),
    ):
        model = GAMLSS.from_formula(Normal(), formulas, frame)
        model.fit_laml_data(frame, control=control)
        with torch.no_grad():
            means.append(model.predict_data(frame)["mu"])
    coarse, fine = (float((mean - means[0]).abs().max()) for mean in means[1:])
    assert fine < coarse
    # The pointwise standard error of this fit is about 0.03.
    assert fine < 1e-2

    bootstrap = model.smooth_bootstrap_data(
        frame,
        new_data=frame.iloc[:5],
        replicates=10,
        algorithm="laml",
        control=control,
        generator=torch.Generator().manual_seed(4),
    )["mu"]["x"]
    assert torch.isfinite(bootstrap.bootstrap_estimates).all()


@pytest.mark.parametrize("control", (LAMLControl(), LAMLControl(discretize=True)))
def test_criterion_is_continuous_for_very_different_lambdas(control, data):
    """The penalty rank must not depend on the smoothing parameters."""
    objectives = []
    ranks = set()
    for value in np.linspace(-20.0, -12.0, 9):
        smoothing = f"({np.exp(9.0)}, {np.exp(value)})"
        model = GAMLSS.from_formula(
            Normal(),
            {
                "mu": f"y ~ te(x, z, intervals=(3, 3), lambda_={smoothing})",
                "sigma": "~ 1",
            },
            data,
        )
        result = model.fit_laml_data(data, control=control)
        objectives.append(float(result.objective))
        ranks.add(result.combined_penalty_rank)
    assert len(ranks) == 1
    # A rank change would add at least log(2 pi) / 2 to a single step.
    assert np.abs(np.diff(objectives, n=2)).max() < 0.5


@pytest.mark.parametrize("discretize", (False, True))
def test_large_initial_gradient_does_not_clamp_lambdas(discretize):
    generator = np.random.default_rng(1)
    count = 3_000 if discretize else 800
    frame = pd.DataFrame(
        {name: generator.integers(0, 50, count) / 49 for name in ("x", "z", "v")}
    )
    frame["y"] = (
        np.sin(6 * frame.x) * np.cos(5 * frame.z)
        + 0.5 * np.cos(7 * frame.v)
        + 0.3 * generator.normal(size=count)
    )
    model = GAMLSS.from_formula(
        Normal(),
        {
            "mu": (
                "y ~ te(x, z, intervals=(3, 3), initial_lambda_=(500, 500))"
                " + tp(v, k=8)"
            ),
            "sigma": "~ 1",
        },
        frame,
    )
    control = LAMLControl(discretize=True) if discretize else LAMLControl()
    result = model.fit_laml_data(frame, control=control)
    assert result.outer_converged
    assert result.boundary_status == ("interior",) * 3
    steps = [entry.log_smoothing_parameters for entry in result.history]
    assert max(
        float((after - before).abs().max())
        for before, after in zip(steps[:-1], steps[1:], strict=True)
    ) <= 3.0 + 1e-9


def test_cross_gram_requires_shared_covariates():
    values = torch.linspace(0, 1, 6, dtype=torch.float64)
    basis = torch.stack((torch.ones_like(values), values), 1)
    designs = []
    for _ in range(2):
        covariate = DiscretizedCovariate.from_data(values)
        designs.append(
            DiscretizedDesign({"x": covariate}, (DiscretizedTerm((("x", basis),)),))
        )
    weights = torch.ones_like(values)
    torch.testing.assert_close(
        designs[0].cross_gram(designs[0], weights), basis.mT @ basis
    )
    with pytest.raises(ValueError, match="share"):
        designs[0].cross_gram(designs[1], weights)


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
        LAMLControl(**options)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_discretized_laml_runs_on_cuda(data):
    model = GAMLSS.from_formula(
        Normal(),
        {"mu": "y ~ te(x, z, intervals=(4, 4))", "sigma": "~ 1"},
        data,
        device="cuda",
    )
    result = model.fit_laml_data(data, control=LAMLControl(discretize=True))
    assert result.outer_converged
    assert result.coefficients.device.type == "cuda"
