import pytest
import torch

from torchgamlss import (
    CyclicPSpline,
    DiscretizedCovariate,
    DiscretizedDesign,
    DiscretizedTerm,
    GaussianProcessSmooth,
    PSpline,
    TensorInteractionSmooth,
    TensorProductSmooth,
    solve_discretized_penalized_least_squares,
    solve_penalized_least_squares,
)

DTYPE = torch.float64


def _pspline(intervals: int, device=None) -> PSpline:
    return PSpline(0.0, 1.0, 1.0, intervals=intervals, dtype=DTYPE, device=device)


def _system(observations=900, distinct=15, device="cpu", **kwargs):
    generator = torch.Generator().manual_seed(11)
    raw = {
        name: torch.randint(
            distinct, (observations,), generator=generator
        ).to(device=device, dtype=DTYPE)
        / (distinct - 1)
        for name in ("x", "z", "v")
    }
    locations = torch.stack((raw["x"], raw["z"]), 1)
    covariates = {
        name: DiscretizedCovariate.from_data(values)
        for name, values in raw.items()
    }
    covariates["xz"] = DiscretizedCovariate.from_data(locations)
    surface = TensorProductSmooth(
        (_pspline(3, device), _pspline(4, device)),
        training_covariates=locations,
    )
    interaction = TensorInteractionSmooth(
        (_pspline(2, device), _pspline(3, device)),
        torch.stack((raw["z"], raw["v"]), 1),
    )
    spatial = GaussianProcessSmooth.from_data(locations, basis_size=8)
    cyclic = CyclicPSpline.from_data(raw["x"], 1.0, intervals=6)
    entries = (
        (surface, ("x", "z"), locations),
        (interaction, ("z", "v"), torch.stack((raw["z"], raw["v"]), 1)),
        (_pspline(5, device), "v", raw["v"]),
        (spatial, "xz", locations),
        (cyclic, "x", raw["x"]),
    )
    with torch.no_grad():
        dense = torch.cat(
            [
                torch.ones((observations, 1), dtype=DTYPE, device=device),
                *(term.design(values) for term, _, values in entries),
            ],
            dim=1,
        )
    design = DiscretizedDesign(
        covariates,
        (
            DiscretizedTerm(),
            *(
                DiscretizedTerm.from_smooth(term, names, covariates)
                for term, names, _ in entries
            ),
        ),
        **kwargs,
    )
    noise = torch.randn((2, observations), dtype=DTYPE, generator=generator)
    return design, dense, noise.to(device), entries


# These ratios force full-grid, mixed, half-aggregated, and dense-row blocks.
@pytest.mark.parametrize("grid_ratio", (0.0, 0.02, 0.3, 1.0, 1000.0))
def test_structured_products_match_dense_design(grid_ratio):
    design, dense, noise, _ = _system(grid_ratio=grid_ratio, chunk_size=128)
    coefficients = torch.linspace(-1, 1, dense.shape[1], dtype=DTYPE)

    assert design.shape == dense.shape
    close = {"rtol": 0, "atol": 1e-10}
    torch.testing.assert_close(design.to_dense(), dense, **close)
    torch.testing.assert_close(
        design.matmul(coefficients), dense @ coefficients, **close
    )
    torch.testing.assert_close(
        design.crossproduct(noise[0]), dense.mT @ noise[0], **close
    )
    # Observed-information weights may be negative.
    for weights in (noise[1].abs(), noise[1]):
        torch.testing.assert_close(
            design.gram(weights),
            dense.mT @ (weights[:, None] * dense),
            **close,
        )


def test_three_way_tensor_matches_dense_design():
    generator = torch.Generator().manual_seed(4)
    raw = torch.randint(6, (400, 3), generator=generator).to(DTYPE) / 5
    term = TensorProductSmooth(
        (_pspline(1), _pspline(2), _pspline(1)), training_covariates=raw
    )
    covariates = {
        name: DiscretizedCovariate.from_data(raw[:, position])
        for position, name in enumerate("abc")
    }
    terms = (
        DiscretizedTerm.from_smooth(_pspline(2), "c", covariates),
        DiscretizedTerm.from_smooth(term, ("a", "b", "c"), covariates),
    )
    weights = torch.rand(400, dtype=DTYPE, generator=generator)
    for grid_ratio in (0.0, 0.1, 1.0):
        design = DiscretizedDesign(covariates, terms, grid_ratio=grid_ratio)
        dense = design.to_dense()
        torch.testing.assert_close(
            dense[:, design.term_slices[1]], term.design(raw).detach()
        )
        torch.testing.assert_close(
            design.gram(weights), dense.mT @ (weights[:, None] * dense)
        )


def test_solver_matches_dense_solver_with_constraints():
    design, dense, noise, entries = _system()
    # An intercept, a tensor surface, and an uncentered trend.
    keep = (0, 1, 3)
    design = DiscretizedDesign(
        design.covariates, [design.terms[index] for index in keep]
    )
    dense = design.to_dense()
    penalties = []
    for entry, position in ((entries[0], 1), (entries[2], 2)):
        block = design.term_slices[position]
        for matrix in entry[0].penalty_matrices():
            penalty = torch.zeros((dense.shape[1],) * 2, dtype=DTYPE)
            penalty[block, block] = matrix.detach()
            penalties.append(penalty)
    response = noise[0]
    weights = 0.5 + noise[1].abs()
    constraint = torch.zeros((1, dense.shape[1]), dtype=DTYPE)
    trend = design.term_slices[2]
    constraint[0, trend] = design.crossproduct(torch.ones_like(response))[trend]
    arguments = (response, weights, penalties, (0.5, 2.0, 3.0))

    actual = solve_discretized_penalized_least_squares(
        design, *arguments, constraints=constraint
    )
    expected = solve_penalized_least_squares(
        dense, *arguments, constraints=constraint
    )

    torch.testing.assert_close(
        actual.fitted_values, expected.fitted_values, rtol=1e-9, atol=1e-9
    )
    torch.testing.assert_close(
        actual.coefficients, expected.coefficients, rtol=1e-7, atol=1e-7
    )
    torch.testing.assert_close(
        actual.effective_degrees_of_freedom,
        expected.effective_degrees_of_freedom,
    )
    assert actual.penalty_ranks == expected.penalty_ranks
    assert actual.constraint_rank == 1
    assert float((constraint @ actual.coefficients).abs()) < 1e-9


def test_solver_rejects_rank_deficiency():
    design, _, noise, _ = _system()
    design = DiscretizedDesign(design.covariates, (design.terms[0],) * 2)
    with pytest.raises(ValueError, match="rank deficient"):
        solve_discretized_penalized_least_squares(
            design,
            noise[0],
            torch.ones_like(noise[0]),
            (torch.zeros((2, 2), dtype=DTYPE),),
            (1.0,),
        )


def test_rounding_bounds_distinct_values_and_error():
    generator = torch.Generator().manual_seed(8)
    covariate = torch.rand(5_000, dtype=DTYPE, generator=generator)

    exact = DiscretizedCovariate.from_data(covariate)
    rounded = DiscretizedCovariate.from_data(covariate, max_values=101)
    joint = DiscretizedCovariate.from_data(covariate.reshape(-1, 2), max_values=11)

    torch.testing.assert_close(
        exact.values[exact.index], covariate, rtol=0, atol=0
    )
    assert len(rounded.values) <= 101
    step = float(covariate.max() - covariate.min()) / 100
    error = (rounded.values[rounded.index] - covariate).abs()
    assert float(error.max()) <= 0.5 * step * (1 + 1e-9)
    assert joint.values.shape[1] == 2
    assert len(joint.values) <= 121
    few = torch.tensor([0.0, 0.3, 1.0, 0.3], dtype=DTYPE)
    kept = DiscretizedCovariate.from_data(few, max_values=3)
    torch.testing.assert_close(kept.values[kept.index], few, rtol=0, atol=0)


def test_rounded_fit_converges_to_the_exact_fit():
    generator = torch.Generator().manual_seed(9)
    x = torch.rand(4_000, dtype=DTYPE, generator=generator)
    response = torch.sin(6 * x) + 0.2 * torch.randn(
        4_000, dtype=DTYPE, generator=generator
    )
    term = _pspline(12)
    fitted = []
    for max_values in (None, 20, 80, 320):
        covariates = {"x": DiscretizedCovariate.from_data(x, max_values=max_values)}
        design = DiscretizedDesign(
            covariates, (DiscretizedTerm.from_smooth(term, "x", covariates),)
        )
        fit = solve_discretized_penalized_least_squares(
            design,
            response,
            torch.ones_like(response),
            term.penalty_matrices(),
            (1.0,),
        )
        fitted.append(term.design(x).detach() @ fit.coefficients)
    errors = [float((value - fitted[0]).abs().max()) for value in fitted[1:]]
    assert errors[0] > errors[1] > errors[2]
    assert errors[2] < 1e-3


def test_gram_is_differentiable_in_the_weights():
    design, dense, noise, _ = _system(observations=60)
    weights = noise[1].abs().requires_grad_()
    direction = torch.linspace(0, 1, dense.shape[1], dtype=DTYPE)
    (direction @ design.gram(weights) @ direction).backward()
    torch.testing.assert_close(weights.grad, (dense @ direction).square())


@pytest.mark.parametrize(
    ("build", "message"),
    (
        (lambda c, b: DiscretizedDesign({}, ()), "covariate is required"),
        (lambda c, b: DiscretizedDesign({"x": c}, ()), "term is required"),
        (
            lambda c, b: DiscretizedDesign(
                {"x": c}, (DiscretizedTerm((("q", b),)),)
            ),
            "unknown",
        ),
        (
            lambda c, b: DiscretizedDesign(
                {"x": c}, (DiscretizedTerm((("x", b), ("x", b))),)
            ),
            "repeats",
        ),
        (
            lambda c, b: DiscretizedDesign(
                {"x": c}, (DiscretizedTerm((("x", b[1:]),)),)
            ),
            "one basis row",
        ),
        (
            lambda c, b: DiscretizedDesign(
                {"x": c}, (DiscretizedTerm((("x", b.float()),)),)
            ),
            "dtype",
        ),
        (
            lambda c, b: DiscretizedDesign(
                {"x": c}, (DiscretizedTerm((("x", b),), b),)
            ),
            "wrong shape",
        ),
        (
            lambda c, b: DiscretizedCovariate(c.values, c.index + 5),
            "outside",
        ),
        (
            lambda c, b: DiscretizedCovariate.from_data(c.values, max_values=1),
            "at least 2",
        ),
    ),
)
def test_invalid_inputs_are_rejected(build, message):
    covariate = DiscretizedCovariate.from_data(
        torch.linspace(0, 1, 5, dtype=DTYPE)
    )
    basis = torch.ones((5, 2), dtype=DTYPE)
    with pytest.raises(ValueError, match=message):
        build(covariate, basis)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_structured_products_run_on_cuda():
    design, dense, noise, _ = _system(device="cuda", grid_ratio=0.3)
    gram = design.gram(noise[1])
    assert gram.device.type == "cuda"
    torch.testing.assert_close(
        gram, dense.mT @ (noise[1][:, None] * dense), rtol=0, atol=1e-10
    )
