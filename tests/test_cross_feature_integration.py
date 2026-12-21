"""Combinations of families, mixtures, and smooths developed independently."""

import numpy as np
import pandas as pd
import pytest
import torch

from torchgamlss import BEINF, GAMLSS, ZIP, FiniteMixture, Normal

SMOOTHS = {
    "te": "te(x, z, lambda_=(2, 8), intervals=(5, 4))",
    "pbz": "pbz(x, lambda_=(5, 1), intervals=8)",
    "tp": "tp(x, z, k=12, lambda_=1)",
    "mrf": (
        "mrf(g, edges=((0, 1), (1, 2), (2, 3), (3, 4), (4, 5)), lambda_=1)"
    ),
}


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    rng = np.random.default_rng(3)
    count = 400
    x = rng.uniform(-1, 1, count)
    z = rng.uniform(-1, 1, count)
    region = rng.integers(0, 6, count)
    effect = 0.6 * np.sin(3 * x) + 0.4 * x * z
    counts = np.where(
        rng.random(count) < 0.25,
        0,
        rng.poisson(np.exp(1 + effect)),
    )
    mean = 1 / (1 + np.exp(-effect))
    proportion = rng.beta(mean * 8, (1 - mean) * 8)
    boundary = rng.random(count)
    proportion = np.where(boundary < 0.1, 0, proportion)
    proportion = np.where(boundary > 0.9, 1, proportion)
    first = rng.random(count) < 0.4
    mixture = np.where(first, -2 + effect, 2 + effect)
    mixture = mixture + 0.4 * rng.normal(size=count)
    return pd.DataFrame(
        {
            "x": x,
            "z": z,
            "g": region,
            "counts": counts.astype(float),
            "proportion": proportion,
            "mixture": mixture,
        }
    )


def _model(family, response: str, smooth: str, data: pd.DataFrame) -> GAMLSS:
    formulas = {name: "~ 1" for name in family.parameter_names}
    formulas[family.parameter_names[0]] = f"{response} ~ {smooth}"
    return GAMLSS.from_formula(family, formulas, data)


@pytest.mark.parametrize("smooth", SMOOTHS)
@pytest.mark.parametrize(
    ("family", "response"),
    ((ZIP, "counts"), (BEINF, "proportion")),
)
def test_inflated_families_fit_generic_smooths(family, response, smooth, data):
    model = _model(family(), response, SMOOTHS[smooth], data)

    fit = model.fit_rs_data(data)

    assert fit.converged
    for values in model.predict_data(data).values():
        assert torch.isfinite(values).all()


@pytest.mark.parametrize("smooth", SMOOTHS)
def test_mixture_em_fits_generic_smooths(smooth, data):
    model = _model(
        FiniteMixture([Normal(), Normal()]),
        "mixture",
        SMOOTHS[smooth],
        data,
    )

    fit = model.fit_mixture_data(data)

    assert fit.converged
    assert fit.global_deviance == pytest.approx(fit.deviance_history[-1])
    for values in model.predict_data(data).values():
        assert torch.isfinite(values).all()


def test_mixture_em_allows_unpenalized_deviance_to_rise(data):
    model = _model(
        FiniteMixture([Normal(), Normal()]),
        "mixture",
        SMOOTHS["pbz"],
        data,
    )

    fit = model.fit_mixture_data(data)

    increases = np.diff(fit.deviance_history)
    assert fit.converged
    assert increases.max() > 1e-8 * (1 + abs(fit.global_deviance))


def test_laml_rejects_families_without_a_validated_likelihood(data):
    for family, response in (
        (ZIP(), "counts"),
        (BEINF(), "proportion"),
        (FiniteMixture([Normal(), Normal()]), "mixture"),
    ):
        model = _model(family, response, "pb(x)", data)
        with pytest.raises(ValueError, match="whole-model LAML currently"):
            model.fit_laml_data(data)
