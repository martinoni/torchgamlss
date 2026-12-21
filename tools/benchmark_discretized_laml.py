"""Compare dense and discretized whole-model LAML fits."""

from __future__ import annotations

import argparse
import json
import platform
import time

import numpy as np
import pandas as pd
import torch

from torchgamlss import GAMLSS, LAMLControl, Normal

FORMULAS = {
    "mu": "y ~ w + te(x, z, intervals=(5, 5)) + pb(v)",
    "sigma": "~ v",
}


def _data(observations: int, distinct: int) -> pd.DataFrame:
    generator = np.random.default_rng(1)
    data = pd.DataFrame(
        {
            name: generator.integers(0, distinct, observations) / (distinct - 1)
            for name in ("x", "z", "v")
        }
    )
    data["w"] = generator.normal(size=observations)
    mean = (
        np.sin(6 * data.x) * np.cos(5 * data.z)
        + 0.5 * np.cos(7 * data.v)
        + 0.2 * data.w
    )
    data["y"] = mean + np.exp(-1 + 0.5 * data.v) * generator.normal(
        size=observations
    )
    return data


def _fit(data: pd.DataFrame, discretize: bool, device: str):
    model = GAMLSS.from_formula(Normal(), FORMULAS, data, device=device)
    start = time.perf_counter()
    result = model.fit_laml_data(data, control=LAMLControl(discretize=discretize))
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return time.perf_counter() - start, result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dense", type=int, nargs="*", default=[1_000, 5_000])
    parser.add_argument(
        "--discretized",
        type=int,
        nargs="+",
        default=[1_000, 5_000, 20_000, 100_000],
    )
    parser.add_argument("--distinct", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    arguments = parser.parse_args()
    for discretize in (False, True):
        _fit(_data(300, arguments.distinct), discretize, arguments.device)
    results = []
    for observations in arguments.discretized:
        data = _data(observations, arguments.distinct)
        duration, fast = _fit(data, True, arguments.device)
        entry = {
            "observations": observations,
            "coefficients": fast.coefficients.numel(),
            "discretized_seconds": duration,
            "outer_converged": fast.outer_converged,
            "outer_iterations": fast.outer_iterations,
        }
        if observations in arguments.dense:
            duration, dense = _fit(data, False, arguments.device)
            entry["dense_seconds"] = duration
            entry["maximum_log_lambda_difference"] = float(
                (dense.log_smoothing_parameters - fast.log_smoothing_parameters)
                .abs()
                .max()
            )
            entry["maximum_mean_difference"] = float(
                (dense.fitted_mu - fast.fitted_mu).abs().max()
            )
        results.append(entry)
    print(
        json.dumps(
            {
                "device": arguments.device,
                "platform": platform.platform(),
                "torch": torch.__version__,
                "threads": torch.get_num_threads(),
                "results": results,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
