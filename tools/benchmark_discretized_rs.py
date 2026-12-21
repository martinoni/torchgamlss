"""Compare dense and discretized RS fits of a formula model."""

from __future__ import annotations

import argparse
import json
import platform
import time

import numpy as np
import pandas as pd
import torch

from torchgamlss import GAMLSS, Normal, RSControl

FORMULAS = {
    "mu": "y ~ w + te(x, z, lambda_=(1, 2), intervals=(7, 7)) + pb(v)",
    "sigma": "~ pb(v, lambda_=20)",
}


def _data(observations: int, distinct: int | None) -> pd.DataFrame:
    generator = np.random.default_rng(1)

    def covariate() -> np.ndarray:
        if distinct is None:
            return generator.random(observations)
        return generator.integers(0, distinct, observations) / (distinct - 1)

    data = pd.DataFrame({name: covariate() for name in ("x", "z", "v")})
    data["w"] = generator.normal(size=observations)
    mean = np.sin(6 * data.x) * data.z + 0.3 * np.cos(5 * data.v) + 0.2 * data.w
    scale = np.exp(-1 + 0.5 * data.v)
    data["y"] = mean + scale * generator.normal(size=observations)
    return data


def _fit(
    data: pd.DataFrame,
    control: RSControl,
    device: str,
) -> tuple[float, dict[str, torch.Tensor]]:
    model = GAMLSS.from_formula(Normal(), FORMULAS, data, device=device)
    start = time.perf_counter()
    model.fit_rs_data(data, control=control)
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    duration = time.perf_counter() - start
    with torch.no_grad():
        return duration, model.predict_data(data)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--observations", type=int, nargs="+", default=[2_000, 20_000, 100_000]
    )
    parser.add_argument("--distinct", type=int, default=100)
    parser.add_argument(
        "--max-values",
        type=int,
        help="use continuous covariates and round them to this many values",
    )
    parser.add_argument("--device", default="cpu")
    arguments = parser.parse_args()
    distinct = None if arguments.max_values else arguments.distinct
    warm_up = _data(500, distinct)
    for control in (RSControl(), RSControl(discretize=True)):
        _fit(warm_up, control, arguments.device)
    results = []
    for observations in arguments.observations:
        data = _data(observations, distinct)
        dense_time, dense = _fit(data, RSControl(), arguments.device)
        fast_time, fast = _fit(
            data,
            RSControl(discretize=True, max_values=arguments.max_values),
            arguments.device,
        )
        results.append(
            {
                "observations": observations,
                "dense_seconds": dense_time,
                "discretized_seconds": fast_time,
                "maximum_parameter_difference": {
                    name: float((dense[name] - fast[name]).abs().max())
                    for name in dense
                },
            }
        )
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
