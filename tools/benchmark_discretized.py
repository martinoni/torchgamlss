"""Compare dense and discretized weighted crossproducts and solves."""

from __future__ import annotations

import argparse
import json
import platform
import statistics
import time

import torch

from torchgamlss import (
    DiscretizedCovariate,
    DiscretizedDesign,
    DiscretizedTerm,
    PSpline,
    TensorProductSmooth,
    solve_discretized_penalized_least_squares,
    solve_penalized_least_squares,
)


def _time(function, repeats: int, device: torch.device) -> float:
    durations = []
    for _ in range(repeats):
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        function()
        if device.type == "cuda":
            torch.cuda.synchronize()
        durations.append(time.perf_counter() - start)
    return statistics.median(durations)


def benchmark(
    observations: int,
    distinct: int,
    repeats: int,
    device: torch.device,
) -> dict[str, float | int]:
    generator = torch.Generator().manual_seed(20261221)
    covariates = {}
    for name in ("x", "z", "v"):
        values = torch.randint(distinct, (observations,), generator=generator)
        covariates[name] = (values.double() / (distinct - 1)).to(device)

    def marginal(intervals: int) -> PSpline:
        return PSpline(
            0.0, 1.0, 1.0, intervals=intervals, dtype=torch.float64, device=device
        )

    surface = TensorProductSmooth(
        (marginal(7), marginal(7)),
        training_covariates=torch.stack((covariates["x"], covariates["z"]), 1),
    )
    trend = marginal(17)
    start = time.perf_counter()
    indexed = {
        name: DiscretizedCovariate.from_data(values)
        for name, values in covariates.items()
    }
    setup = time.perf_counter() - start
    design = DiscretizedDesign(
        indexed,
        (
            DiscretizedTerm(),
            DiscretizedTerm.from_smooth(surface, ("x", "z"), indexed),
            DiscretizedTerm.from_smooth(trend, "v", indexed),
        ),
    )
    dense = design.to_dense()
    noise = torch.randn(observations, dtype=torch.float64, generator=generator)
    response = torch.sin(6 * covariates["x"]) * covariates["z"] + noise.to(device)
    weights = 0.5 + covariates["v"]
    penalties = []
    for term, position in ((surface, 1), (trend, 2)):
        block = design.term_slices[position]
        for matrix in term.penalty_matrices():
            penalty = dense.new_zeros((dense.shape[1], dense.shape[1]))
            penalty[block, block] = matrix.detach()
            penalties.append(penalty)
    lambdas = (1.0,) * len(penalties)
    constraint = dense.new_zeros((1, dense.shape[1]))
    constraint[0, design.term_slices[2]] = dense[:, design.term_slices[2]].sum(0)

    dense_gram = dense.mT @ (weights.unsqueeze(1) * dense)
    error = float((design.gram(weights) - dense_gram).abs().max())
    arguments = (response, weights, penalties, lambdas)
    result = {
        "observations": observations,
        "distinct_values": distinct,
        "coefficients": dense.shape[1],
        "dense_design_megabytes": dense.numel() * 8 / 1e6,
        "indexing_seconds": setup,
        "dense_gram_seconds": _time(
            lambda: dense.mT @ (weights.unsqueeze(1) * dense), repeats, device
        ),
        "discretized_gram_seconds": _time(
            lambda: design.gram(weights), repeats, device
        ),
        "dense_solve_seconds": _time(
            lambda: solve_penalized_least_squares(
                dense, *arguments, constraints=constraint
            ),
            repeats,
            device,
        ),
        "discretized_solve_seconds": _time(
            lambda: solve_discretized_penalized_least_squares(
                design, *arguments, constraints=constraint
            ),
            repeats,
            device,
        ),
        "relative_gram_error": error / float(dense_gram.abs().max()),
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--observations", type=int, nargs="+", default=[2_000, 20_000, 200_000]
    )
    parser.add_argument("--distinct", type=int, default=100)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    arguments = parser.parse_args()
    device = torch.device(arguments.device)
    print(
        json.dumps(
            {
                "device": str(device),
                "platform": platform.platform(),
                "torch": torch.__version__,
                "threads": torch.get_num_threads(),
                "results": [
                    benchmark(
                        count, arguments.distinct, arguments.repeats, device
                    )
                    for count in arguments.observations
                ],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
