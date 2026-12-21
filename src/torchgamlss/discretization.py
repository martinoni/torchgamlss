"""Structured crossproducts for designs with repeated covariate values.

Large additive designs rarely contain as many distinct covariate values as
observations. Each marginal basis is therefore evaluated once per distinct
value and combined with observation index vectors. Weighted crossproducts
aggregate the working weights over the index grid and contract one margin at
a time, so the full observation-level design is never formed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from torchgamlss.penalties import (
    PenalizedLeastSquaresResult,
    _constraint_null_space,
    _symmetrize,
    _validate_penalty_components,
)
from torchgamlss.smooths import SmoothTerm, TensorProductSmooth, row_tensor_product


@dataclass(frozen=True)
class DiscretizedCovariate:
    """Distinct covariate values and the observation-to-value index.

    ``values`` has shape ``(m,)`` for a scalar covariate or ``(m, d)`` for a
    joint covariate used by an isotropic smooth.
    """

    values: Tensor
    index: Tensor

    def __post_init__(self) -> None:
        if self.values.ndim not in {1, 2} or self.values.shape[0] < 1:
            raise ValueError("values must be a non-empty vector or matrix")
        if (
            not self.values.is_floating_point()
            or not torch.isfinite(self.values).all()
        ):
            raise ValueError("values must be finite and floating-point")
        if self.index.ndim != 1 or self.index.shape[0] < 1:
            raise ValueError("index must be a non-empty vector")
        if self.index.dtype != torch.long:
            raise ValueError("index must use torch.long")
        if self.index.device != self.values.device:
            raise ValueError("index and values must share a device")
        if int(self.index.min()) < 0 or int(self.index.max()) >= len(self.values):
            raise ValueError("index refers to values outside the available range")

    @classmethod
    def from_data(
        cls,
        covariate: Tensor,
        *,
        max_values: int | None = None,
    ) -> DiscretizedCovariate:
        """Index the distinct values of a covariate.

        Without ``max_values`` the representation is exact. Otherwise each
        coordinate with more distinct values is rounded to an equally spaced
        grid of ``max_values`` points over its range, which moves a value by
        at most half a grid step.
        """
        if not isinstance(covariate, Tensor) or covariate.ndim not in {1, 2}:
            raise ValueError("covariate must be a vector or matrix")
        if covariate.numel() < 1:
            raise ValueError("covariate must not be empty")
        if not covariate.is_floating_point() or not torch.isfinite(covariate).all():
            raise ValueError("covariate must be finite and floating-point")
        rounded = covariate
        if max_values is not None:
            if (
                isinstance(max_values, bool)
                or not isinstance(max_values, int)
                or max_values < 2
            ):
                raise ValueError("max_values must be an integer of at least 2")
            columns = covariate.reshape(covariate.shape[0], -1).unbind(dim=1)
            rounded = torch.stack(
                [_round_to_grid(column, max_values) for column in columns],
                dim=1,
            ).reshape(covariate.shape)
        values, index = torch.unique(rounded, dim=0, return_inverse=True)
        return cls(values=values, index=index)


def _round_to_grid(column: Tensor, max_values: int) -> Tensor:
    if torch.unique(column).numel() <= max_values:
        return column
    lower = column.min()
    step = (column.max() - lower) / (max_values - 1)
    return lower + torch.round((column - lower) / step) * step


@dataclass(frozen=True)
class DiscretizedTerm:
    """One additive term as marginal bases at distinct covariate values.

    ``margins`` pairs a covariate name with a basis that has one row per
    distinct value. Several margins represent a row-wise Kronecker product,
    and no margin represents an intercept. ``transform`` maps the fitted
    coefficients to the Kronecker coefficients, for example after absorbing
    an identifiability constraint.
    """

    margins: tuple[tuple[str, Tensor], ...] = ()
    transform: Tensor | None = None

    @classmethod
    def from_smooth(
        cls,
        smooth: SmoothTerm,
        covariate_names: str | Sequence[str],
        covariates: Mapping[str, DiscretizedCovariate],
    ) -> DiscretizedTerm:
        """Evaluate a smooth at the distinct values of its covariates.

        Tensor-product smooths take one name per margin. Every other smooth,
        including an isotropic multivariate one, takes a single name.
        """
        names = (
            (covariate_names,)
            if isinstance(covariate_names, str)
            else tuple(covariate_names)
        )
        for name in names:
            if name not in covariates:
                raise ValueError(f"unknown discretized covariate: {name!r}")
        with torch.no_grad():
            if isinstance(smooth, TensorProductSmooth):
                if len(names) != len(smooth.marginals):
                    raise ValueError(
                        "a tensor smooth requires one covariate name per margin"
                    )
                return cls(
                    margins=tuple(
                        (
                            name,
                            marginal.design(covariates[name].values)
                            @ smooth._marginal_transform(position),
                        )
                        for position, (name, marginal) in enumerate(
                            zip(names, smooth.marginals, strict=True)
                        )
                    ),
                    transform=smooth._coefficient_transform,
                )
            if len(names) != 1:
                raise ValueError(
                    "a smooth that is not a tensor product requires one "
                    "covariate name; index multivariate locations jointly"
                )
            return cls(
                margins=((names[0], smooth.design(covariates[names[0]].values)),)
            )

    @property
    def kronecker_size(self) -> int:
        return math.prod(basis.shape[1] for _, basis in self.margins)

    @property
    def coefficient_count(self) -> int:
        return (
            self.kronecker_size
            if self.transform is None
            else self.transform.shape[1]
        )


class DiscretizedDesign:
    """Additive model matrix stored as marginal bases and index vectors.

    A pair of terms is aggregated over the grid of its distinct covariate
    values when that grid is no larger than ``grid_ratio`` times the number
    of observations. For a larger joint grid, the weighted rows of one term
    are aggregated over the grid of the other; if neither grid is small
    enough, the block is accumulated from dense rows. Both fallbacks work in
    chunks of at most ``chunk_size`` observations and are exact.
    """

    def __init__(
        self,
        covariates: Mapping[str, DiscretizedCovariate],
        terms: Sequence[DiscretizedTerm],
        *,
        grid_ratio: float = 1.0,
        chunk_size: int = 16_384,
    ) -> None:
        self.covariates = dict(covariates)
        self.terms = tuple(terms)
        if not self.covariates:
            raise ValueError("at least one discretized covariate is required")
        if not self.terms:
            raise ValueError("at least one discretized term is required")
        if not math.isfinite(grid_ratio) or grid_ratio < 0:
            raise ValueError("grid_ratio must be finite and non-negative")
        if (
            isinstance(chunk_size, bool)
            or not isinstance(chunk_size, int)
            or chunk_size < 1
        ):
            raise ValueError("chunk_size must be a positive integer")
        reference = next(iter(self.covariates.values()))
        self.dtype = reference.values.dtype
        self.device = reference.values.device
        self.observation_count = reference.index.shape[0]
        self.grid_ratio = grid_ratio
        self.chunk_size = chunk_size
        for name, covariate in self.covariates.items():
            if covariate.index.shape[0] != self.observation_count:
                raise ValueError(
                    f"covariate {name!r} has a different number of observations"
                )
            self._validate_tensor(covariate.values, f"covariate {name!r}")
        for position, term in enumerate(self.terms):
            names = [name for name, _ in term.margins]
            if len(set(names)) != len(names):
                raise ValueError(f"term {position} repeats a covariate")
            for name, basis in term.margins:
                if name not in self.covariates:
                    raise ValueError(f"unknown discretized covariate: {name!r}")
                if (
                    basis.ndim != 2
                    or basis.shape[0] != len(self.covariates[name].values)
                    or basis.shape[1] < 1
                ):
                    raise ValueError(
                        f"term {position} needs one basis row per distinct "
                        f"value of {name!r}"
                    )
                self._validate_tensor(basis, f"term {position} basis")
            if term.transform is not None:
                if (
                    term.transform.ndim != 2
                    or term.transform.shape[0] != term.kronecker_size
                    or term.transform.shape[1] < 1
                ):
                    raise ValueError(f"term {position} transform has a wrong shape")
                self._validate_tensor(term.transform, f"term {position} transform")
        slices = []
        start = 0
        for term in self.terms:
            slices.append(slice(start, start + term.coefficient_count))
            start += term.coefficient_count
        self.term_slices = tuple(slices)
        self.shape = (self.observation_count, start)

    def _validate_tensor(self, value: Tensor, context: str) -> None:
        if value.dtype != self.dtype or value.device != self.device:
            raise ValueError(f"{context} must match the design dtype and device")
        if not torch.isfinite(value).all():
            raise ValueError(f"{context} must be finite")

    def _validate_vector(self, value: Tensor, length: int, context: str) -> None:
        if value.ndim != 1 or value.shape[0] != length:
            raise ValueError(f"{context} must be a vector of length {length}")
        self._validate_tensor(value, context)

    def _uses_grid(self, names: Sequence[str]) -> bool:
        size = math.prod(len(self.covariates[name].values) for name in names)
        return size <= max(self.grid_ratio * self.observation_count, 1.0)

    def _aggregate(self, values: Tensor, names: Sequence[str]) -> Tensor:
        """Sum observation values over the grid of distinct covariate values."""
        shape = tuple(len(self.covariates[name].values) for name in names)
        if not shape:
            return values.sum()
        return (
            values.new_zeros(math.prod(shape))
            .index_add(0, self._grid_index(names), values)
            .reshape(shape)
        )

    def _grid_index(self, names: Sequence[str]) -> Tensor:
        index = self.covariates[names[0]].index
        for name in names[1:]:
            covariate = self.covariates[name]
            index = index * len(covariate.values) + covariate.index
        return index

    def _chunks(self) -> list[slice]:
        return [
            slice(start, min(start + self.chunk_size, self.observation_count))
            for start in range(0, self.observation_count, self.chunk_size)
        ]

    def _rows(self, term: DiscretizedTerm, rows: slice) -> Tensor:
        """Return Kronecker-coordinate rows of one term."""
        if not term.margins:
            return torch.ones(
                (rows.stop - rows.start, 1),
                dtype=self.dtype,
                device=self.device,
            )
        return row_tensor_product(
            tuple(
                basis.index_select(0, self.covariates[name].index[rows])
                for name, basis in term.margins
            )
        )

    def matmul(self, coefficients: Tensor) -> Tensor:
        """Return ``X @ coefficients``."""
        self._validate_vector(coefficients, self.shape[1], "coefficients")
        result = coefficients.new_zeros(self.observation_count)
        for term, position in zip(self.terms, self.term_slices, strict=True):
            local = coefficients[position]
            if term.transform is not None:
                local = term.transform @ local
            names = [name for name, _ in term.margins]
            if not names:
                result = result + local
            elif len(names) == 1:
                values = term.margins[0][1] @ local
                result = result + values.index_select(
                    0, self.covariates[names[0]].index
                )
            elif self._uses_grid(names):
                surface = local.reshape([basis.shape[1] for _, basis in term.margins])
                for _, basis in term.margins:
                    surface = torch.tensordot(surface, basis, dims=([0], [1]))
                result = result + surface.reshape(-1).index_select(
                    0, self._grid_index(names)
                )
            else:
                result = result + torch.cat(
                    [self._rows(term, rows) @ local for rows in self._chunks()]
                )
        return result

    def crossproduct(self, values: Tensor) -> Tensor:
        """Return ``X.T @ values`` for one value per observation."""
        self._validate_vector(values, self.observation_count, "values")
        blocks = []
        for term in self.terms:
            names = [name for name, _ in term.margins]
            if len(names) <= 1 or self._uses_grid(names):
                block = self._aggregate(values, names)
                for _, basis in term.margins:
                    block = torch.tensordot(block, basis, dims=([0], [0]))
                block = block.reshape(-1)
            else:
                block = sum(
                    self._rows(term, rows).mT @ values[rows]
                    for rows in self._chunks()
                )
            if term.transform is not None:
                block = term.transform.mT @ block
            blocks.append(block)
        return torch.cat(blocks)

    def __matmul__(self, coefficients: Tensor) -> Tensor:
        return self.matmul(coefficients)

    @property
    def ndim(self) -> int:
        return 2

    def _coefficient_block(
        self,
        left: DiscretizedTerm,
        right: DiscretizedTerm,
        weights: Tensor,
    ) -> Tensor:
        block = self._gram_block(left, right, weights)
        if left.transform is not None:
            block = left.transform.mT @ block
        if right.transform is not None:
            block = block @ right.transform
        return block

    def cross_gram(self, other: DiscretizedDesign, weights: Tensor) -> Tensor:
        """Return ``X.T @ diag(weights) @ Z`` for another design ``Z``.

        Both designs must have been built from the same covariate objects.
        """
        if self.covariates.keys() != other.covariates.keys() or any(
            other.covariates[name] is not covariate
            for name, covariate in self.covariates.items()
        ):
            raise ValueError("designs must share their discretized covariates")
        self._validate_vector(weights, self.observation_count, "weights")
        return torch.cat(
            [
                torch.cat(
                    [
                        self._coefficient_block(left, right, weights)
                        for right in other.terms
                    ],
                    dim=1,
                )
                for left in self.terms
            ]
        )

    def gram(self, weights: Tensor) -> Tensor:
        """Return ``X.T @ diag(weights) @ X``.

        Weights may be negative, as in an observed-information Newton step.
        """
        self._validate_vector(weights, self.observation_count, "weights")
        rows: list[list[Tensor]] = [[] for _ in self.terms]
        for left_position, left in enumerate(self.terms):
            for right_position in range(left_position, len(self.terms)):
                right = self.terms[right_position]
                rows[left_position].append(
                    self._coefficient_block(left, right, weights)
                )
        full = []
        for left_position in range(len(self.terms)):
            lower = [
                rows[other][left_position - other].mT
                for other in range(left_position)
            ]
            full.append(torch.cat((*lower, *rows[left_position]), dim=1))
        return _symmetrize(torch.cat(full))

    def _gram_block(
        self,
        left: DiscretizedTerm,
        right: DiscretizedTerm,
        weights: Tensor,
    ) -> Tensor:
        left_bases = dict(left.margins)
        right_bases = dict(right.margins)
        names = list(dict.fromkeys((*left_bases, *right_bases)))
        if len(names) == 1:
            # One shared covariate, possibly against an intercept.
            aggregated = self._aggregate(weights, names)
            ones = aggregated.new_ones((aggregated.shape[0], 1))
            left_basis = left_bases.get(names[0], ones)
            right_basis = right_bases.get(names[0], ones)
            return left_basis.mT @ (aggregated.unsqueeze(1) * right_basis)
        if names and not self._uses_grid(names):
            # Prefer aggregating the wider term over its own, smaller grid.
            left_grid = bool(left_bases) and self._uses_grid(tuple(left_bases))
            right_grid = bool(right_bases) and self._uses_grid(tuple(right_bases))
            if left_grid and (
                not right_grid or left.kronecker_size >= right.kronecker_size
            ):
                return self._half_aggregated_block(left, right, weights)
            if right_grid:
                return self._half_aggregated_block(right, left, weights).mT
            return sum(
                self._rows(left, rows).mT
                @ (weights[rows].unsqueeze(1) * self._rows(right, rows))
                for rows in self._chunks()
            )

        block = self._aggregate(weights, names)
        sizes = []
        for name in names:
            ones = weights.new_ones((len(self.covariates[name].values), 1))
            left_basis = left_bases.get(name, ones)
            right_basis = right_bases.get(name, ones)
            sizes += [left_basis.shape[1], right_basis.shape[1]]
            # Each contraction consumes the leading grid axis and appends the
            # flattened pair of coefficient axes.
            block = torch.tensordot(
                block,
                row_tensor_product((left_basis, right_basis)),
                dims=([0], [0]),
            )
        order = [2 * names.index(name) for name in left_bases]
        order += [2 * names.index(name) + 1 for name in right_bases]
        order += [axis for axis in range(len(sizes)) if axis not in order]
        return (
            block.reshape(sizes)
            .permute(order)
            .reshape(left.kronecker_size, right.kronecker_size)
        )

    def _half_aggregated_block(
        self,
        gridded: DiscretizedTerm,
        other: DiscretizedTerm,
        weights: Tensor,
    ) -> Tensor:
        """Aggregate weighted rows of one term over the grid of the other."""
        names = [name for name, _ in gridded.margins]
        shape = [len(self.covariates[name].values) for name in names]
        index = self._grid_index(names)
        block = weights.new_zeros((math.prod(shape), other.kronecker_size))
        for rows in self._chunks():
            block = block.index_add(
                0,
                index[rows],
                weights[rows].unsqueeze(1) * self._rows(other, rows),
            )
        block = block.reshape(*shape, other.kronecker_size)
        for _, basis in gridded.margins:
            block = torch.tensordot(block, basis, dims=([0], [0]))
        # The untouched coefficient axis now leads the contracted margins.
        return block.reshape(other.kronecker_size, gridded.kronecker_size).mT

    def to_dense(self) -> Tensor:
        """Materialize the observation-level design, mainly for validation."""
        columns = []
        everything = slice(0, self.observation_count)
        for term in self.terms:
            block = self._rows(term, everything)
            columns.append(block if term.transform is None else block @ term.transform)
        return torch.cat(columns, dim=1)


def solve_discretized_penalized_least_squares(
    design: DiscretizedDesign,
    response: Tensor,
    weights: Tensor,
    penalty_matrices: Sequence[Tensor],
    smoothing_parameters: Sequence[float | Tensor],
    *,
    constraints: Tensor | None = None,
) -> PenalizedLeastSquaresResult:
    """Solve the penalized problem of ``solve_penalized_least_squares()``.

    The design is only accessed through structured products. Unlike the dense
    solver, which factorizes the augmented design, this function uses a
    diagonally scaled Cholesky factorization of the normal equations. It
    therefore squares the design condition number and rejects systems that
    are numerically singular on that scale.
    """
    design._validate_vector(response, design.shape[0], "response")
    design._validate_vector(weights, design.shape[0], "weights")
    if (weights < 0).any() or weights.sum() <= 0:
        raise ValueError(
            "weights must be non-negative with at least one positive value"
        )
    gram = design.gram(weights)
    components = _validate_penalty_components(
        gram,
        penalty_matrices,
        smoothing_parameters,
    )
    _, constraint_rank, null_space = _constraint_null_space(gram, constraints)
    combined_penalty = torch.zeros_like(gram)
    for matrix, smoothing_parameter, _ in components:
        combined_penalty = combined_penalty + smoothing_parameter * matrix
    combined_penalty = _symmetrize(combined_penalty)
    if not torch.isfinite(combined_penalty).all():
        raise ValueError("combined penalty matrix must be finite")

    reduced_gram = _symmetrize(null_space.mT @ gram @ null_space)
    system = _symmetrize(
        reduced_gram + null_space.mT @ combined_penalty @ null_space
    )
    diagonal = system.diagonal()
    if bool((diagonal <= 0).any()):
        raise ValueError(
            "penalized system is rank deficient after applying constraints"
        )
    scale = diagonal.rsqrt()
    scaled = _symmetrize(scale.unsqueeze(1) * system * scale.unsqueeze(0))
    tolerance = 10.0 * torch.finfo(gram.dtype).eps * scaled.shape[0]
    if float(torch.linalg.eigvalsh(scaled.detach())[0]) <= tolerance:
        raise ValueError(
            "penalized system is rank deficient after applying constraints"
        )
    factor = torch.linalg.cholesky(scaled)

    def solve(right_hand_side: Tensor) -> Tensor:
        return scale.unsqueeze(1) * torch.cholesky_solve(
            scale.unsqueeze(1) * right_hand_side,
            factor,
        )

    moment = null_space.mT @ design.crossproduct(weights * response)
    coefficients = null_space @ solve(moment.unsqueeze(1)).squeeze(1)
    return PenalizedLeastSquaresResult(
        coefficients=coefficients,
        fitted_values=design.matmul(coefficients),
        effective_degrees_of_freedom=torch.trace(solve(reduced_gram)),
        combined_penalty_matrix=combined_penalty,
        constraint_null_space=null_space,
        penalty_ranks=tuple(rank for _, _, rank in components),
        constraint_rank=constraint_rank,
        reduced_system_condition_number=torch.linalg.cond(system),
    )
