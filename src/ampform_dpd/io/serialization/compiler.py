from __future__ import annotations

# cspell:ignore setrecursionlimit
import importlib.util
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import sympy as sp

if sys.version_info >= (3, 13):
    from typing import TypeIs
else:
    from typing_extensions import TypeIs

from ampform_dpd.io.cached import lambdify
from ampform_dpd.io.serialization.kinematics import (
    formulate_kinematic_map,
    has_coordinate_metadata,
)

if TYPE_CHECKING:
    from collections.abc import Generator, Iterable, Mapping

    from tensorwaves.interface import Function

    from ampform_dpd import AmplitudeModel, DefinedExpression
    from ampform_dpd.io.serialization.workspace import Workspace


@dataclass(frozen=True)
class CompiledWorkspace:
    """Numerical callables compiled from a symbolic serialization workspace."""

    workspace: Workspace
    backend: str
    functions: Mapping[str, Function]
    coordinate_maps: Mapping[str, Mapping[str, Function]]
    coordinates: Mapping[str, tuple[str, str]]


def compile_workspace(
    workspace: Workspace,
    *,
    backend: str,
    targets: Iterable[str] | None = None,
    coordinates: Iterable[str] | None = None,
    parameter_overrides: Mapping[sp.Basic, Any] | None = None,
) -> CompiledWorkspace:
    r"""Compile selected targets through TensorWaves.

    The ``coordinates`` option selects two independent Mandelstam invariants for
    distributions. By default, they are inferred from the serialized coordinate metadata
    or, if a distribution has none, are :math:`\sigma_1` and :math:`\sigma_2`.
    ``parameter_overrides`` are applied without mutating the symbolic workspace.
    """
    _validate_backend(backend)
    selected_targets = _select_targets(workspace, targets)
    distribution_names = {
        target for target in selected_targets if target in workspace.distributions
    }
    symbolic_maps = {
        name: formulate_kinematic_map(workspace, name)
        for name in distribution_names
        if has_coordinate_metadata(workspace, name)
    }
    selected_coordinates = {
        name: _select_coordinates(workspace, name, symbolic_maps.get(name), coordinates)
        for name in distribution_names
    }
    compiled = {
        target: _compile_target(
            workspace,
            target,
            backend,
            coordinates=selected_coordinates.get(target),
            parameter_overrides=parameter_overrides,
        )
        for target in selected_targets
    }
    coordinate_maps = {
        name: _compile_coordinate_map(workspace, name, symbolic_map, backend)
        for name, symbolic_map in symbolic_maps.items()
    }
    return CompiledWorkspace(
        workspace=workspace,
        backend=backend,
        functions=MappingProxyType(compiled),
        coordinate_maps=MappingProxyType(coordinate_maps),
        coordinates=MappingProxyType(selected_coordinates),
    )


def _validate_backend(backend: str) -> None:
    module_name = {"numpy": "numpy", "jax": "jax"}.get(backend)
    if module_name is None:
        msg = f"Unsupported numerical backend {backend!r}; choose 'numpy' or 'jax'"
        raise ValueError(msg)
    if importlib.util.find_spec(module_name) is None:
        msg = f"Backend {backend!r} requires the optional {module_name!r} package"
        raise ImportError(msg)


def _select_targets(
    workspace: Workspace, targets: Iterable[str] | None
) -> tuple[str, ...]:
    available = set(workspace.functions) | set(workspace.distributions)
    if targets is None:
        checksum_targets = tuple(
            dict.fromkeys(checksum["distribution"] for checksum in workspace.checksums)
        )
        selected = checksum_targets or tuple(sorted(available))
    else:
        selected = tuple(dict.fromkeys(targets))
    missing = sorted(set(selected) - available)
    if missing:
        msg = f"Unknown compilation targets: {', '.join(missing)}"
        raise KeyError(msg)
    return selected


def _compile_target(
    workspace: Workspace,
    target: str,
    backend: str,
    coordinates: tuple[str, str] | None,
    parameter_overrides: Mapping[sp.Basic, Any] | None,
) -> Function:
    if target in workspace.functions:
        expression = _prepare_function(workspace.functions[target], parameter_overrides)
    else:
        if coordinates is None:
            msg = f"Missing invariant coordinates for distribution {target!r}"
            raise ValueError(msg)
        expression = _prepare_distribution(
            workspace.distributions[target], coordinates, parameter_overrides
        )
    with _deep_compilation():
        return lambdify(expression, backend=backend)


@contextmanager
def _deep_compilation() -> Generator[None]:
    """Temporarily raise the recursion limit for compiling deeply nested code.

    Before Python 3.12, the bytecode compiler derives its depth limit from the recursion
    limit, so large serialized models raise a `RecursionError` during lambdification.
    """
    if sys.version_info >= (3, 12):
        yield
        return
    old_limit = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old_limit, 3_000))
    try:
        yield
    finally:
        sys.setrecursionlimit(old_limit)


def _prepare_function(
    function: DefinedExpression,
    parameter_overrides: Mapping[sp.Basic, Any] | None,
) -> sp.Expr:
    """Keep constants symbolic when substitution replaces the entire expression."""
    expression = function.expression.xreplace(function.subexpressions)
    parameters = _apply_parameter_overrides(function.parameters, parameter_overrides)
    return sp.sympify(expression.doit().xreplace(parameters))


def _prepare_distribution(
    model: AmplitudeModel,
    coordinates: tuple[str, str],
    parameter_overrides: Mapping[sp.Basic, Any] | None,
) -> sp.Expr:
    from ampform_dpd.io import cached  # ruff: ignore[import-outside-top-level]

    expression = cached.unfold(model)  # ty: ignore[invalid-argument-type]
    expression = cached.xreplace(expression, model.variables)
    invariants = {str(symbol): symbol for symbol in model.invariants}
    dependent_name, *_ = set(invariants) - set(coordinates)
    dependent = invariants[dependent_name]
    dependent_expression = model.invariants[dependent].xreplace(model.masses).doit()
    expression = cached.xreplace(expression, {dependent: dependent_expression})
    parameters = _apply_parameter_overrides(
        model.parameter_defaults, parameter_overrides
    )
    expression = cached.xreplace(expression, parameters)
    return cached.doit(expression)


def _select_coordinates(
    workspace: Workspace,
    distribution: str,
    symbolic_map: Mapping[sp.Symbol, sp.Expr] | None,
    coordinates: Iterable[str] | None,
) -> tuple[str, str]:
    model = workspace.distributions[distribution]
    invariant_names = {str(symbol) for symbol in model.invariants}
    if coordinates is None:
        if symbolic_map is None:
            dependent = max(invariant_names)
        else:
            dependent = str(next(iter(symbolic_map)))
        selected = tuple(sorted(invariant_names - {dependent}))
        if _is_coordinate_pair(selected):
            return selected
        msg = f"Expected three distribution invariants; found {sorted(invariant_names)}"
        raise ValueError(msg)
    selected = tuple(dict.fromkeys(map(str, coordinates)))
    if not _is_coordinate_pair(selected) or not set(selected) < invariant_names:
        expected = ", ".join(sorted(invariant_names))
        msg = (
            "Distribution coordinates require two distinct invariants from "
            f"{expected}; received {selected}"
        )
        raise ValueError(msg)
    return selected


def _is_coordinate_pair(value: tuple[str, ...], /) -> TypeIs[tuple[str, str]]:
    return len(value) == 2  # ruff: ignore[magic-value-comparison]


def _apply_parameter_overrides(
    defaults: Mapping[sp.Basic, Any],
    overrides: Mapping[sp.Basic, Any] | None,
) -> dict[sp.Basic, Any]:
    parameters = dict(defaults)
    if overrides is not None:
        parameters.update({
            symbol: value for symbol, value in overrides.items() if symbol in defaults
        })
    return parameters


def _compile_coordinate_map(
    workspace: Workspace,
    distribution: str,
    symbolic_map: Mapping[sp.Symbol, sp.Expr],
    backend: str,
) -> Mapping[str, Function]:
    masses = workspace.distributions[distribution].masses
    return MappingProxyType({
        str(symbol): lambdify(expression.doit().xreplace(masses), backend=backend)
        for symbol, expression in symbolic_map.items()
    })
