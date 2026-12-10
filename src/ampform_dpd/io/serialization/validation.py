from __future__ import annotations

# cspell:ignore errstate
import math
import re
import warnings
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import numpy as np

from ampform_dpd.io.serialization.compiler import CompiledWorkspace, compile_workspace

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ampform_dpd.io.serialization.workspace import Workspace


@dataclass(frozen=True)
class ChecksumResult:
    """Structured result of evaluating one serialized checksum.

    A failed result has a `diagnostic` explaining the failure. Its `value` is `None` if
    evaluation did not complete, and its `reference` is `None` if the serialized
    reference could not be converted to a number.
    """

    target: str
    point_name: str
    point: Mapping[str, float | complex]
    reference: float | complex | None
    value: float | complex | None
    difference: float
    passed: bool
    diagnostic: str | None = None


def validate_checksums(
    workspace_or_compiled: Workspace | CompiledWorkspace,
    *,
    backend: str = "jax",
    atol: float = 1e-10,
    rtol: float = 1e-7,
) -> tuple[ChecksumResult, ...]:
    """Evaluate serialized checksums without aborting on individual failures.

    A checksum passes when ``abs(value - reference) <= atol + rtol * abs(reference)``.
    Compilation, point conversion, evaluation, and non-finite output failures are
    returned as failed records with diagnostics.

    :param workspace_or_compiled: Symbolic workspace to compile on demand, or a
        previously compiled workspace.
    :param backend: Numerical backend used when compiling a symbolic workspace.
    :param atol: Absolute tolerance for the checksum comparison.
    :param rtol: Relative tolerance, scaled by the absolute reference value.

    :returns: An immutable result tuple in serialized checksum order.
    """
    if isinstance(workspace_or_compiled, CompiledWorkspace):
        compiled = workspace_or_compiled
        workspace = compiled.workspace
        compilation_diagnostics = {}
    else:
        workspace = workspace_or_compiled
        targets = tuple(
            dict.fromkeys(checksum["distribution"] for checksum in workspace.checksums)
        )
        compiled, compilation_diagnostics = _compile_targets(
            workspace, backend, targets
        )
    points = {point["name"]: point for point in workspace.reference_points}
    return tuple(
        _validate_checksum(
            checksum,
            points,
            compiled,
            compilation_diagnostics,
            atol=atol,
            rtol=rtol,
        )
        for checksum in workspace.checksums
    )


def _compile_targets(
    workspace: Workspace,
    backend: str,
    targets: tuple[str, ...],
) -> tuple[CompiledWorkspace, dict[str, str]]:
    functions = {}
    coordinate_maps = {}
    coordinates = {}
    diagnostics = {}
    for target in targets:
        try:
            compiled_target = compile_workspace(
                workspace, backend=backend, targets=[target]
            )
        except Exception as exception:  # ruff: ignore[blind-except]
            diagnostics[target] = f"{type(exception).__name__}: {exception}"
            continue
        functions.update(compiled_target.functions)
        coordinate_maps.update(compiled_target.coordinate_maps)
        coordinates.update(compiled_target.coordinates)
    return (
        CompiledWorkspace(
            workspace=workspace,
            backend=backend,
            functions=MappingProxyType(functions),
            coordinate_maps=MappingProxyType(coordinate_maps),
            coordinates=MappingProxyType(coordinates),
        ),
        diagnostics,
    )


def _validate_checksum(
    checksum: Mapping[str, Any],
    points: Mapping[str, Mapping[str, Any]],
    compiled: CompiledWorkspace,
    compilation_diagnostics: Mapping[str, str],
    *,
    atol: float,
    rtol: float,
) -> ChecksumResult:
    target = checksum["distribution"]
    point_name = checksum["point"]
    point_definition = points.get(point_name)
    if point_definition is None:
        point = {}
        point_diagnostic = f"Reference point {point_name!r} was not found"
    else:
        try:
            point = _to_point(point_definition, compiled.workspace)
        except Exception as exception:  # ruff: ignore[blind-except]
            point = {}
            point_diagnostic = (
                f"Invalid reference point {point_name!r}: "
                f"{type(exception).__name__}: {exception}"
            )
        else:
            point_diagnostic = None
    immutable_point = MappingProxyType(dict(point))
    try:
        reference = _to_number(checksum["value"])
    except Exception as exception:  # ruff: ignore[blind-except]
        return _failed_result(
            target,
            point_name=point_name,
            point=immutable_point,
            reference=None,
            diagnostic=(
                f"Invalid checksum reference: {type(exception).__name__}: {exception}"
            ),
        )
    failure_diagnostic = point_diagnostic
    compilation_diagnostic = compilation_diagnostics.get(target)
    if failure_diagnostic is None and compilation_diagnostic is not None:
        failure_diagnostic = f"Compilation failed: {compilation_diagnostic}"
    if failure_diagnostic is not None:
        return _failed_result(
            target,
            point_name=point_name,
            point=immutable_point,
            reference=reference,
            diagnostic=failure_diagnostic,
        )
    function = compiled.functions.get(target)
    if function is None:
        return _failed_result(
            target,
            point_name=point_name,
            point=immutable_point,
            reference=reference,
            diagnostic=f"Target {target!r} was not compiled",
        )
    try:
        with np.errstate(invalid="ignore"):
            inputs = _transform_point(target, point, compiled)
            value = _to_number(function(inputs))
    except Exception as exception:  # ruff: ignore[blind-except]
        diagnostic = f"{type(exception).__name__}: {exception}"
        return _failed_result(
            target,
            point_name=point_name,
            point=immutable_point,
            reference=reference,
            diagnostic=diagnostic,
        )
    if not _is_finite(value):
        return _failed_result(
            target,
            point_name=point_name,
            point=immutable_point,
            reference=reference,
            diagnostic="Evaluation produced a non-finite value",
            value=value,
        )
    difference = abs(value - reference)
    passed = difference <= atol + rtol * abs(reference)
    diagnostic = None if passed else "Value differs from the reference beyond tolerance"
    return ChecksumResult(
        target=target,
        point_name=point_name,
        point=immutable_point,
        reference=reference,
        value=value,
        difference=difference,
        passed=passed,
        diagnostic=diagnostic,
    )


def _to_point(
    definition: Mapping[str, Any], workspace: Workspace
) -> dict[str, float | complex]:
    if "final_state" in definition:
        return _to_invariants(definition, workspace)
    return {
        parameter["name"]: _to_number(parameter["value"])
        for parameter in definition["parameters"]
    }


def _to_invariants(
    definition: Mapping[str, Any], workspace: Workspace
) -> dict[str, float | complex]:
    r"""Compute :math:`\sigma_k = (p_i + p_j)^2` from a phase-space point.

    The final-state four-momenta are matched by index, with :math:`(i, j, k)` cyclic.
    """
    momenta = {
        int(item["index"]): np.array([
            float(item["p"][c]) for c in ("E", "px", "py", "pz")
        ])
        for item in definition["final_state"]
    }
    if set(momenta) != {1, 2, 3}:
        msg = f"Expected final-state indices 1, 2, 3, got {sorted(momenta)}"
        raise ValueError(msg)
    masses = _get_domain_masses(definition, workspace)
    for index, momentum in momenta.items():
        mass = masses.get(index)
        if (
            mass is not None
            and abs(_invariant_mass_squared(momentum) - mass**2) > _ON_SHELL_TOLERANCE
        ):
            msg = (
                f"Four-momentum of final state {index} is off shell: "
                f"p² = {_invariant_mass_squared(momentum)}, m² = {mass**2}"
            )
            warnings.warn(msg, category=UserWarning, stacklevel=2)
    return {
        f"sigma{k}": _invariant_mass_squared(momenta[i] + momenta[j])
        for i, j, k in [(2, 3, 1), (3, 1, 2), (1, 2, 3)]
    }


_ON_SHELL_TOLERANCE = 1e-6
"""Maximal deviation in GeV² of :math:`p^2` from :math:`m^2` before warning."""


def _get_domain_masses(
    definition: Mapping[str, Any], workspace: Workspace
) -> dict[int, float]:
    domain_name = definition.get("domain")
    for domain in workspace.definition.get("domains", ()):
        if domain.get("name") == domain_name:
            return {int(s["index"]): float(s["mass"]) for s in domain["final_state"]}
    msg = f"Domain {domain_name!r} of phase-space point {definition['name']!r} was not found"
    raise ValueError(msg)


def _invariant_mass_squared(momentum: np.ndarray) -> float:
    energy, *spatial = momentum
    return float(energy**2 - sum(p**2 for p in spatial))


def _transform_point(
    target: str,
    point: Mapping[str, float | complex],
    compiled: CompiledWorkspace,
) -> dict[str, Any]:
    if target in compiled.workspace.distributions and _is_invariants(point):
        coordinates = compiled.coordinates.get(target, ("sigma1", "sigma2"))
        return {name: point[name] for name in coordinates}
    coordinate_map = compiled.coordinate_maps.get(target)
    if coordinate_map is not None:
        return {
            name: function(dict(point)) for name, function in coordinate_map.items()
        }
    symbolic_function = compiled.workspace.functions.get(target)
    if symbolic_function is not None and len(point) == 1:
        variables = (
            symbolic_function.expression.free_symbols
            - symbolic_function.parameters.keys()
        )
        if len(variables) == 1:
            variable = next(iter(variables))
            return {str(variable): next(iter(point.values()))}
    return {_to_invariant_name(name): value for name, value in point.items()}


def _is_invariants(point: Mapping[str, Any]) -> bool:
    return set(point) == {"sigma1", "sigma2", "sigma3"}


def _to_invariant_name(name: str) -> str:
    match = re.fullmatch(r"m_([123])([123])_sq", name)
    if match is None:
        return name
    i, j = map(int, match.groups())
    if i == j:
        return name
    k, *_ = {1, 2, 3} - {i, j}
    return f"sigma{k}"


def _to_number(value: Any) -> float | complex:
    if isinstance(value, str):
        value = complex(value.replace(" ", "").replace("i", "j"))
    number = complex(value)
    if number.imag == 0:
        return number.real
    return number


def _is_finite(value: complex) -> bool:
    number = complex(value)
    return math.isfinite(number.real) and math.isfinite(number.imag)


def _failed_result(
    target: str,
    *,
    point_name: str,
    point: Mapping[str, float | complex],
    reference: complex | None,
    diagnostic: str,
    value: complex | None = None,
) -> ChecksumResult:
    difference = (
        math.inf if value is None or reference is None else abs(value - reference)
    )
    return ChecksumResult(
        target=target,
        point_name=point_name,
        point=point,
        reference=reference,
        value=value,
        difference=difference,
        passed=False,
        diagnostic=diagnostic,
    )
