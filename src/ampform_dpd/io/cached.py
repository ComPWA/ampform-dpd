"""Handy aliases for working with cached SymPy expressions and lambdification."""

from __future__ import annotations

import inspect
from functools import cache
from typing import TYPE_CHECKING, Any, overload

import cloudpickle
from ampform.sympy._cache import cache_to_disk  # ruff: ignore[import-private-name]
from ampform.sympy.cached import doit, simplify, subs, trigsimp, unfold, xreplace
from frozendict import frozendict
from tensorwaves.config import _initialize_jax  # ruff: ignore[import-private-name]
from tensorwaves.function import ParametrizedBackendFunction
from tensorwaves.function.sympy import create_function, create_parametrized_function

if TYPE_CHECKING:
    from collections.abc import Mapping

    import sympy as sp
    from tensorwaves.function import PositionalArgumentFunction
    from tensorwaves.interface import Function, ParameterValue, ParametrizedFunction

__all__ = [
    "doit",
    "lambdify",
    "simplify",
    "subs",
    "trigsimp",
    "unfold",
    "xreplace",
]


@overload
def lambdify(expr: sp.Expr, *, backend: str = "jax") -> PositionalArgumentFunction: ...
@overload
def lambdify(
    expr: sp.Expr,
    parameters: Mapping[sp.Basic, ParameterValue],
    *,
    backend: str = "jax",
) -> ParametrizedBackendFunction: ...
def lambdify(
    expr: sp.Expr,
    parameters: Mapping[sp.Basic, ParameterValue] | None = None,
    *,
    backend: str = "jax",
) -> ParametrizedFunction | Function:
    """Lambdify a SymPy `~sympy.core.expr.Expr` and cache the result to disk.

    The cached result is fetched from disk if the hash of the expression is the same as
    the hash embedded in the filename.

    The hash does not depend on the order of the ``parameters``. The returned function
    always lists its parameters in the order in which they were given, and each call
    returns a new function object, so that updating its parameters does not affect other
    functions that were created from the same expression.

    Args:
        expr: A `sympy.Expr <sympy.core.expr.Expr>` on which to call
            :func:`~tensorwaves.function.sympy.create_function` or
            :func:`~tensorwaves.function.sympy.create_parametrized_function`.

        parameters: Specify this argument in order to create a
            `~tensorwaves.function.ParametrizedBackendFunction` instead of a
            `~tensorwaves.function.PositionalArgumentFunction`.

        backend: The choice of backend for the created numerical function.
            **WARNING**: this function has only been tested for ``backend="jax"``!

    .. seealso::

        :mod:`ampform.sympy.cached`
    """
    if isinstance(parameters, str):
        backend = parameters
        parameters = None
    if backend == "jax":
        _initialize_jax()
    if parameters is None:
        return _lambdify_impl(expr, backend=backend)
    cached_function = _lambdify_impl(expr, frozendict(parameters), backend=backend)
    return ParametrizedBackendFunction(
        function=cached_function.function,
        argument_order=cached_function.argument_order,
        parameters={str(symbol): value for symbol, value in parameters.items()},
        **_create_backend_argument(backend),
    )


def _create_backend_argument(backend: str) -> dict[str, Any]:
    """Create the ``backend`` argument if the installed TensorWaves supports it.

    TensorWaves v0.5.0 and older do not have this argument. Newer versions need it to
    determine the backend of an estimator from its function.
    """
    signature = inspect.signature(ParametrizedBackendFunction)
    if "backend" in signature.parameters:
        return {"backend": backend}
    return {}


@cache
@cache_to_disk(
    dump_function=cloudpickle.dump,
    function_name="lambdify",
    dependencies=["cloudpickle", "ampform", "jax", "sympy"],
)
def _lambdify_impl(
    expr: sp.Expr,
    parameters: frozendict[sp.Basic, ParameterValue] | None = None,
    *,
    backend: str = "jax",
):
    if parameters is None:
        return create_function(expr, backend)
    return create_parametrized_function(expr, parameters, backend)
