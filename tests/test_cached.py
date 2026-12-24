from __future__ import annotations

import os
import subprocess  # ruff: ignore[suspicious-subprocess-import]
import sys
from textwrap import dedent
from typing import TYPE_CHECKING

import numpy as np
import pytest
import qrules
import sympy as sp
from ampform.sympy._cache import get_readable_hash

from ampform_dpd import DalitzPlotDecompositionBuilder
from ampform_dpd.adapter.qrules import normalize_state_ids, to_three_body_decay
from ampform_dpd.dynamics.builder import formulate_breit_wigner_with_form_factor
from ampform_dpd.io.cached import _lambdify_impl, lambdify

if TYPE_CHECKING:
    from pathlib import Path

    from qrules.transition import ReactionInfo

    from ampform_dpd import AmplitudeModel


@pytest.fixture(scope="session")
def reaction() -> ReactionInfo:
    return qrules.generate_transitions(
        initial_state=[("J/psi(1S)", [+1])],
        final_state=["K0", ("Sigma+", [+0.5]), ("p~", [+0.5])],
        allowed_interaction_types="strong",
        allowed_intermediate_particles=[
            "N(1650)+",  # largest branching fraction
            "N(1675)+",  # high LS couplings
            "Sigma(1385)",  # largest branching fraction
            "Sigma(1775)",  # high LS couplings
        ],
        formalism="canonical-helicity",
    )


def describe_get_readable_hash():
    @pytest.mark.slow
    @pytest.mark.parametrize(
        "min_ls",
        [pytest.param(True, id="min-ls"), pytest.param(False, id="all-ls")],
    )
    def it_is_reproducible_for_the_full_expression(
        reaction: ReactionInfo, min_ls: bool
    ):
        model = _formulate_model(reaction, min_ls)
        intensity_expr = model.full_expression
        readable_hash = get_readable_hash(intensity_expr)
        assert readable_hash
        assert readable_hash == get_readable_hash(intensity_expr)

    def it_is_unique_for_each_amplitude(reaction: ReactionInfo):
        model = _formulate_model(reaction, min_ls=True)
        hashes = {
            str(k).replace("^", "").replace(" ", ""): get_readable_hash(expr.doit())[:7]
            for k, expr in model.amplitudes.items()
        }
        assert len(hashes) == 24
        assert len(set(hashes.values())) == len(hashes)
        assert {name[:2] for name in hashes} == {"A2", "A3"}
        repeated_hashes = {
            str(key).replace("^", "").replace(" ", ""): get_readable_hash(
                expression.doit()
            )[:7]
            for key, expression in model.amplitudes.items()
        }
        assert hashes == repeated_hashes


def describe_lambdify():
    @pytest.mark.parametrize(
        ("jax_enable_x64", "expected_dtype"),
        [(None, "float64"), ("1", "float64"), ("0", "float32")],
    )
    def it_respects_the_jax_precision_setting(
        jax_enable_x64: str | None, expected_dtype: str, tmp_path: Path
    ):
        env = {k: v for k, v in os.environ.items() if k != "JAX_ENABLE_X64"}
        env |= {"COMPWA_CACHE_DIR": str(tmp_path), "JAX_PLATFORMS": "cpu"}
        if jax_enable_x64 is not None:
            env["JAX_ENABLE_X64"] = jax_enable_x64
        script = dedent("""
            import jax.numpy as jnp
            import sympy as sp
            from ampform_dpd.io.cached import lambdify

            func = lambdify(sp.Symbol("x") ** 2, backend="jax")
            print(func({"x": jnp.linspace(0, 1, 3)}).dtype)
        """)
        for _ in ["no cache", "cache on disk"]:
            output = subprocess.check_output(  # ruff: ignore[subprocess-without-shell-equals-true]
                [sys.executable, "-c", script], env=env, text=True
            )
            assert output.split()[-1] == expected_dtype

    @pytest.mark.parametrize("parametrized", [False, True])
    def it_creates_a_function_without_disk_cache(
        parametrized: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        monkeypatch.setenv("COMPWA_CACHE_DIR", str(tmp_path))
        a, x = sp.symbols("a x")
        if parametrized:
            func = lambdify(a * x**2, {a: 2.0}, backend="numpy")
            assert func.parameters == {"a": 2.0}
        else:
            func = lambdify(a * x**2, backend="numpy")
        assert func({"a": np.array(2.0), "x": np.array([1.0, 2.0])}).tolist() == [
            2.0,
            8.0,
        ]

    @pytest.mark.parametrize("cache_type", ["memory", "disk"])
    def it_keeps_the_given_parameter_order(
        cache_type: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ):
        monkeypatch.setattr("ampform.sympy._cache._get_cache_dir", lambda: tmp_path)
        _lambdify_impl.cache_clear()
        a, b, x = sp.symbols("a b x")
        data = {"x": np.array([1.0, 2.0])}
        for parameters in ({b: 3.0, a: 2.0}, {a: 2.0, b: 3.0}):
            func = lambdify(a * x + b, parameters, backend="numpy")
            assert list(func.parameters) == [str(symbol) for symbol in parameters]
            assert func(data).tolist() == [5.0, 7.0]
            if cache_type == "disk":
                _lambdify_impl.cache_clear()
        assert len([path for path in tmp_path.rglob("*") if path.is_file()]) == 1

    def it_does_not_share_parameter_updates():
        a, x = sp.symbols("a x")
        func = lambdify(a * x, {a: 2.0}, backend="numpy")
        func.update_parameters({"a": 5.0})
        assert lambdify(a * x, {a: 2.0}, backend="numpy").parameters == {"a": 2.0}

    @pytest.mark.parametrize("supports_backend", [False, True])
    def it_passes_the_backend_if_tensorwaves_supports_it(
        supports_backend: bool, monkeypatch: pytest.MonkeyPatch
    ):
        def create_without_backend(function, argument_order, parameters):
            return {"parameters": parameters}

        def create_with_backend(function, argument_order, parameters, backend=None):
            return {"parameters": parameters, "backend": backend}

        monkeypatch.setattr(
            "ampform_dpd.io.cached.ParametrizedBackendFunction",
            create_with_backend if supports_backend else create_without_backend,
        )
        a, x = sp.symbols("a x")
        arguments = lambdify(a * x, {a: 2.0}, backend="numpy")
        expected = {"parameters": {"a": 2.0}}
        if supports_backend:
            expected["backend"] = "numpy"
        assert arguments == expected


def _formulate_model(reaction: ReactionInfo, min_ls: bool) -> AmplitudeModel:
    transitions = normalize_state_ids(reaction.transitions)
    decay = to_three_body_decay(transitions, min_ls=min_ls)
    builder = DalitzPlotDecompositionBuilder(decay, min_ls=min_ls)
    for chain in builder.decay.chains:
        builder.dynamics_choices.register_builder(
            chain, formulate_breit_wigner_with_form_factor
        )
    return builder.formulate(reference_subsystem=2)
