from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pytest
import qrules
import sympy as sp
from ampform.dynamics.form_factor import FormFactor
from attrs import evolve

from ampform_dpd import create_mass_symbol
from ampform_dpd.adapter.qrules import normalize_state_ids, to_three_body_decay
from ampform_dpd.decay import LSCoupling, State
from ampform_dpd.dynamics.builder import BreitWignerBuilder, get_mandelstam_s
from ampform_dpd.io.serialization.decay import to_decay
from ampform_dpd.io.serialization.dynamics import (
    formulate_dynamics,
    formulate_form_factor,
)

if TYPE_CHECKING:
    from ampform_dpd import DefinedExpression
    from ampform_dpd.decay import ThreeBodyDecayChain

_DOC_DIRECTORY = Path(__file__).parent.parent.parent / "docs"


@pytest.fixture(scope="module")
def decay_chains() -> tuple[ThreeBodyDecayChain, ...]:
    reaction = qrules.generate_transitions(
        initial_state="D0",
        final_state=["K-", "pi+", "pi0"],
        allowed_intermediate_particles=["K*(892)", "rho(770)"],
        formalism="canonical-helicity",
    )
    transitions = normalize_state_ids(reaction.transitions)
    return to_three_body_decay(transitions, min_ls=True).chains


def describe_BreitWignerBuilder():
    def it_matches_published_lambda_c_lineshape():
        r"""Compare with the published LHCb Λc→pKπ model.

        The reference is the `serialized Λ(1520) lineshape
        <https://github.com/RUB-EP1/amplitude-serialization/blob/59676369a5e7d8913261172d713734f09ac8a20a/models/lc2ppik-lhcb-2683025.json#L800-L810>`_
        of the amplitude-serialization project, which is the `Breit–Wigner of
        ComPWA/polarimetry
        <https://github.com/ComPWA/polarimetry/blob/025aa00a5b2d3a9b54c5acaca8b938beaaacd12f/src/polarimetry/lhcb/dynamics.py#L102-L138>`_.

        Up to a constant factor, the builder lineshape for the Λ(1520) chain has to
        equal the serialized Breit–Wigner with Blatt–Weisskopf form factors. That factor
        is :math:`m_0\Gamma_0` from the numerator of the builder's Breit–Wigner times
        :math:`|h_1(1)| \cdot |h_2(1)| = \sqrt{2} \cdot \sqrt{13}` from AmpForm's
        normalization of the production (:math:`L=1`) and decay (:math:`L=2`) form
        factors.
        """
        mass, width = 1.518467, 0.015195
        serialized, chain = _load_lambda1520_chain(mass, width)
        built = BreitWignerBuilder()(chain)

        s = get_mandelstam_s(chain.decay_node)
        parameters = {**built.parameters, **serialized.parameters}
        evaluate_built = sp.lambdify(s, built.expression.doit().xreplace(parameters))
        evaluate_serialized = sp.lambdify(
            s, serialized.expression.doit().xreplace(parameters)
        )
        s_min = sum(p.mass for p in chain.decay_products) ** 2
        assert isinstance(chain.spectator, State)
        s_max = (chain.parent.mass - chain.spectator.mass) ** 2
        s_values = np.linspace(s_min + 1e-3, s_max - 1e-3, num=7)
        ratio = evaluate_built(s_values) / evaluate_serialized(s_values)
        expected = mass * width * np.sqrt(2) * np.sqrt(13)
        np.testing.assert_allclose(ratio, expected, rtol=1e-12)

    def it_evaluates_form_factors_at_invariant_mass(
        decay_chains: tuple[ThreeBodyDecayChain, ...],
    ):
        builder = BreitWignerBuilder(energy_dependent_width=False)
        for chain in decay_chains:
            s = get_mandelstam_s(chain.decay_node)
            m0 = create_mass_symbol(chain.parent)
            spectator_mass = create_mass_symbol(chain.spectator)
            child_masses = tuple(create_mass_symbol(c) for c in chain.decay_products)
            dynamics = builder(chain)
            form_factors = {ff.args[:3] for ff in dynamics.expression.atoms(FormFactor)}
            assert form_factors == {
                (s, *child_masses),
                (m0**2, sp.sqrt(s), spectator_mass),
            }
            assert dynamics.parameters[m0] == chain.parent.mass

    def it_yields_real_form_factors_over_dalitz_plot(
        decay_chains: tuple[ThreeBodyDecayChain, ...],
    ):
        builder = BreitWignerBuilder(energy_dependent_width=False)
        for chain in decay_chains:
            s = get_mandelstam_s(chain.decay_node)
            dynamics = builder(chain)
            form_factor_product = sp.Mul(*dynamics.expression.atoms(FormFactor))
            child1, child2 = chain.decay_products
            assert isinstance(chain.spectator, State)
            s_min = (child1.mass + child2.mass) ** 2
            s_max = (chain.parent.mass - chain.spectator.mass) ** 2
            for fraction in (0.01, 0.5, 0.99):
                substitutions = {
                    **dynamics.parameters,
                    s: s_min + fraction * (s_max - s_min),
                }
                value = complex(form_factor_product.doit().xreplace(substitutions))
                assert value.imag == 0
                assert value.real > 0


def _load_lambda1520_chain(
    mass: float, width: float
) -> tuple[DefinedExpression, ThreeBodyDecayChain]:
    """Load the serialized Λ(1520) dynamics and its chain with LS couplings.

    The serialized model is :file:`docs/Lc2ppiK.json`, a copy of the `LHCb Λc→pKπ model
    <https://github.com/RUB-EP1/amplitude-serialization/blob/59676369a5e7d8913261172d713734f09ac8a20a/models/lc2ppik-lhcb-2683025.json#L800-L810>`_.
    """
    with open(_DOC_DIRECTORY / "Lc2ppiK.json") as stream:
        model = json.load(stream)
    chain_definition = next(
        chain
        for chain in model["distributions"][0]["decay_description"]["chains"]
        if chain["name"] == "L1520"
    )
    serialized = formulate_dynamics(chain_definition, model)
    for vertex in chain_definition["vertices"]:
        serialized *= formulate_form_factor(vertex, model)
    chain = next(c for c in to_decay(model).chains if c.resonance.name == "L1520")
    resonance = evolve(chain.resonance, mass=mass, width=width)
    decay_node = evolve(
        chain.decay.child1, parent=resonance, interaction=LSCoupling(2, 1 / 2)
    )
    production_node = evolve(
        chain.decay, child1=decay_node, interaction=LSCoupling(1, 3 / 2)
    )
    return serialized, evolve(chain, decay=production_node)
