from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import qrules
import sympy as sp
from ampform.dynamics.form_factor import FormFactor

from ampform_dpd import create_mass_symbol
from ampform_dpd.adapter.qrules import normalize_state_ids, to_three_body_decay
from ampform_dpd.decay import State
from ampform_dpd.dynamics.builder import BreitWignerBuilder, get_mandelstam_s

if TYPE_CHECKING:
    from ampform_dpd.decay import ThreeBodyDecayChain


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


def test_form_factors_take_invariant_mass_of_resonance(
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


def test_form_factors_are_real_over_dalitz_plot(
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
