from __future__ import annotations

# cspell:ignore spinful
from typing import TYPE_CHECKING

import numpy as np
import pytest
import sympy as sp

from ampform_dpd import DalitzPlotDecompositionBuilder
from ampform_dpd.adapter.qrules import normalize_state_ids, to_three_body_decay
from ampform_dpd.cparity import (
    get_antiparticle_name,
    get_c_forbidden_chains,
    get_conjugate_chain_pairs,
    get_conjugate_coupling_sign,
    get_conjugate_state_map,
    get_statistics_sign,
    is_c_symmetric,
    relate_conjugate_couplings,
    symmetrize_conjugate_couplings,
)
from ampform_dpd.decay import State

if TYPE_CHECKING:
    from qrules.transition import ReactionInfo

    from ampform_dpd.decay import ThreeBodyDecay


@pytest.fixture(scope="session")
def jpsi2etappbar_decay(jpsi2etappbar_reaction: ReactionInfo) -> ThreeBodyDecay:
    transitions = normalize_state_ids(jpsi2etappbar_reaction.transitions)
    return to_three_body_decay(transitions, min_ls=True)


@pytest.fixture(scope="session")
def jpsi2etappbar_nstar32_decay(
    jpsi2etappbar_nstar32_reaction: ReactionInfo,
) -> ThreeBodyDecay:
    transitions = normalize_state_ids(jpsi2etappbar_nstar32_reaction.transitions)
    return to_three_body_decay(transitions, min_ls=True)


@pytest.fixture(scope="session")
def jpsi2etappbar_isobar_decay(
    jpsi2etappbar_isobar_reaction: ReactionInfo,
) -> ThreeBodyDecay:
    transitions = normalize_state_ids(jpsi2etappbar_isobar_reaction.transitions)
    return to_three_body_decay(transitions, min_ls=True)


@pytest.fixture(scope="session")
def jpsi2pipipi_decay(jpsi2pipipi_reaction: ReactionInfo) -> ThreeBodyDecay:
    transitions = normalize_state_ids(jpsi2pipipi_reaction.transitions)
    return to_three_body_decay(transitions, min_ls=True)


def _signs(decay: ThreeBodyDecay, basis) -> dict[str, int]:
    return {
        chain.resonance.name: get_conjugate_coupling_sign(chain, basis)
        for chain, _ in get_conjugate_chain_pairs(decay)
    }


def _create_intensity_function(model, seed: int = 0):
    """Lambdify the intensity of a model, with random values for all couplings."""
    rng = np.random.default_rng(seed)
    expression = model.full_expression
    variables = {k: v.doit() for k, v in model.variables.items()}
    for _ in range(3):  # angle definitions are nested a few levels deep
        expression = expression.xreplace(variables)
    parameters = {
        symbol: complex(rng.normal(), rng.normal())
        if isinstance(symbol, sp.Indexed)
        else value
        for symbol, value in model.parameter_defaults.items()
    }
    parameters.update({
        sp.Symbol(f"m{i}", nonnegative=True): state.mass
        for i, state in sorted(model.decay.states.items())
    })
    expression = expression.xreplace(parameters)
    remaining = {
        node
        for node in sp.preorder_traversal(expression)
        if isinstance(node, sp.Indexed)
    }
    assert not remaining
    return sp.lambdify(sp.symbols("sigma1:4", nonnegative=True), expression, "numpy")


def _generate_phase_space(decay: ThreeBodyDecay, n_points: int = 5, seed: int = 0):
    r"""Generate Mandelstam variables that lie **within** the Dalitz plot.

    For a given :math:`\sigma_3 = m^2(12)`, the boundaries of :math:`\sigma_1 = m^2(23)`
    follow from the energies and momenta of particles 2 and 3 in the rest frame of the
    :math:`(12)` pair.
    """
    rng = np.random.default_rng(seed)
    m = [state.mass for _, state in sorted(decay.states.items())]
    s_total = sum(x**2 for x in m)
    points = []
    while len(points) < n_points:
        sigma3 = rng.uniform((m[1] + m[2]) ** 2, (m[0] - m[3]) ** 2)
        energy2 = (sigma3 - m[1] ** 2 + m[2] ** 2) / (2 * np.sqrt(sigma3))
        energy3 = (m[0] ** 2 - sigma3 - m[3] ** 2) / (2 * np.sqrt(sigma3))
        momentum2 = np.sqrt(energy2**2 - m[2] ** 2)
        momentum3 = np.sqrt(energy3**2 - m[3] ** 2)
        sigma1_min = (energy2 + energy3) ** 2 - (momentum2 + momentum3) ** 2
        sigma1_max = (energy2 + energy3) ** 2 - (momentum2 - momentum3) ** 2
        margin = 0.02 * (sigma1_max - sigma1_min)
        sigma1 = rng.uniform(sigma1_min + margin, sigma1_max - margin)
        points.append({1: sigma1, 2: s_total - sigma1 - sigma3, 3: sigma3})
    return points


def _compute_mirror_asymmetry(model, state_map, seed: int = 0) -> float:
    """Largest relative difference between the intensity and its C-mirror image."""
    func = _create_intensity_function(model, seed)
    asymmetry = []
    for point in _generate_phase_space(model.decay, seed=seed):
        original = func(*[point[i] for i in (1, 2, 3)])
        mirrored = func(*[point[state_map[i]] for i in (1, 2, 3)])
        if not np.isfinite(original) or not np.isfinite(mirrored):
            continue
        asymmetry.append(abs(original - mirrored) / (abs(original) + abs(mirrored)))
    assert asymmetry
    return max(asymmetry)


def _negated_bases(model) -> set[str]:
    """Coupling bases that :func:`relate_conjugate_couplings` puts a minus sign on."""
    substitutions = relate_conjugate_couplings(model)
    assert substitutions
    return {
        str(symbol.base)
        for symbol, expression in substitutions.items()
        if expression.could_extract_minus_sign()
    }


def describe_get_antiparticle_name():
    @pytest.mark.parametrize(
        ("name", "expected"),
        [
            ("N(1535)+", "N(1535)~-"),
            ("N(1535)~-", "N(1535)+"),
            ("p", "p~"),
            ("rho(770)+", "rho(770)-"),
            ("eta", "eta"),
            ("pi0", "pi0"),
            ("rho(770)0", "rho(770)0"),
        ],
    )
    def it_conjugates_the_name(name: str, expected: str):
        assert get_antiparticle_name(name) == expected


def describe_get_statistics_sign():
    @pytest.mark.parametrize(
        ("spin", "expected"),
        [("0", +1), ("1/2", -1), ("1", +1), ("3/2", -1), ("2", +1)],
    )
    def it_alternates_with_the_spin(spin: str, expected: int):
        state = State(
            name="X",
            latex="X",
            spin=sp.Rational(spin),
            parity=+1,
            mass=1.0,
            width=0.0,
            index=1,
        )
        assert get_statistics_sign(state) == expected

    def it_is_negative_for_the_proton(jpsi2etappbar_decay: ThreeBodyDecay):
        proton = next(
            s for s in jpsi2etappbar_decay.final_state.values() if s.name == "p"
        )
        assert get_statistics_sign(proton) == -1

    def it_is_positive_for_the_pions(jpsi2pipipi_decay: ThreeBodyDecay):
        for state in jpsi2pipipi_decay.final_state.values():
            assert get_statistics_sign(state) == +1


def describe_get_c_forbidden_chains():
    def it_applies_the_selection_rule(jpsi2pipipi_decay: ThreeBodyDecay):
        r"""Exclude the :math:`f_2(1270)` and allow the :math:`\rho^0`.

        :math:`X\to\pi^+\pi^-` recoiling against a :math:`\pi^0` needs :math:`C_X =
        C_\psi C_{\pi^0} = -1`.
        """
        forbidden = get_c_forbidden_chains(jpsi2pipipi_decay)
        assert [c.resonance.name for c in forbidden] == ["f(2)(1270)"]

    def it_agrees_with_qrules(jpsi2pipipi_reaction: ReactionInfo):
        """Remove the forbidden chain by restricting to the strong interaction.

        QRules only generates the :math:`f_2(1270)` chain because the fixture allows
        C-violating interactions; restricting to the strong interaction removes exactly
        the chain that the selection rule forbids.
        """
        import qrules  # ruff: ignore[import-outside-top-level]

        strong_reaction = qrules.generate_transitions(
            initial_state="J/psi(1S)",
            final_state=["pi0", "pi-", "pi+"],
            allowed_intermediate_particles=["rho(770)", "f(2)(1270)"],
            allowed_interaction_types="strong",
            mass_conservation_factor=0,
            formalism="canonical-helicity",
        )
        transitions = normalize_state_ids(strong_reaction.transitions)
        decay = to_three_body_decay(transitions, min_ls=True)
        assert {c.resonance.name for c in decay.chains} == {
            "rho(770)+",
            "rho(770)-",
            "rho(770)0",
        }
        assert get_c_forbidden_chains(decay) == []

    def it_returns_nothing_for_a_c_conserving_model(
        jpsi2etappbar_decay: ThreeBodyDecay,
    ):
        assert get_c_forbidden_chains(jpsi2etappbar_decay) == []

    def it_applies_the_selection_rule_to_a_fermion_pair(
        jpsi2etappbar_isobar_decay: ThreeBodyDecay,
    ):
        r"""Allow the :math:`\omega` and forbid the :math:`f_2(1270)`.

        :math:`X \to p\bar p` recoiling against the :math:`\eta` needs :math:`C_X =
        C_\psi C_\eta = -1`.

        This is the statistics factor at work. Without it, the exchange phase of the
        :math:`p\bar p` pair is :math:`-C_X` instead of :math:`C_X` and the rule comes
        out inverted, which no all-boson channel can reveal.
        """
        forbidden = get_c_forbidden_chains(jpsi2etappbar_isobar_decay)
        assert [c.resonance.name for c in forbidden] == ["f(2)(1270)"]

    def it_warns_for_both_signs_in_the_helicity_basis(
        jpsi2etappbar_isobar_decay: ThreeBodyDecay,
    ):
        r"""Report both signs for spinful decay products in the helicity basis.

        :math:`X \to p\bar p` has spinful decay products, so in the helicity basis
        neither sign reduces to a selection rule: :math:`s=-1` forbids no more than the
        diagonal, and :math:`s=+1` is not vacuous either, but requires the couplings to
        be symmetric under index reversal. Both have to be reported, so that a model is
        never left unconstrained without saying so.
        """
        with pytest.warns(UserWarning, match="maps decay chain") as records:
            forbidden = get_c_forbidden_chains(jpsi2etappbar_isobar_decay, "helicity")
        assert forbidden == []
        messages = sorted(str(w.message) for w in records)
        assert len(messages) == 2
        assert "chain f(2)(1270) onto itself" in messages[0]
        assert "H[λj,λi] = -1 H[λi,λj]" in messages[0]
        assert "chain omega(782) onto itself" in messages[1]
        assert "H[λj,λi] = +1 H[λi,λj]" in messages[1]

    def it_agrees_with_qrules_for_a_fermion_pair(
        jpsi2etappbar_isobar_strong_reaction: ReactionInfo,
    ):
        """Remove the forbidden chain by restricting to the strong interaction.

        QRules only generated the :math:`f_2(1270)` chain above because the fixture
        allows C-violating interactions; restricting to the strong interaction removes
        exactly the chain that the selection rule forbids.
        """
        transitions = normalize_state_ids(
            jpsi2etappbar_isobar_strong_reaction.transitions
        )
        decay = to_three_body_decay(transitions, min_ls=True)
        assert {c.resonance.name for c in decay.chains} == {"omega(782)"}
        assert get_c_forbidden_chains(decay) == []


def describe_get_conjugate_chain_pairs():
    def it_puts_the_particle_first(jpsi2etappbar_decay: ThreeBodyDecay):
        pairs = get_conjugate_chain_pairs(jpsi2etappbar_decay)
        assert [(a.resonance.name, b.resonance.name) for a, b in pairs] == [
            ("N(1535)+", "N(1535)~-"),
            ("N(1710)+", "N(1710)~-"),
        ]
        for chain, conjugate_chain in pairs:
            assert chain.spectator.index != conjugate_chain.spectator.index
            assert chain.incoming_ls == conjugate_chain.incoming_ls
            assert chain.outgoing_ls == conjugate_chain.outgoing_ls

    def it_does_not_pair_self_conjugate_chains(jpsi2pipipi_decay: ThreeBodyDecay):
        pairs = get_conjugate_chain_pairs(jpsi2pipipi_decay)
        assert [(a.resonance.name, b.resonance.name) for a, b in pairs] == [
            ("rho(770)+", "rho(770)-")
        ]

    def it_warns_if_a_partner_is_missing(jpsi2etappbar_decay: ThreeBodyDecay):
        decay = type(jpsi2etappbar_decay)(
            jpsi2etappbar_decay.states,
            [c for c in jpsi2etappbar_decay.chains if c.spectator.index != 2],
        )
        with pytest.warns(UserWarning, match="has no charge-conjugate partner"):
            assert get_conjugate_chain_pairs(decay) == []


def describe_get_conjugate_coupling_sign():
    def it_reduces_to_the_resonance_parity_in_the_ls_basis(
        jpsi2etappbar_decay: ThreeBodyDecay,
    ):
        r"""Reduce the LS sign to :math:`-P_{N^*}` for :math:`J/\psi\to p\bar p\eta`.

        The minus sign is the statistics factor of the :math:`p\bar p` pair.
        """
        assert _signs(jpsi2etappbar_decay, "LS") == {
            "N(1535)+": +1,  # 1/2^-
            "N(1710)+": -1,  # 1/2^+
        }
        for chain, _ in get_conjugate_chain_pairs(jpsi2etappbar_decay):
            parity = chain.resonance.parity
            assert parity is not None
            assert get_conjugate_coupling_sign(chain, "LS") == -parity

    def it_differs_from_the_ls_sign_in_the_helicity_basis(
        jpsi2etappbar_decay: ThreeBodyDecay,
    ):
        r""":math:`s_\text{hel} = (-1)^{J-1/2}` is the same for both :math:`J=1/2`."""
        assert _signs(jpsi2etappbar_decay, "helicity") == {
            "N(1535)+": +1,
            "N(1710)+": +1,
        }

    def it_is_symmetric_within_a_pair(jpsi2etappbar_decay: ThreeBodyDecay):
        for basis in ["LS", "helicity"]:
            for chain, conjugate_chain in get_conjugate_chain_pairs(
                jpsi2etappbar_decay
            ):
                sign = get_conjugate_coupling_sign(chain, basis)
                assert get_conjugate_coupling_sign(conjugate_chain, basis) == sign

    def it_is_positive_for_the_rho_pair(jpsi2pipipi_decay: ThreeBodyDecay):
        r"""Cross-check: isospin gives the same :math:`+1` for the :math:`\rho^\pm`."""
        assert _signs(jpsi2pipipi_decay, "LS") == {"rho(770)+": +1}
        assert _signs(jpsi2pipipi_decay, "helicity") == {"rho(770)+": +1}

    def it_requires_ls_couplings_in_the_ls_basis(jpsi2etappbar_reaction: ReactionInfo):
        transitions = normalize_state_ids(jpsi2etappbar_reaction.transitions)
        decay = to_three_body_decay(transitions, min_ls=False)
        chain = next(c for c in decay.chains if c.outgoing_ls is not None)
        chain = type(chain)(
            decay=chain.decay.__class__(
                parent=chain.decay.parent,
                child1=chain.decay_node.__class__(
                    parent=chain.resonance,
                    child1=chain.decay_node.child1,
                    child2=chain.decay_node.child2,
                ),
                child2=chain.spectator,
                interaction=chain.incoming_ls,
            )
        )
        with pytest.raises(ValueError, match="no LS coupling on its decay node"):
            get_conjugate_coupling_sign(chain, "LS")
        assert get_conjugate_coupling_sign(chain, "helicity") == +1


def describe_get_conjugate_state_map():
    def it_transposes_the_conjugate_states(jpsi2etappbar_decay: ThreeBodyDecay):
        assert get_conjugate_state_map(jpsi2etappbar_decay) == {1: 1, 2: 3, 3: 2}
        assert is_c_symmetric(jpsi2etappbar_decay)

    def it_is_the_same_for_a_single_chain(jpsi2etappbar_decay: ThreeBodyDecay):
        for chain in jpsi2etappbar_decay.chains:
            assert get_conjugate_state_map(chain) == {1: 1, 2: 3, 3: 2}

    def it_transposes_the_charged_pions(jpsi2pipipi_decay: ThreeBodyDecay):
        assert get_conjugate_state_map(jpsi2pipipi_decay) == {1: 1, 2: 3, 3: 2}

    def it_is_the_identity_for_a_neutral_final_state(a2pipipi_reaction: ReactionInfo):
        transitions = normalize_state_ids(a2pipipi_reaction.transitions)
        decay = to_three_body_decay(transitions)
        assert get_conjugate_state_map(decay) == {1: 1, 2: 2, 3: 3}

    def it_raises_if_the_decay_is_not_c_symmetric(jpsi2pksigma_reaction: ReactionInfo):
        transitions = normalize_state_ids(jpsi2pksigma_reaction.transitions)
        decay = to_three_body_decay(transitions, min_ls=True)
        assert not is_c_symmetric(decay)
        with pytest.raises(
            ValueError, match="does not map the final state onto itself"
        ):
            get_conjugate_state_map(decay)


def describe_mirror_symmetry():
    """Tying the conjugate couplings has to make the intensity mirror-symmetric.

    Charge conjugation relabels the final state without touching any momentum, so the
    intensity of a C-conserving model is invariant under the induced permutation of the
    Mandelstam variables. This does **not** fix the sign of the tie (both signs give a
    mirror-symmetric intensity, they are the two eigenstates of the tie), but it does
    check that the couplings are related to the right partner, with the right helicity
    indices.
    """

    @pytest.mark.parametrize("min_ls", [False, True])
    def it_is_restored_by_tying(jpsi2etappbar_reaction: ReactionInfo, min_ls: bool):
        transitions = normalize_state_ids(jpsi2etappbar_reaction.transitions)
        decay = to_three_body_decay(transitions, min_ls=True)
        decay = type(decay)(
            decay.states,
            [c for c in decay.chains if "N(1535)" in c.resonance.name],
        )
        state_map = get_conjugate_state_map(decay)
        model = DalitzPlotDecompositionBuilder(decay, min_ls=min_ls).formulate(
            reference_subsystem=2
        )
        tied = symmetrize_conjugate_couplings(model)
        assert _compute_mirror_asymmetry(tied, state_map) < 1e-12

    def it_is_broken_by_untied_couplings(jpsi2etappbar_reaction: ReactionInfo):
        """Control: without the tie, the two subsystems are independent."""
        transitions = normalize_state_ids(jpsi2etappbar_reaction.transitions)
        decay = to_three_body_decay(transitions, min_ls=True)
        state_map = get_conjugate_state_map(decay)
        model = DalitzPlotDecompositionBuilder(decay, min_ls=True).formulate(
            reference_subsystem=2
        )
        assert _compute_mirror_asymmetry(model, state_map) > 1e-3

    def it_is_restored_for_different_waves(jpsi2etappbar_reaction: ReactionInfo):
        transitions = normalize_state_ids(jpsi2etappbar_reaction.transitions)
        decay = to_three_body_decay(transitions, min_ls=True)
        state_map = get_conjugate_state_map(decay)
        model = DalitzPlotDecompositionBuilder(decay, min_ls=False).formulate(
            reference_subsystem=2
        )
        tied = symmetrize_conjugate_couplings(model)
        assert _compute_mirror_asymmetry(tied, state_map) < 1e-12

    def it_is_restored_in_the_helicity_basis(jpsi2etappbar_reaction: ReactionInfo):
        transitions = normalize_state_ids(jpsi2etappbar_reaction.transitions)
        decay = to_three_body_decay(transitions, min_ls=True)
        state_map = get_conjugate_state_map(decay)
        model = DalitzPlotDecompositionBuilder(decay, min_ls=True).formulate(
            reference_subsystem=2
        )
        tied = symmetrize_conjugate_couplings(model)
        assert _compute_mirror_asymmetry(tied, state_map) < 1e-12


def describe_relate_conjugate_couplings():
    def it_signs_the_decay_coupling_in_the_ls_basis(
        jpsi2etappbar_decay: ThreeBodyDecay,
    ):
        """The sign depends on :math:`(l, S)`, which only the decay coupling carries.

        Several LS combinations of one resonance share a production coupling, so in the
        LS basis that vertex cannot carry a sign that differs between them.
        """
        model = DalitzPlotDecompositionBuilder(
            jpsi2etappbar_decay, min_ls=False
        ).formulate(reference_subsystem=2)
        assert _negated_bases(model) == {R"\mathcal{H}^\mathrm{LS,decay}"}

    def it_signs_the_production_coupling_in_the_helicity_basis(
        jpsi2etappbar_nstar32_decay: ThreeBodyDecay,
    ):
        model = DalitzPlotDecompositionBuilder(
            jpsi2etappbar_nstar32_decay, min_ls=True
        ).formulate(reference_subsystem=2)
        assert _negated_bases(model) == {R"\mathcal{H}^\mathrm{production}"}

    def it_swaps_the_helicity_indices_of_the_decay_node(
        jpsi2etappbar_decay: ThreeBodyDecay,
    ):
        model = DalitzPlotDecompositionBuilder(
            jpsi2etappbar_decay, min_ls=True
        ).formulate(reference_subsystem=2)
        substitutions = relate_conjugate_couplings(model)
        decay_couplings = {
            symbol: expression
            for symbol, expression in substitutions.items()
            if "decay" in str(symbol.base) and not symbol.indices[1].free_symbols
        }
        assert decay_couplings
        for symbol, expression in decay_couplings.items():
            target = next(
                node
                for node in sp.preorder_traversal(expression)
                if isinstance(node, sp.Indexed)
            )
            assert target.indices[1:] == symbol.indices[1:][::-1]

    def it_does_not_swap_ls_indices(jpsi2etappbar_decay: ThreeBodyDecay):
        model = DalitzPlotDecompositionBuilder(
            jpsi2etappbar_decay, min_ls=False
        ).formulate(reference_subsystem=2)
        for symbol, expression in relate_conjugate_couplings(model).items():
            target = next(
                node
                for node in sp.preorder_traversal(expression)
                if isinstance(node, sp.Indexed)
            )
            assert target.indices[1:] == symbol.indices[1:]


def describe_symmetrize_conjugate_couplings():
    @pytest.mark.parametrize("min_ls", [False, True, (True, False), (False, True)])
    @pytest.mark.parametrize("use_coefficients", [False, True])
    def it_eliminates_all_conjugate_couplings(
        jpsi2etappbar_decay: ThreeBodyDecay,
        min_ls: bool | tuple[bool, bool],
        use_coefficients: bool,
    ):
        model = DalitzPlotDecompositionBuilder(
            jpsi2etappbar_decay, min_ls=min_ls
        ).formulate(reference_subsystem=2, use_coefficients=use_coefficients)
        tied = symmetrize_conjugate_couplings(model)
        assert len(tied.parameter_defaults) < len(model.parameter_defaults)
        remaining = {
            str(node)
            for expression in tied.amplitudes.values()
            for node in sp.preorder_traversal(expression.doit())
            if isinstance(node, sp.Indexed)
        }
        assert not [s for s in remaining if R"\overline{N}" in s]
        assert not [
            str(s) for s in tied.parameter_defaults if R"\overline{N}" in str(s)
        ]

    def it_raises_if_the_decay_is_not_c_symmetric(jpsi2pksigma_reaction: ReactionInfo):
        transitions = normalize_state_ids(jpsi2pksigma_reaction.transitions)
        decay = to_three_body_decay(transitions, min_ls=True)
        model = DalitzPlotDecompositionBuilder(decay, min_ls=True).formulate(
            reference_subsystem=2
        )
        with pytest.raises(
            ValueError, match="does not map the final state onto itself"
        ):
            symmetrize_conjugate_couplings(model)

    def it_warns_about_an_unconstrained_self_mapped_chain(
        jpsi2etappbar_isobar_strong_reaction: ReactionInfo,
    ):
        r"""Warn that the :math:`\omega` chain is not C-symmetric in the helicity basis.

        The :math:`\omega \to p\bar p` chain has :math:`s=+1`, which is vacuous in the
        LS basis but not in the helicity basis, where it requires the decay couplings to
        be symmetric under index reversal. The returned model is therefore not
        C-symmetric, and it used to say so for :math:`s=-1` only.
        """
        transitions = normalize_state_ids(
            jpsi2etappbar_isobar_strong_reaction.transitions
        )
        decay = to_three_body_decay(transitions, min_ls=True)
        state_map = get_conjugate_state_map(decay)
        model = DalitzPlotDecompositionBuilder(decay, min_ls=True).formulate(
            reference_subsystem=1
        )
        with pytest.warns(UserWarning, match=r"H\[λj,λi\] = \+1 H\[λi,λj\]"):
            tied = symmetrize_conjugate_couplings(model)
        assert _compute_mirror_asymmetry(tied, state_map) > 1e-3

    def it_imposes_the_same_chain_in_the_ls_basis(
        jpsi2etappbar_isobar_strong_reaction: ReactionInfo,
    ):
        """Control: :math:`s=+1` is vacuous with LS couplings on the decay node.

        The very same chain then comes out C-symmetric without any constraint.
        """
        transitions = normalize_state_ids(
            jpsi2etappbar_isobar_strong_reaction.transitions
        )
        decay = to_three_body_decay(transitions, min_ls=True)
        state_map = get_conjugate_state_map(decay)
        model = DalitzPlotDecompositionBuilder(decay, min_ls=False).formulate(
            reference_subsystem=1
        )
        assert get_c_forbidden_chains(decay, "LS") == []
        assert _compute_mirror_asymmetry(model, state_map) < 1e-12
