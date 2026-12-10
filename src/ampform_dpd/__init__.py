"""Module for formulating the amplitude model for a three-body decay using DPD."""

from __future__ import annotations

import functools
import operator
from collections import abc, defaultdict
from collections.abc import Callable
from functools import cache, wraps
from itertools import product
from typing import TYPE_CHECKING, Any
from warnings import warn

import attrs
import sympy as sp
from ampform.helicity import (
    ParameterValue,
    ParameterValues,
    _to_parameter_values,  # ruff: ignore[import-private-name]
)
from ampform.kinematics.phasespace import compute_third_mandelstam
from ampform.sympy import PoolSum
from attrs import define, field, frozen
from sympy.core.symbol import Str
from sympy.physics.quantum.spin import CG, WignerD
from sympy.physics.quantum.spin import Rotation as Wigner

from ampform_dpd.angles import formulate_scattering_angle, formulate_zeta_angle
from ampform_dpd.decay import (
    DecayNode,
    FinalStateID,
    IsobarNode,
    LSCoupling,
    Particle,
    State,
    ThreeBodyDecay,
    ThreeBodyDecayChain,
    _get_decay_description,
    _get_subsystem_ids,
    get_decay_product_ids,
    to_particle,
)
from ampform_dpd.spin import create_spin_range

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import Literal


@frozen
class AmplitudeModel:
    decay: ThreeBodyDecay
    intensity: sp.Expr = sp.S.One
    amplitudes: dict[sp.Indexed, sp.Expr] = field(factory=dict)
    variables: dict[sp.Basic, sp.Expr] = field(factory=dict)
    parameter_defaults: ParameterValues = field(
        converter=_to_parameter_values,
        factory=dict,
    )
    masses: dict[sp.Symbol, float] = field(factory=dict)
    invariants: dict[sp.Symbol, sp.Expr] = field(factory=dict)

    @property
    def full_expression(self) -> sp.Expr:
        evaluated_amplitudes = {k: v.doit() for k, v in self.amplitudes.items()}
        return self.intensity.doit().xreplace(evaluated_amplitudes)


class DalitzPlotDecompositionBuilder:
    def __init__(
        self,
        decay: ThreeBodyDecay,
        min_ls: bool | tuple[bool, bool] = True,
        all_subsystems: bool = False,
    ) -> None:
        """Amplitude builder for the helicity formalism with Dalitz-plot decomposition.

        :param decay: The `.ThreeBodyDecay` over which to formulate the amplitude model.
        :param min_ls: Use helicity couplings instead of :math:`LS`-couplings. If
            setting this boolean with a `tuple`, the first element of the `tuple`
            defines whether to use helicity couplings on the **production**
            `.IsobarNode` and the second configures the **decay** `.IsobarNode`. This
            choice does not change the physical helicity ranges. LS couplings retain
            their supplied dynamics and are not automatically reduced to a minimal set
            of fit parameters.
        :param all_subsystems: Formulate the amplitude model for all allowed subsystems
            in the decay, even if they do not exist in the `.ThreeBodyDecay` object.
        """
        self.decay = decay
        self.dynamics_choices = DynamicsConfigurator(decay)
        if isinstance(min_ls, bool):
            self.use_production_helicity_couplings = min_ls
            self.use_decay_helicity_couplings = min_ls
        elif isinstance(min_ls, tuple) and len(min_ls) == 2:  # ruff: ignore[magic-value-comparison]
            (
                self.use_production_helicity_couplings,
                self.use_decay_helicity_couplings,
            ) = min_ls
        else:
            msg = f"Cannot configure helicity couplings with a {type(min_ls).__name__}"
            raise NotImplementedError(msg, min_ls)
        self.all_subsystems = all_subsystems

    def formulate(
        self,
        reference_subsystem: FinalStateID | None = None,
        *,
        cleanup_summations: bool = False,
        use_coefficients: bool = False,
        symmetrize: bool = True,
    ) -> AmplitudeModel:
        r"""Formulate the amplitude model given the configuration of this builder.

        Final states with zero mass have only the helicities :math:`\pm s` (or zero for
        a scalar), in both the intensity and alignment sums. Their alignment conserves
        helicity: the massless limit of the DPD alignment angle is zero inside physical
        phase space. The selected helicity or LS basis is used at each vertex, retaining
        the supplied LS waves and their dynamics.

        Args:
            reference_subsystem: The subsystem to use as reference for the alignment of
                helicities. If `None`, the subsystem with the most resonances is chosen.

            cleanup_summations: Whether to remove helicity indices in the summations if
                their corresponding state is spinless.

            use_coefficients: Whether to use a single complex coefficient per decay
                chain, instead of separate coefficients for each helicity coupling.

            symmetrize: Whether to impose Bose-Einstein (or Fermi-Dirac) symmetry on the
                couplings of decay chains that are related by an exchange of identical
                final-state particles. See
                :func:`~ampform_dpd.symmetrization.symmetrize_identical_particles`. Has
                no effect if the final state contains no identical particles. Switching
                this off gives each subsystem its own, independent couplings, which
                results in a model that violates the symmetry of the final state.
        """
        from ampform_dpd.symmetrization import (  # ruff: ignore[import-outside-top-level]
            has_identical_particles,
            symmetrize_identical_particles,
            warn_about_missing_exchange_partners,
        )

        if reference_subsystem is None:
            reference_subsystem = _get_best_reference_subsystems(self.decay)
        else:
            _check_reference_subsystems(self.decay, reference_subsystem)
        helicity_symbols: tuple[sp.Symbol, sp.Symbol, sp.Symbol, sp.Symbol] = (
            sp.symbols("lambda:4", rational=True)
        )
        allowed_helicities = {
            symbol: _get_helicity_range(state)
            for symbol, state in zip(
                helicity_symbols,
                (self.decay.states[i] for i in (0, 1, 2, 3)),
                strict=True,
            )
        }
        amplitude_definitions = {}
        angle_definitions = {}
        parameter_defaults: dict[sp.Basic, ParameterValue] = {}
        if self.all_subsystems:
            subsystem_ids: list[FinalStateID] = [1, 2, 3]
        else:
            subsystem_ids = sorted(_get_subsystem_ids(self.decay))
        for args in product(*allowed_helicities.values()):
            for subsystem_id in subsystem_ids:
                chain_model = self.formulate_subsystem_amplitude(
                    *args,
                    subsystem_id,
                    use_coefficients=use_coefficients,
                )
                amplitude_definitions.update(chain_model.amplitudes)
                angle_definitions.update(chain_model.variables)
                parameter_defaults.update(chain_model.parameter_defaults)
        aligned_amp, zeta_defs = self.formulate_aligned_amplitude(
            *helicity_symbols,
            reference_subsystem,
        )
        angle_definitions.update(zeta_defs)  # ty: ignore[no-matching-overload]
        masses = create_mass_symbol_mapping(self.decay)
        parameter_defaults.update(masses)  # ty: ignore[no-matching-overload]
        if cleanup_summations:
            aligned_amp = aligned_amp.cleanup()
        intensity = PoolSum(
            sp.Abs(aligned_amp) ** 2,
            *allowed_helicities.items(),
        )
        if cleanup_summations:
            intensity = intensity.cleanup()
        model = AmplitudeModel(
            decay=self.decay,
            intensity=PoolSum(
                sp.Abs(aligned_amp) ** 2,
                *allowed_helicities.items(),
            ),
            amplitudes=amplitude_definitions,
            variables=angle_definitions,
            parameter_defaults=parameter_defaults,
            masses=masses,
            invariants=formulate_invariants(self.decay),
        )
        if not has_identical_particles(self.decay):
            return model
        warn_about_missing_exchange_partners(self.decay)
        if symmetrize:
            return symmetrize_identical_particles(model)
        return model

    def formulate_subsystem_amplitude(  # ruff: ignore[too-many-locals]
        self,
        λ0: sp.Rational,
        λ1: sp.Rational,
        λ2: sp.Rational,
        λ3: sp.Rational,
        subsystem_id: FinalStateID,
        *,
        use_coefficients: bool = False,
    ) -> AmplitudeModel:
        k = subsystem_id
        i, j = get_decay_product_ids(subsystem_id)
        θij, θij_expr = formulate_scattering_angle(i, j)
        λ = λ0, λ1, λ2, λ3
        spin = (
            self.decay.initial_state.spin,
            self.decay.final_state[1].spin,
            self.decay.final_state[2].spin,
            self.decay.final_state[3].spin,
        )
        λR = λ[0] + λ[k]
        amplitude_sum = DefinedExpression(0)  # ty: ignore[invalid-argument-type]
        physical_helicities = all(
            helicity in _get_helicity_range(self.decay.states[state_id])
            for state_id, helicity in zip((0, 1, 2, 3), λ, strict=True)
        )
        for chain in self.decay.get_subsystem(subsystem_id).chains:
            resonance_label = create_resonance_label(self.decay, chain)
            resonance_spin = chain.resonance.spin
            if (
                not physical_helicities
                or abs(λR) > resonance_spin
                or abs(λ[i] - λ[j]) > resonance_spin
            ):
                continue
            recoupling = sp.S.One
            if not self.use_decay_helicity_couplings:
                recoupling *= _formulate_clebsch_gordan_factors(
                    isobar=_order_decay_products(chain.decay_node, first_id=i),
                    helicities={
                        self.decay.final_state[i]: λ[i],
                        self.decay.final_state[j]: λ[j],
                    },
                ).doit()
            if not self.use_production_helicity_couplings:
                recoupling *= _formulate_clebsch_gordan_factors(
                    chain.decay,
                    helicities={
                        chain.resonance: λR,
                        self.decay.final_state[k]: λ[k],
                    },
                ).doit()
            if recoupling == 0:
                continue
            scaling_factors = _create_scaling_factors(
                chain,
                resonance_label,
                (self.use_production_helicity_couplings, λR, λ[k]),
                (self.use_decay_helicity_couplings, λ[i], λ[j]),
                one_scalar_per_chain=use_coefficients,
            )
            formulate_dynamics = self.dynamics_choices.get_builder(chain)
            amplitude = formulate_dynamics(chain)
            if isinstance(scaling_factors, tuple):
                h_prod, h_dec = scaling_factors
                amplitude.parameters[h_prod] = 1 + 0j
                amplitude.parameters[h_dec] = 1
            else:
                amplitude.parameters[scaling_factors] = 1 + 0j
            amplitude *= (
                (-1) ** (spin[k] - λ[k])
                * Wigner.d(resonance_spin, λR, λ[i] - λ[j], θij)
                * _product(scaling_factors)
                * (-1) ** (spin[j] - λ[j])
                * recoupling
            )
            amplitude_sum += amplitude
        A = _generate_amplitude_index_bases()
        amp_symbol = A[subsystem_id][λ0, λ1, λ2, λ3]
        return AmplitudeModel(
            decay=self.decay,
            intensity=sp.Abs(amp_symbol) ** 2,
            amplitudes={amp_symbol: amplitude_sum.expression},
            variables=amplitude_sum.subexpressions | {θij: θij_expr},
            parameter_defaults=amplitude_sum.parameters,
        )

    def formulate_aligned_amplitude(
        self,
        λ0: sp.Rational | sp.Symbol,
        λ1: sp.Rational | sp.Symbol,
        λ2: sp.Rational | sp.Symbol,
        λ3: sp.Rational | sp.Symbol,
        reference_subsystem: FinalStateID | None = None,
    ) -> tuple[PoolSum, dict[sp.Symbol, sp.Expr]]:
        if reference_subsystem is None:
            reference_subsystem = _get_best_reference_subsystems(self.decay)
        else:
            _check_reference_subsystems(self.decay, reference_subsystem)
        wigner_generator = _AlignmentWignerGenerator(
            reference_subsystem,
            massless_states={
                i for i, state in self.decay.final_state.items() if state.mass == 0
            },
        )
        λ0_, λ1_, λ2_, λ3_ = sp.symbols(R"\lambda_(0:4)^{\prime}", rational=True)
        j0, j1, j2, j3 = (self.decay.states[i].spin for i in sorted(self.decay.states))
        A = _generate_amplitude_index_bases()
        amp_expr = PoolSum(
            sum(
                A[k][λ0_, λ1_, λ2_, λ3_]
                * wigner_generator(j0, λ0, λ0_, rotated_state=0, aligned_subsystem=k)
                * wigner_generator(j1, λ1_, λ1, rotated_state=1, aligned_subsystem=k)
                * wigner_generator(j2, λ2_, λ2, rotated_state=2, aligned_subsystem=k)
                * wigner_generator(j3, λ3_, λ3, rotated_state=3, aligned_subsystem=k)
                for k in _get_subsystem_ids(self.decay)
            ),
            (λ0_, _get_helicity_range(self.decay.states[0])),
            (λ1_, _get_helicity_range(self.decay.states[1])),
            (λ2_, _get_helicity_range(self.decay.states[2])),
            (λ3_, _get_helicity_range(self.decay.states[3])),
        )
        return amp_expr, wigner_generator.angle_definitions


def _get_helicity_range(state: State) -> list[sp.Rational]:
    if state.index != 0 and state.mass == 0 and state.spin != 0:
        return [-state.spin, state.spin]
    return create_spin_range(state.spin)


def _product(obj: Any | Iterable):
    if isinstance(obj, abc.Iterable):
        return functools.reduce(operator.mul, obj)
    return obj


def _get_best_reference_subsystems(decay: ThreeBodyDecay) -> FinalStateID:
    subsystem_ids = _get_subsystem_ids(decay)
    if not subsystem_ids:
        msg = f"Decay {_get_decay_description(decay)} has no subsystems"
        raise ValueError(msg)
    resonances_per_subsystem = [
        (k, len(decay.get_subsystem(k).chains)) for k in subsystem_ids
    ]
    return max(resonances_per_subsystem, key=operator.itemgetter(1))[0]


def _check_reference_subsystems(
    decay: ThreeBodyDecay, reference_subsystem: FinalStateID
) -> None:
    subsystem_ids = _get_subsystem_ids(decay)
    if reference_subsystem not in subsystem_ids:
        decay_description = _get_decay_description(decay)
        subsystems = ", ".join(sorted(str(i) for i in _get_subsystem_ids(decay)))
        msg = (
            f"Decay {decay_description} only has subsystems {subsystems}. Are you"
            f" sure you want to use subsystem {reference_subsystem} as reference?"
        )
        warn(msg, category=UserWarning)


def create_resonance_label(decay: ThreeBodyDecay, chain: ThreeBodyDecayChain) -> Str:
    """Label that identifies the couplings of a decay chain.

    The label is the LaTeX name of the resonance, but if that same resonance also occurs
    in another subsystem, the ID of the subsystem is appended to it. Chains that share a
    resonance then get **distinct** coupling symbols, just as they do in
    :func:`~ampform_dpd.io.serialization.amplitude.formulate`.

    This matters for decays with identical final-state particles, which are the only
    decays in which a resonance can occur in more than one subsystem: the two chains are
    written in opposite pair orderings, so their couplings are related by an exchange
    phase, not by equality. See :mod:`ampform_dpd.symmetrization`.
    """
    latex = chain.resonance.latex
    if chain.resonance.name in _get_multi_subsystem_resonances(decay):
        return Str(f"{latex},{chain.spectator.index}")
    return Str(latex)


def _get_multi_subsystem_resonances(decay: ThreeBodyDecay) -> frozenset[str]:
    """Names of the resonances that occur in more than one subsystem."""
    subsystem_ids = defaultdict(set)
    for chain in decay.chains:
        subsystem_ids[chain.resonance.name].add(chain.spectator.index)
    return frozenset(name for name, ids in subsystem_ids.items() if len(ids) > 1)


def _create_scaling_factors(
    chain: ThreeBodyDecayChain,
    resonance_label: Str,
    production_subscripts: tuple[bool, sp.Basic, sp.Basic],
    decay_subscripts: tuple[bool, sp.Basic, sp.Basic],
    one_scalar_per_chain: bool,
):
    prod_helicity_basis, λR, λk = production_subscripts
    dec_helicity_basis, λi, λj = decay_subscripts
    R = resonance_label
    h_prod = _create_coupling_symbol(
        prod_helicity_basis,
        resonance=R,
        helicities=(λR, λk),
        interaction=chain.incoming_ls,
        typ="production",
    )
    h_dec = _create_coupling_symbol(
        dec_helicity_basis,
        resonance=R,
        helicities=(λi, λj),
        interaction=chain.outgoing_ls,
        typ="decay",
    )
    if one_scalar_per_chain:
        h = _get_coefficient_base(R, prod_helicity_basis, dec_helicity_basis)
        indices = (*h_prod.indices[1:], *h_dec.indices[1:])
        return h.__getitem__(indices)  # ruff: ignore[unnecessary-dunder-call]
    return h_prod, h_dec


def _create_coupling_symbol(
    helicity_basis: bool,
    resonance: Str,
    helicities: tuple[sp.Basic, sp.Basic],
    interaction: LSCoupling | None,
    typ: Literal["production", "decay"],
) -> sp.Indexed:
    H = _get_coupling_base(helicity_basis, typ)
    if helicity_basis:
        λi, λj = helicities
        return H[resonance, λi, λj]
    if interaction is None:
        msg = "Cannot formulate LS-coupling without LS combinations"
        raise ValueError(msg)
    return H[resonance, interaction.L, interaction.S]


@cache
def _get_coefficient_base(
    resonance: Str,
    prod_helicity_basis: bool,
    dec_helicity_basis: bool,
) -> sp.IndexedBase:
    if prod_helicity_basis and dec_helicity_basis:
        return sp.IndexedBase(Rf"\mathcal{{H}}^\mathrm{{{resonance}}}")
    if prod_helicity_basis:
        return sp.IndexedBase(Rf"\mathcal{{H}}^\mathrm{{LS,\lambda,{resonance}}}")
    if dec_helicity_basis:
        return sp.IndexedBase(Rf"\mathcal{{H}}^\mathrm{{\lambda,LS,{resonance}}}")
    return sp.IndexedBase(Rf"\mathcal{{H}}^\mathrm{{LS,{resonance}}}")


@cache
def _get_coupling_base(
    helicity_basis: bool, typ: Literal["production", "decay"]
) -> sp.IndexedBase:
    if helicity_basis:
        return sp.IndexedBase(Rf"\mathcal{{H}}^\mathrm{{{typ}}}")
    return sp.IndexedBase(Rf"\mathcal{{H}}^\mathrm{{LS,{typ}}}")


def _order_decay_products(isobar: DecayNode, first_id: FinalStateID) -> DecayNode:
    """Write the children of a decay node in the DPD cyclic pair ordering.

    The Clebsch–Gordan factors of an isobar node depend on which of its two children is
    listed first, and so does the isobar Wigner-:math:`d` function. The latter is
    constructed from `.get_decay_product_ids`, which follows the cyclic pair ordering
    :math:`(23)1, (31)2, (12)3` of `the DPD paper
    <https://journals.aps.org/prd/abstract/10.1103/PhysRevD.101.034033>`_ (Eq. 7), so
    the node has to be brought into that same ordering before its Clebsch–Gordan factors
    are formulated.
    """
    child1 = to_particle(isobar.child1)
    if isinstance(child1, State) and child1.index == first_id:
        return isobar
    return attrs.evolve(isobar, child1=isobar.child2, child2=isobar.child1)


def _formulate_clebsch_gordan_factors(
    isobar: IsobarNode,
    helicities: dict[Particle, sp.Rational | sp.Symbol],
) -> sp.Expr:
    if isobar.interaction is None:
        msg = "Cannot formulate amplitude model in LS-basis if LS-couplings are missing"
        raise ValueError(msg)
    # https://github.com/ComPWA/ampform/blob/65b4efa/src/ampform/helicity/__init__.py#L785-L802
    # and supplementary material p.1 (https://cds.cern.ch/record/2824328/files)
    child1 = to_particle(isobar.child1)
    child2 = to_particle(isobar.child2)
    child1_helicity = helicities[child1]
    child2_helicity = helicities[child2]
    cg_ss = CG(
        j1=child1.spin,
        m1=child1_helicity,
        j2=child2.spin,
        m2=-child2_helicity,
        j3=isobar.interaction.S,
        m3=child1_helicity - child2_helicity,
    )
    cg_ll = CG(
        j1=isobar.interaction.L,
        m1=0,
        j2=isobar.interaction.S,
        m2=child1_helicity - child2_helicity,
        j3=isobar.parent.spin,
        m3=child1_helicity - child2_helicity,
    )
    sqrt_factor = sp.sqrt((2 * isobar.interaction.L + 1) / (2 * isobar.parent.spin + 1))
    return sqrt_factor * cg_ll * cg_ss


@cache
def _generate_amplitude_index_bases() -> dict[FinalStateID, sp.IndexedBase]:
    return dict(enumerate(sp.symbols(R"A^(1:4)", cls=sp.IndexedBase), 1))  # ty: ignore[invalid-explicit-return]


class _AlignmentWignerGenerator:
    def __init__(
        self,
        reference_subsystem: FinalStateID = 1,
        *,
        massless_states: set[int] | None = None,
    ) -> None:
        self.massless_states = massless_states or set()
        self.angle_definitions: dict[sp.Symbol, sp.Expr] = {}
        self.reference_subsystem = reference_subsystem

    def __call__(
        self,
        j: sp.Rational,
        m: sp.Rational | sp.Symbol,
        m_prime: sp.Rational | sp.Symbol,
        rotated_state: int,
        aligned_subsystem: int,
    ) -> sp.Rational | WignerD | sp.KroneckerDelta:
        if j == 0:
            return sp.Rational(1)
        if rotated_state in self.massless_states:
            return sp.KroneckerDelta(m, m_prime)
        zeta, zeta_expr = formulate_zeta_angle(
            rotated_state, aligned_subsystem, self.reference_subsystem
        )
        self.angle_definitions[zeta] = zeta_expr
        return Wigner.d(j, m, m_prime, zeta)


class DynamicsConfigurator:
    def __init__(self, decay: ThreeBodyDecay) -> None:
        self.__decay = decay
        self.__dynamics_builders: dict[ThreeBodyDecayChain, DynamicsBuilder] = {}

    def register_builder(self, identifier, builder: DynamicsBuilder) -> None:
        """Assign dynamics to one chain, or to all chains with a resonance name."""
        chain = self.__get_chain(identifier)
        if isinstance(identifier, str):
            for candidate in self.__decay.chains:
                if candidate.resonance.name == identifier:
                    self.__dynamics_builders[candidate] = builder
        else:
            self.__dynamics_builders[chain] = builder

    def get_builder(self, identifier) -> DynamicsBuilder:
        chain = self.__get_chain(identifier)
        return self.__dynamics_builders.get(chain, lambda _: DefinedExpression())

    def __get_chain(self, identifier) -> ThreeBodyDecayChain:
        if isinstance(identifier, ThreeBodyDecayChain):
            chain = identifier
            if chain not in set(self.__decay.chains):
                msg = f"Decay does not have chain with resonance {chain.resonance.name}"
                raise ValueError(msg)
            return chain
        if isinstance(identifier, str):
            return self.__decay.find_chain(identifier)
        msg = f"Cannot get decay chain for identifier type {type(identifier)}"
        raise NotImplementedError(msg)

    @property
    def decay(self) -> ThreeBodyDecay:
        return self.__decay


def _binary_operation(op: Callable[[Any, Any], Any]):
    def decorator(func):
        @wraps(func)
        def wrapper(self: DefinedExpression, other):
            if isinstance(other, DefinedExpression):
                return DefinedExpression(
                    expression=op(self.expression, other.expression),
                    parameters=self.parameters | other.parameters,
                    subexpressions=self.subexpressions | other.subexpressions,
                )
            return DefinedExpression(
                expression=op(self.expression, other),
                parameters=self.parameters,
                subexpressions=self.subexpressions,
            )

        return wrapper

    return decorator


@define
class DefinedExpression:
    expression: sp.Expr = field(converter=sp.sympify, default=sp.S.One)  # ty: ignore[invalid-assignment]
    parameters: dict[sp.Basic, complex | float] = field(factory=dict)
    subexpressions: dict[sp.Basic, sp.Expr] = field(factory=dict)

    @_binary_operation(operator.mul)
    def __mul__(self, other) -> DefinedExpression: ...  # ty: ignore[invalid-implicit-return-in-function-with-stub-body]
    @_binary_operation(operator.add)
    def __add__(self, other) -> DefinedExpression: ...  # ty: ignore[invalid-implicit-return-in-function-with-stub-body]
    @_binary_operation(operator.sub)
    def __sub__(self, other) -> DefinedExpression: ...  # ty: ignore[invalid-implicit-return-in-function-with-stub-body]
    @_binary_operation(operator.truediv)
    def __truediv__(self, other) -> DefinedExpression: ...  # ty: ignore[invalid-implicit-return-in-function-with-stub-body]
    @_binary_operation(operator.pow)
    def __pow__(self, other) -> DefinedExpression: ...  # ty: ignore[invalid-implicit-return-in-function-with-stub-body]


DynamicsBuilder = Callable[[ThreeBodyDecayChain], DefinedExpression]
"""Protocol for functions that formulate dynamics expressions for decay chains."""


def create_mass_symbol_mapping(decay: ThreeBodyDecay) -> dict[sp.Symbol, float]:
    return {
        create_mass_symbol(decay.states[i]): decay.states[i].mass
        for i in sorted(decay.states)  # ensure that dict keys are sorted by state ID
    }


def create_mass_symbol(particle: IsobarNode | Particle | State, /) -> sp.Symbol:
    particle = to_particle(particle)
    if isinstance(particle, State):
        return sp.Symbol(f"m{particle.index}", nonnegative=True)
    return sp.Symbol(f"m_{{{particle.latex}}}", nonnegative=True)


def formulate_invariants(decay: ThreeBodyDecay) -> dict[sp.Symbol, sp.Expr]:
    s1, s2, s3 = sp.symbols("sigma1:4", nonnegative=True)
    return {
        s1: formulate_third_mandelstam(decay, 2, 3),
        s2: formulate_third_mandelstam(decay, 3, 1),
        s3: formulate_third_mandelstam(decay, 1, 2),
    }


def formulate_third_mandelstam(
    decay: ThreeBodyDecay,
    x_mandelstam: FinalStateID = 1,
    y_mandelstam: FinalStateID = 2,
) -> sp.Add:
    m0, m1, m2, m3 = create_mass_symbol_mapping(decay)
    sigma_x = sp.Symbol(f"sigma{x_mandelstam}", nonnegative=True)
    sigma_y = sp.Symbol(f"sigma{y_mandelstam}", nonnegative=True)
    return compute_third_mandelstam(sigma_x, sigma_y, m0, m1, m2, m3)
