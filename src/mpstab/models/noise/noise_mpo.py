"""Noisy expectation values from matrix product operators, without sampling.

The dressed observable ``O`` is carried backward through the rotation chain
as an MPO, the Heisenberg picture: a rotation conjugates it, ``O <- R^dag O
R``, and a noise location applies the adjoint of its channel,

- ``O <- q O + sum_P p_P P' O P'`` for the faults of a Pauli channel;
- ``O <- sum_{A, B} chi[A, B] B' O A'`` for a general one, its coherences
  included (:class:`~mpstab.models.noise.events.KrausChannel`), the adjoint
  of ``rho -> sum chi[A, B] A' rho B'``.

The density matrix can be carried forward in the same way, the Schrödinger
picture: ``rho <- R rho R^dag`` and ``rho <- sum chi[A, B] A' rho B'``,
starting from the initial product state. The value is ``Tr(rho_t O_t)`` at
any position ``t`` of the chain, so the two can meet anywhere: each then
covers part of the depth, where the bond dimensions are smaller.

Keeping ``rho_t`` and ``O_t`` at every position gives the derivative of the
value with respect to every rotation angle and noise parameter, and its change
when any single error is removed, from one pass each way
(:func:`noise_gradient`).

Every fault order is included at once, with no sampling and no
quasi-probability: the only approximation is the truncation of the two
MPOs, whose kept fraction of squared norm is recorded at every step. Noise
damps their entanglement, so the stronger the noise, the smaller the bond
they need.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import NamedTuple

import numpy as np

from mpstab.hamiltonians import Observable, pauli_terms
from mpstab.models.noise.compile import CompiledNoise
from mpstab.models.noise.mc_noise_estimator import NoisyExpectation, _stratum_weights


@dataclass(frozen=True)
class NoiseMPO:
    """
    The default method of :meth:`~mpstab.HSMPO.noisy_expectation`: every
    rotation and every noise channel applied exactly to matrix product
    operators, with no sampling. The only error is their truncation to the
    surrogate's ``max_bond_dimension``, estimated by
    :attr:`~mpstab.models.noise.NoisyExpectation.truncation_error`.

    Attributes:
        split: where the two halves of the computation meet, as a fraction
            of the rotation chain. The noisy density matrix is carried
            forward from the initial state through the first ``split`` of the
            chain, the observable backward through the rest, and the value is
            the trace of their product. Every split gives the same value up
            to truncation; they differ in the bond dimension they need.

            - ``0``, the default, carries the observable alone, in the
              Heisenberg picture. Its MPO starts as a few Pauli strings and
              grows only inside the observable's light cone, so local
              observables and shallow cones keep it small, and the noise
              damps it further. It never has to hold the state, which makes
              it the safe choice.
            - ``0.5`` halves the depth each MPO crosses. On deep circuits the
              observable's MPO grows with the depth it crosses, and two
              half-depth MPOs can need a smaller bond than one full-depth
              MPO. The price is the density matrix: for a nearly pure state
              it needs about the square of the state's bond dimension. So
              this loses when the state becomes entangled early and the noise
              is weak, as on narrow, deep circuits with Clifford two-qubit
              couplings.
            - ``1`` carries the density matrix alone, in the Schrödinger
              picture.

            To choose on a given circuit, run both at the same
            ``max_bond_dimension`` and keep the one with the smaller
            ``truncation_error``.
        error_estimate: how
            :attr:`~mpstab.models.noise.NoisyExpectation.truncation_error` is
            estimated.

            - ``"norm"``, the default, from the squared norm the truncations
              drop, in the same run: the sum of the absolute coefficients of
              the observable times ``sqrt(1 - operator_fidelity)``. It is
              cheap and errs on the safe side, often by an order of
              magnitude, as if all the dropped weight landed on the value.
            - ``"doubled_bond"`` runs once more with ``max_bond_dimension``
              doubled and gives the difference of the two values. The value
              returned is still the one at ``max_bond_dimension``. Since the
              truncation error falls quickly with the bond, the difference is
              close to the error of that value. It costs a run at twice the
              bond, and it sees only what the bond cap drops: what the engine
              drops below its ``svd_cutoff`` is the same in both runs.

            To choose the bond of a fit, run one of its circuits with
            ``"doubled_bond"`` at increasing ``max_bond_dimension`` and keep
            the smallest whose errors are well below the shot noise of the
            data, a tenth of it for instance. ``"norm"`` would pick a larger
            bond than needed.
    """

    split: float = 0.0
    error_estimate: str = "norm"


def noise_mpo_expectation(
    compiled: CompiledNoise,
    observable: Observable,
    split: float = 0.0,
    error_estimate: str = "norm",
) -> NoisyExpectation:
    """
    Expectation value of ``observable`` on the noisy circuit, by
    :class:`NoiseMPO`: MPOs carrying every rotation and every noise channel,
    capped at the surrogate's ``max_bond_dimension``. The circuit is first
    restricted to the observable's causal cone
    (:meth:`~mpstab.models.noise.CompiledNoise.restricted_to`), which is exact.

    Args:
        compiled: the noisy circuit, from :func:`~mpstab.models.noise.compile_noise`.
        observable: a Pauli string or any other format
            :func:`~mpstab.hamiltonians.pauli_terms` accepts.
        split: fraction of the rotation chain the density matrix covers
            forward before it meets the observable, which covers the rest
            backward: ``0`` is the Heisenberg picture alone, ``1`` the
            Schrödinger picture alone. :class:`NoiseMPO` explains how to
            choose it.
        error_estimate: ``"norm"`` or ``"doubled_bond"``, how
            ``truncation_error`` is estimated, as in :class:`NoiseMPO`.

    Returns:
        A :class:`~mpstab.models.noise.NoisyExpectation` with ``stderr``
        zero and nothing sampled. ``operator_bond`` is the largest bond of
        either MPO and ``operator_fidelity`` the product of the squared-norm
        fractions their truncations kept; ``truncation_error`` estimates the
        bias the truncation leaves in the value.

    Raises:
        NotImplementedError: if the tensor-network engine cannot build density
            matrices
            (:meth:`~mpstab.engines.TensorNetworkEngine.density_operator`).
        ValueError: on an unknown ``error_estimate``, or ``"doubled_bond"``
            for a surrogate with no ``max_bond_dimension``.

    Example::

        from qibo import Circuit, gates
        from mpstab import HSMPO
        from mpstab.models.noise.compile import compile_noise
        from mpstab.models.noise.events import PauliChannel
        from mpstab.models.noise.noise_mpo import noise_mpo_expectation

        circuit = Circuit(2)
        circuit.add(gates.RY(0, theta=0.4))
        circuit.add(gates.CNOT(0, 1))
        events = [
            PauliChannel(after_gate=g, qubits=(0, 1), probs={"XX": 0.02, "ZI": 0.01})
            for g in range(2)
        ]
        compiled = compile_noise(HSMPO(circuit), events)
        print(noise_mpo_expectation(compiled=compiled, observable="ZZ").mean)
        # The same value, the density matrix covering half of the chain:
        print(noise_mpo_expectation(compiled=compiled, observable="ZZ", split=0.5).mean)
    """
    (result,) = noise_mpo_expectations(
        compiled, [observable], split=split, error_estimate=error_estimate
    )
    return result


def noise_mpo_expectations(
    compiled: CompiledNoise,
    observables: Sequence[Observable],
    split: float = 0.0,
    error_estimate: str = "norm",
) -> list[NoisyExpectation]:
    """
    :func:`noise_mpo_expectation` for several observables of one circuit,
    sharing what they can.

    The density matrix covers the first ``split`` of the chain once, for all
    the observables, inside the causal cone of all of them together; each
    observable then covers the rest backward on its own, inside its own
    cone. So ``split`` sets what is shared:

    - ``0``, the default, shares nothing but the compilation: one Heisenberg
      pass per observable, each over its own light cone. Its cost grows with
      the number of observables and the size of their cones, and each value
      is as accurate as with :func:`noise_mpo_expectation` alone.
    - ``1`` shares almost everything: one density matrix carried over the
      chain, each observable only across the noise after the last rotation,
      then ``Tr(rho O_k)``, so the cost hardly grows with the number of
      observables. The density matrix holds the
      whole state, not one light cone, so it needs a larger bond than the
      observables to be as accurate, and it loses its accuracy first as the
      circuit gets deeper: compare the ``truncation_error`` of the two on
      one circuit before choosing for many.

    Args:
        compiled: the noisy circuit, from :func:`~mpstab.models.noise.compile_noise`.
        observables: a list with one entry per result, each one observable in
            any format :func:`~mpstab.hamiltonians.pauli_terms` accepts:
            ``["ZII", {"ZZI": 0.5, "IZZ": 0.5}]`` gives two results, ``<ZII>``
            and ``0.5 <ZZI> + 0.5 <IZZ>``.
        split: fraction of the rotation chain the shared density matrix
            covers, as in :class:`NoiseMPO`.
        error_estimate: ``"norm"`` or ``"doubled_bond"``, how
            ``truncation_error`` is estimated, as in :class:`NoiseMPO`.

    Returns:
        One :class:`~mpstab.models.noise.NoisyExpectation` per observable, in
        order, as :func:`noise_mpo_expectation` gives it: its
        ``operator_fidelity`` and ``truncation_error`` count the truncations
        of the shared density matrix and of its own observable.

    Raises:
        ValueError: on an unknown ``error_estimate``, or ``"doubled_bond"``
            for a surrogate with no ``max_bond_dimension``.

    Example::

        from qibo import Circuit, gates
        from mpstab import HSMPO
        from mpstab.models.noise.compile import compile_noise
        from mpstab.models.noise.events import PauliChannel
        from mpstab.models.noise.noise_mpo import noise_mpo_expectations

        circuit = Circuit(3)
        circuit.add(gates.RY(0, theta=0.4))
        circuit.add(gates.CNOT(0, 1))
        circuit.add(gates.CNOT(1, 2))
        events = [
            PauliChannel(after_gate=g, qubits=(0, 1), probs={"XX": 0.02, "ZI": 0.01})
            for g in range(2)
        ]
        compiled = compile_noise(HSMPO(circuit), events)
        observables = ["ZII", "ZZI", "IZZ", "XXX"]
        # One Heisenberg pass each, or one density matrix for all:
        each = noise_mpo_expectations(compiled=compiled, observables=observables)
        shared = noise_mpo_expectations(
            compiled=compiled, observables=observables, split=1.0
        )
        print([result.mean for result in each], [result.mean for result in shared])
    """
    if error_estimate not in ("norm", "doubled_bond"):
        raise ValueError(
            f"error_estimate={error_estimate!r}: use 'norm' or 'doubled_bond'."
        )
    if error_estimate == "doubled_bond" and compiled.hsmpo.max_bond_dimension is None:
        raise ValueError(
            "error_estimate='doubled_bond' doubles max_bond_dimension, which this "
            "surrogate does not set."
        )
    results = _expectations_at_bond(compiled, observables, split, bond_factor=1)
    if error_estimate == "doubled_bond":
        doubled = _expectations_at_bond(compiled, observables, split, bond_factor=2)
        results = [
            replace(result, truncation_error=abs(result.mean - doubled_result.mean))
            for result, doubled_result in zip(results, doubled)
        ]
    return results


def _expectations_at_bond(compiled, observables, split, bond_factor):
    """
    :func:`noise_mpo_expectations` with the bond cap of the surrogate times
    ``bond_factor``, and the ``"norm"`` estimate of the truncation error.
    """
    mpo_passes = _NoiseMPOPasses(compiled, list(observables), bond_factor)
    meeting_position = int(round(np.clip(split, 0.0, 1.0) * mpo_passes.n_rotations))
    density = mpo_passes.density_until(meeting_position)
    forward_fidelity = float(np.prod(mpo_passes.kept_squared_norm_fractions))
    results = []
    for observable_index, (_, coefficients) in enumerate(mpo_passes.dressed_pauli_sums):
        observable_operator, kept_fractions, largest_bond_dimension = (
            mpo_passes.observable_from(meeting_position, observable_index)
        )
        value = mpo_passes.engine.operator_trace_product(density, observable_operator)
        operator_fidelity = forward_fidelity * float(np.prod(kept_fractions))
        # The last coefficient is the constant, carried by the identity.
        coefficient_l1_norm = sum(abs(c) for c in coefficients[:-1])
        results.append(
            NoisyExpectation(
                mean=float(np.real(value)),
                stderr=0.0,
                n_patterns=0,
                fidelities=np.zeros(0),
                stratum_weights=_stratum_weights(
                    mpo_passes.restricted_to_observable(observable_index)
                ).stratum_weights,
                n_samples=0,
                operator_bond=max(
                    mpo_passes.largest_bond_dimension, largest_bond_dimension
                ),
                operator_fidelity=operator_fidelity,
                truncation_error=coefficient_l1_norm
                * math.sqrt(max(1.0 - operator_fidelity, 0.0)),
            )
        )
    return results


@dataclass
class NoiseGradient:
    """
    Result of :func:`noise_gradient` for one observable.

    Attributes:
        mean: the noisy expectation value.
        gate_derivatives: derivative of ``mean`` with respect to the angle of each magic
            gate, as the gate defines it, keyed by the gate's index in
            ``ansatz.circuit.queue``.
        event_derivatives: derivative of ``mean`` with respect to the
            parameters of each noise event, keyed by the event's index in the list given to
            :func:`~mpstab.models.noise.compile_noise`:

            - a :class:`~mpstab.models.noise.events.CoherentRotation` gives
              the derivative with respect to its ``angle``;
            - a :class:`~mpstab.models.noise.events.PauliChannel` gives
              ``{P: d mean / d probs[P]}``, the no-fault probability making
              up the difference;
            - a :class:`~mpstab.models.noise.events.KrausChannel` gives, for
              its process matrix ``chi``, ``{A: d mean / d chi[A, A]}`` on the
              diagonal, ``chi[I, I]`` making up the difference as trace
              preservation requires, and ``{(A, B): d mean / d Re chi[A, B]
              + i d mean / d Im chi[A, B]}`` above it, ``chi[B, A]`` being
              the conjugate.

            Gates, events and terms that cannot reach the observable are left
            out, since their derivative is zero, and so are terms of zero
            probability, which :func:`~mpstab.models.noise.compile_noise`
            drops.
        removal_changes: the change of ``mean`` when each noise event is
            removed, the value without it minus the value with it, keyed as
            :attr:`event_derivatives`:
            how much that one error moves the result. It is exact, not a
            first-order estimate. Events that cannot reach the observable are
            left out, since removing them changes nothing.
        term_values: with ``return_term_values=True``, the noisy value of
            each Pauli term of the observable, keyed by the term: the
            derivative of ``mean`` with respect to that term's coefficient.
        operator_bond: largest bond dimension of the density matrix and of
            this observable's MPO.
        operator_fidelity: product of the squared-norm fractions their
            truncations kept.
        rule_derivatives: from :meth:`~mpstab.HSMPO.noisy_gradient`, the
            derivative of ``mean`` with respect to the parameter of each rule
            of the :class:`~mpstab.models.noise.NoiseModel`, keyed by the
            rule's index in ``noise.rules``: the angle of a
            :class:`~mpstab.models.noise.CoherentError`, ``lam`` of a
            :class:`~mpstab.models.noise.DepolarizingError`, ``gamma`` of an
            :class:`~mpstab.models.noise.AmplitudeDampingError`, ``p`` of a
            :class:`~mpstab.models.noise.StatePreparationError`, the scale of
            the time of a
            :class:`~mpstab.models.noise.ThermalRelaxationError`, and
            ``{label: derivative}`` for the probabilities of a
            :class:`~mpstab.models.noise.PauliError`. The events of a rule
            depend on its parameter through the error's ``scaled``, so a
            timed rule's events add up with the weight of their moments.
            ``KrausError`` and ``ReadoutError`` rules have no parameter and no
            entry. Without named parameters, a rule at zero strength has no
            entry either (a :class:`PauliError` label at probability zero
            none in its dict), since its faults are not compiled; with them,
            the zero-probability faults are kept for their derivatives. Empty
            from :func:`noise_gradient`, which has no rules.
        parameter_derivatives: from :meth:`~mpstab.HSMPO.noisy_gradient`, the
            derivative of ``mean`` with respect to each named parameter of the
            noise model (:meth:`~mpstab.models.noise.NoiseModel.parameters`):
            the sum of :attr:`rule_derivatives` over the rules sharing it,
            in the order of ``parameters()``: one row of the Jacobian of a
            fit.
    """

    mean: float
    gate_derivatives: dict[int, float]
    event_derivatives: dict[int, float | dict]
    removal_changes: dict[int, float]
    term_values: dict[str, float]
    operator_bond: int
    operator_fidelity: float
    rule_derivatives: dict[int, float | dict[str, float]] = field(default_factory=dict)
    parameter_derivatives: dict[str, float] = field(default_factory=dict)


def noise_gradient(
    compiled: CompiledNoise,
    observables: Sequence[Observable],
    return_term_values: bool = False,
    checkpoint_interval: int | None = None,
) -> list[NoiseGradient]:
    """
    The noisy value of each observable, its derivative with respect to every
    gate angle and every noise parameter, and its change when any single
    error is removed, from one forward pass of the density matrix, shared by
    all the observables, and one backward pass of each. Every MPO is capped
    at the surrogate's ``max_bond_dimension``; the circuit is restricted to
    the causal cone of all the observables together, and the backward pass of
    each to its own, both exactly.

    With ``rho_t`` the density matrix just before an element of the chain and
    ``O_t`` the observable just after it, the value is ``Tr(rho_t E(O_t))``
    for that element ``E``, so

    - a rotation ``R = exp(-i angle/2 G)`` has derivative
      ``Im Tr(G rho_t C)``, with ``C = R^dag O_t R``;
    - a term ``w L O R`` of a channel in the Heisenberg picture has
      derivative ``Tr(rho_t L O_t R)`` with respect to ``w``;
    - removing a noise channel or a coherent rotation gives
      ``Tr(rho_t O_t)``, exactly.

    Each trace contracts only the sites from the first to the last letter of
    its Paulis: the rest of the chain enters as environments of
    ``Tr(rho_t O_t)``, kept from one element to the next wherever neither MPO
    changed.

    Memory: the density matrix is stored only every ``checkpoint_interval``
    elements of the chain and recomputed from there, one segment at a time,
    as the observables pass back through it. That holds about ``E /
    checkpoint_interval + checkpoint_interval`` density MPOs for ``E``
    elements, plus one MPO per observable, for the price of a second forward
    pass. The default, close to ``sqrt(E)``, keeps the fewest;
    ``checkpoint_interval >= E`` stores every density matrix and needs no
    second pass.

    Args:
        compiled: the noisy circuit, from :func:`~mpstab.models.noise.compile_noise`.
        observables: the observables, each a Pauli string or any other format
            :func:`~mpstab.hamiltonians.pauli_terms` accepts; a single one
            still goes in a list.
        return_term_values: also return the noisy value of each Pauli term of
            each observable (:attr:`NoiseGradient.term_values`).
        checkpoint_interval: elements of the chain between stored density
            matrices; ``None`` for about ``sqrt(E)``.

    Returns:
        One :class:`NoiseGradient` per observable, in order.

    Example::

        from qibo import Circuit, gates
        from mpstab import HSMPO
        from mpstab.models.noise.compile import compile_noise
        from mpstab.models.noise.events import CoherentRotation, PauliChannel
        from mpstab.models.noise.noise_mpo import noise_gradient

        circuit = Circuit(2)
        circuit.add(gates.RY(0, theta=0.4))
        circuit.add(gates.CNOT(0, 1))
        events = [
            PauliChannel(after_gate=0, qubits=(0,), probs={"X": 0.05}),
            CoherentRotation(after_gate=1, generator="ZZ", angle=0.02),
        ]
        compiled = compile_noise(HSMPO(circuit), events)
        zz, xx = noise_gradient(compiled=compiled, observables=["ZZ", "XX"])
        print(zz.mean, zz.gate_derivatives, zz.event_derivatives, zz.removal_changes)
    """
    mpo_passes = _NoiseMPOPasses(compiled, list(observables))
    observable_sweeps = mpo_passes.sweep(
        checkpoint_interval=checkpoint_interval,
        return_term_values=return_term_values,
    )
    return [
        _collect_by_gate_and_event(mpo_passes, observable_sweep)
        for observable_sweep in observable_sweeps
    ]


def _collect_by_gate_and_event(mpo_passes, sweep) -> NoiseGradient:
    """
    Gather one observable's derivatives and removal changes, found for each
    rotation, location, fault and coherence of the compiled chain, by the gate
    or the noise event they come from.
    """
    compiled = mpo_passes.compiled
    gate_derivatives, event_derivatives, removal_changes = {}, {}, {}
    for rotation_index in np.flatnonzero(sweep.rotation_reached):
        # The chain's angle is the dressing sign times the gate's angle.
        derivative = float(
            sweep.rotation_derivatives[rotation_index]
            * compiled.rotation_dressing_sign[rotation_index]
        )
        gate_index = int(compiled.rotation_gate_index[rotation_index])
        event_index = int(compiled.rotation_event_index[rotation_index])
        if gate_index >= 0:
            gate_derivatives[gate_index] = (
                gate_derivatives.get(gate_index, 0.0) + derivative
            )
        else:
            event_derivatives[event_index] = (
                event_derivatives.get(event_index, 0.0) + derivative
            )
            removal_changes[event_index] = (
                sweep.rotation_removal_values[rotation_index] - sweep.mean
            )
    for location_index in np.flatnonzero(sweep.location_reached):
        event_index = int(compiled.location_event[location_index])
        removal_changes[event_index] = (
            sweep.location_removal_values[location_index] - sweep.mean
        )
    for fault_index in np.flatnonzero(sweep.fault_reached):
        location_index = compiled.fault_location[fault_index]
        event_index = int(compiled.location_event[location_index])
        label = compiled.fault_labels[fault_index]
        event_derivatives.setdefault(event_index, {})[label] = float(
            sweep.fault_derivatives[fault_index]
        )
    for coherence_index in np.flatnonzero(sweep.coherence_reached):
        location_index = compiled.coherence_location[coherence_index]
        event_index = int(compiled.location_event[location_index])
        labels = tuple(compiled.coherence_labels[coherence_index])
        event_derivatives.setdefault(event_index, {})[labels] = complex(
            sweep.coherence_derivatives[coherence_index]
        )
    return NoiseGradient(
        mean=sweep.mean,
        gate_derivatives=gate_derivatives,
        event_derivatives=event_derivatives,
        removal_changes=removal_changes,
        term_values=sweep.term_values,
        operator_bond=max(
            mpo_passes.largest_bond_dimension, sweep.largest_bond_dimension
        ),
        operator_fidelity=sweep.operator_fidelity,
    )


# Kinds of chain elements.
_LOCATION, _ROTATION = 0, 1
# Kinds of the terms of a channel.
_IDENTITY, _FAULT, _COHERENCE, _CONJUGATE = 0, 1, 2, 3


class _ChannelTerm(NamedTuple):
    """
    A term ``weight * L O R`` of a location's channel in the Heisenberg
    picture, and what it comes from: ``kind`` is ``_IDENTITY`` (no fault),
    ``_FAULT``, ``_COHERENCE`` or ``_CONJUGATE`` (the coherence's conjugate
    term), and ``index`` the index of the fault or coherence in the compiled
    circuit, ``-1`` for the identity.
    """

    weight: complex
    left_pauli: str
    right_pauli: str
    kind: int
    index: int


class _ObservableCone(NamedTuple):
    """What can reach one observable, inside the cone shared by all of them."""

    active_elements: np.ndarray  # one boolean per chain element
    kept_rotations: np.ndarray  # indices
    kept_fault_mask: np.ndarray
    kept_coherence_mask: np.ndarray


class _NoiseMPOPasses:
    """
    The forward and backward MPO passes along one compiled circuit.

    The chain is a list of elements (:func:`_chain_elements`). The density
    matrix crosses it forward from the initial state, each observable
    backward from the end. Every operation on the two goes through the
    tensor-network engine
    (:meth:`~mpstab.engines.TensorNetworkEngine.density_operator`,
    :meth:`~mpstab.engines.TensorNetworkEngine.apply_pauli_superoperator`,
    ...), on the operators it hands back.
    """

    def __init__(self, compiled, observables, bond_factor: int = 1):
        self.hsmpo = compiled.hsmpo
        self.engine = self.hsmpo.tn_engine
        # The surrogate's cap, times bond_factor for an error estimate.
        self.max_bond_dimension = (
            None
            if self.hsmpo.max_bond_dimension is None
            else bond_factor * self.hsmpo.max_bond_dimension
        )
        n_qubits = compiled.nqubits
        # Each observable as (constant, {Pauli: coefficient}, [(dressed
        # Pauli, sign)]).
        parsed_observables = []
        for observable in observables:
            constant, terms = pauli_terms(observable, n_qubits)
            dressed = compiled.dress_observables(list(terms))
            parsed_observables.append((constant, terms, dressed))
        compiled = compiled.restricted_to(
            [pauli for _, _, dressed in parsed_observables for pauli, _ in dressed]
        )
        self.compiled = compiled
        # Each observable as (dressed Pauli strings, coefficients), with the
        # identity string carrying its constant.
        self.dressed_pauli_sums = [
            (
                [pauli for pauli, _ in dressed] + ["I" * n_qubits],
                [
                    coefficient * sign
                    for coefficient, (_, sign) in zip(terms.values(), dressed)
                ]
                + [constant],
            )
            for constant, terms, dressed in parsed_observables
        ]
        # Each observable's terms as (label, dressed Pauli, sign).
        self.term_labels_and_signs = [
            [(label, pauli, sign) for label, (pauli, sign) in zip(terms, dressed)]
            for _, terms, dressed in parsed_observables
        ]
        self.n_rotations = len(compiled.generators)
        self.heisenberg_channel_terms = _heisenberg_channel_terms(compiled)
        self.chain_elements, self.first_element_of_position = _chain_elements(compiled)
        # Each observable's own cone inside the shared one, when they differ.
        self.observable_cones = [None] * len(parsed_observables)
        if len(parsed_observables) > 1:
            self.observable_cones = [
                self._observable_cone([pauli for pauli, _ in dressed])
                for _, _, dressed in parsed_observables
            ]
        self.kept_squared_norm_fractions = []
        self.largest_bond_dimension = 1

    # -- One element at a time ------------------------------------------------

    def _observable_cone(self, dressed_paulis) -> _ObservableCone:
        """Which elements, faults and coherences can reach ``dressed_paulis``."""
        compiled = self.compiled
        kept_rotations, kept_fault_mask, kept_coherence_mask = compiled._causal_cone(
            dressed_paulis
        )
        rotation_reaches = np.zeros(self.n_rotations, dtype=bool)
        rotation_reaches[kept_rotations] = True
        location_reaches = np.zeros(len(self.heisenberg_channel_terms), dtype=bool)
        location_reaches[compiled.fault_location[kept_fault_mask]] = True
        location_reaches[compiled.coherence_location[kept_coherence_mask]] = True
        active_elements = np.array(
            [
                (
                    rotation_reaches[index]
                    if kind == _ROTATION
                    else location_reaches[index]
                )
                for kind, index in self.chain_elements
            ],
            dtype=bool,
        )
        return _ObservableCone(
            active_elements, kept_rotations, kept_fault_mask, kept_coherence_mask
        )

    def _channel_terms_in_cone(self, location, cone) -> list[_ChannelTerm]:
        """
        The Heisenberg terms of a location that reach one observable: the
        faults and coherences outside its cone leave it unchanged, so they
        join the no-fault term.
        """
        channel_terms = self.heisenberg_channel_terms[location]
        if cone is None:
            return channel_terms
        terms_in_cone = [
            term
            for term in channel_terms[1:]
            if (term.kind == _FAULT and cone.kept_fault_mask[term.index])
            or (term.kind != _FAULT and cone.kept_coherence_mask[term.index])
        ]
        fault_probability_in_cone = sum(
            term.weight for term in terms_in_cone if term.kind == _FAULT
        )
        no_fault_term = channel_terms[0]._replace(
            weight=1.0 - fault_probability_in_cone
        )
        return [no_fault_term] + terms_in_cone

    def _record_largest_bond(self, operator):
        """Record the largest bond dimension the passes have reached."""
        self.largest_bond_dimension = max(
            self.largest_bond_dimension, self.engine.operator_bond_dimension(operator)
        )

    def _carry_density_forward(self, density, element) -> float:
        """
        Carry the density matrix across one element, in place.

        Returns:
            The fraction of its squared norm the truncation kept.
        """
        kind, index = element
        if kind == _LOCATION:
            # Schrödinger picture: each term with its two sides swapped.
            superoperator_terms = [
                (term.weight, term.right_pauli, term.left_pauli)
                for term in self.heisenberg_channel_terms[index]
            ]
        else:
            # R rho R^dag is the conjugation by the opposite angle.
            superoperator_terms = _rotation_terms(
                self.compiled.generators[index], -float(self.compiled.angles[index])
            )
        return self.engine.apply_pauli_superoperator(
            density, superoperator_terms, self.max_bond_dimension
        )

    def _carry_observable_backward(
        self, observable_operator, element, channel_terms=None
    ) -> float:
        """
        Carry an observable back across one element, in place.

        Args:
            observable_operator: the observable's MPO.
            element: ``(_LOCATION, location)`` or ``(_ROTATION, rotation)``.
            channel_terms: for a location, the terms of its channel to apply;
                ``None`` for all of them.

        Returns:
            The fraction of its squared norm the truncation kept.
        """
        kind, index = element
        if kind == _LOCATION:
            if channel_terms is None:
                channel_terms = self.heisenberg_channel_terms[index]
            superoperator_terms = [
                (term.weight, term.left_pauli, term.right_pauli)
                for term in channel_terms
            ]
        else:
            superoperator_terms = _rotation_terms(
                self.compiled.generators[index], float(self.compiled.angles[index])
            )
        return self.engine.apply_pauli_superoperator(
            observable_operator, superoperator_terms, self.max_bond_dimension
        )

    # -- Meeting at one position ---------------------------------------------

    def density_until(self, position: int):
        """
        The density matrix after positions ``0 .. position - 1``: their
        locations and rotations, so ``position`` itself is not reached.
        ``position = n_rotations + 1`` runs the whole chain.
        """
        density = self.engine.density_operator(self.hsmpo.initial_mps())
        last_element = self.first_element_of_position[position]
        for element in self.chain_elements[:last_element]:
            self.kept_squared_norm_fractions.append(
                self._carry_density_forward(density, element)
            )
            self._record_largest_bond(density)
        return density

    def observable_from(self, position: int, observable_index: int = 0):
        """
        Observable ``observable_index`` after the locations at positions
        ``position`` onwards and the rotations ``position`` onwards, in the
        Heisenberg picture, crossing only the elements of its own cone.

        Returns:
            ``(observable_operator, kept_fractions, largest_bond_dimension)``:
            its MPO, the squared-norm fraction each truncation kept, and the
            largest bond dimension it reached.
        """
        observable_operator = self.engine.pauli_sum_operator(
            *self.dressed_pauli_sums[observable_index], self.max_bond_dimension
        )
        cone = self.observable_cones[observable_index]
        kept_fractions = []
        largest_bond_dimension = self.engine.operator_bond_dimension(
            observable_operator
        )
        first_element = self.first_element_of_position[position]
        for element_index in range(len(self.chain_elements) - 1, first_element - 1, -1):
            if cone is not None and not cone.active_elements[element_index]:
                continue
            kind, index = self.chain_elements[element_index]
            channel_terms = (
                self._channel_terms_in_cone(index, cone) if kind == _LOCATION else None
            )
            kept_fractions.append(
                self._carry_observable_backward(
                    observable_operator, (kind, index), channel_terms
                )
            )
            largest_bond_dimension = max(
                largest_bond_dimension,
                self.engine.operator_bond_dimension(observable_operator),
            )
        return observable_operator, kept_fractions, largest_bond_dimension

    def restricted_to_observable(self, observable_index: int) -> CompiledNoise:
        """The compiled circuit reduced to the cone of one observable."""
        cone = self.observable_cones[observable_index]
        if cone is None:
            return self.compiled
        return self.compiled._restricted(
            cone.kept_rotations, cone.kept_fault_mask, cone.kept_coherence_mask
        )

    # -- Meeting at every element, for the gradient ---------------------------

    def sweep(self, checkpoint_interval=None, return_term_values=False) -> list:
        """
        The density matrix forward, checkpointed every ``checkpoint_interval``
        elements, then every observable backward, meeting the density matrix
        just before each element: one :class:`_ObservableSweep` per
        observable.
        """
        engine = self.engine
        n_elements = len(self.chain_elements)
        if checkpoint_interval is None:
            checkpoint_interval = math.isqrt(max(n_elements - 1, 0)) + 1
        checkpoint_interval = max(1, int(checkpoint_interval))
        segment_starts = list(range(0, n_elements, checkpoint_interval))
        last_segment_start = segment_starts[-1] if segment_starts else 0

        checkpoints, last_segment_densities, final_density = (
            self._forward_with_checkpoints(
                checkpoint_interval, last_segment_start, return_term_values
            )
        )
        sweeps = [_ObservableSweep(self, cone) for cone in self.observable_cones]
        if return_term_values:
            self._record_term_values(final_density, sweeps)
        del final_density

        observable_operators = [
            engine.pauli_sum_operator(*dressed_pauli_sum, self.max_bond_dimension)
            for dressed_pauli_sum in self.dressed_pauli_sums
        ]
        for sweep, observable_operator in zip(sweeps, observable_operators):
            sweep.record_bond_dimension(
                engine.operator_bond_dimension(observable_operator)
            )
        # Backward, one segment at a time from the last: the densities before
        # each of its elements, from the forward pass for the last segment
        # and recomputed from its checkpoint for the others.
        for segment_start in reversed(segment_starts):
            segment_end = min(segment_start + checkpoint_interval, n_elements)
            if segment_start == last_segment_start:
                densities = last_segment_densities
            else:
                densities = self._densities_of_segment(
                    checkpoints.pop(segment_start), segment_start, segment_end
                )
            for element_index in range(segment_end - 1, segment_start - 1, -1):
                density = densities.pop()
                for sweep, observable_operator in zip(sweeps, observable_operators):
                    self._meet_at_element(
                        element_index, density, observable_operator, sweep
                    )

        initial_density = engine.density_operator(self.hsmpo.initial_mps())
        forward_fidelity = float(np.prod(self.kept_squared_norm_fractions))
        for sweep, observable_operator in zip(sweeps, observable_operators):
            sweep.mean = float(
                np.real(
                    engine.operator_trace_product(initial_density, observable_operator)
                )
            )
            sweep.operator_fidelity = forward_fidelity * float(
                np.prod(sweep.kept_squared_norm_fractions)
            )
        return sweeps

    def _forward_with_checkpoints(
        self, checkpoint_interval, last_segment_start, through_the_end
    ):
        """
        Carry the density matrix forward over the chain, keeping a copy at
        the start of every segment and before every element of the last
        segment, which the backward passes meet first.

        Args:
            checkpoint_interval: elements per segment.
            last_segment_start: the element where the last segment starts.
            through_the_end: also cross the last element, for the final
                density matrix.

        Returns:
            ``(checkpoints, last_segment_densities, density)``: the copies at
            the segment starts, keyed by element index, the copies before
            each element of the last segment, in order, and the density
            matrix where the pass stopped.
        """
        engine = self.engine
        n_elements = len(self.chain_elements)
        density = engine.density_operator(self.hsmpo.initial_mps())
        checkpoints, last_segment_densities = {}, []
        for element_index, element in enumerate(self.chain_elements):
            if element_index >= last_segment_start:
                last_segment_densities.append(engine.copy_operator(density))
            elif element_index % checkpoint_interval == 0:
                checkpoints[element_index] = engine.copy_operator(density)
            if element_index < n_elements - 1 or through_the_end:
                self.kept_squared_norm_fractions.append(
                    self._carry_density_forward(density, element)
                )
                self._record_largest_bond(density)
        return checkpoints, last_segment_densities, density

    def _densities_of_segment(self, density, segment_start, segment_end) -> list:
        """
        The density matrix before each element ``segment_start ..
        segment_end - 1``, recomputed forward from ``density``, the one before
        ``segment_start``, which is overwritten.
        """
        densities = []
        for element_index in range(segment_start, segment_end):
            densities.append(self.engine.copy_operator(density))
            if element_index < segment_end - 1:
                self._carry_density_forward(density, self.chain_elements[element_index])
        return densities

    def _record_term_values(self, final_density, sweeps):
        """The noisy value of each Pauli term of each observable."""
        engine = self.engine
        for sweep, term_labels_and_signs in zip(sweeps, self.term_labels_and_signs):
            for label, dressed_pauli, sign in term_labels_and_signs:
                term_operator = engine.pauli_sum_operator([dressed_pauli], [1.0], None)
                value = engine.operator_trace_product(final_density, term_operator)
                sweep.term_values[label] = sign * float(np.real(value))

    def _meet_at_element(self, element_index, density, observable_operator, sweep):
        """
        One observable, just after element ``element_index``, meets the
        density matrix just before it: record what the element contributes,
        then carry the observable back across it.
        """
        cone = sweep.cone
        if cone is not None and not cone.active_elements[element_index]:
            return
        kind, index = self.chain_elements[element_index]
        if kind == _LOCATION:
            self._meet_at_location(index, density, observable_operator, sweep)
        else:
            self._meet_at_rotation(index, density, observable_operator, sweep)
        sweep.record_bond_dimension(
            self.engine.operator_bond_dimension(observable_operator)
        )

    def _meet_at_location(self, location, density, observable_operator, sweep):
        """
        At a noise location, with ``rho`` the density matrix before it and
        ``O`` the observable after it: the value without it, ``Tr(rho O)``,
        and the derivative with respect to each of its faults and
        coherences. A term ``w L O R`` of the channel contributes
        ``Tr(rho L O R) = Tr(R rho L O)``, one Pauli-pair trace.
        """
        channel_terms = self._channel_terms_in_cone(location, sweep.cone)
        # A coherence's own term traces to the conjugate of its partner's, so
        # the partner is enough.
        traced_terms = [term for term in channel_terms if term.kind != _COHERENCE]
        traces = self.engine.operator_pauli_pair_traces(
            density,
            observable_operator,
            [(term.right_pauli, term.left_pauli) for term in traced_terms],
        )
        # The first term is the identity: the value without the location.
        no_fault_trace = traces[0]
        sweep.location_removal_values[location] = no_fault_trace.real
        sweep.location_reached[location] = True
        for term, trace in zip(traced_terms[1:], traces[1:]):
            if term.kind == _FAULT:
                # p P O P + (1 - p) O: the derivative is Tr(rho P O P) - Tr(rho O).
                sweep.fault_derivatives[term.index] = (trace - no_fault_trace).real
                sweep.fault_reached[term.index] = True
            else:
                # w = s chi, trace = Tr(rho A' O B'): d/dchi = 2 s trace.
                sign = self.compiled.coherence_dressing_signs[term.index]
                sweep.coherence_derivatives[term.index] = 2.0 * sign * trace
                sweep.coherence_reached[term.index] = True
        sweep.kept_squared_norm_fractions.append(
            self._carry_observable_backward(
                observable_operator, (_LOCATION, location), channel_terms
            )
        )

    def _meet_at_rotation(self, rotation, density, observable_operator, sweep):
        """
        At a rotation ``R = exp(-i angle/2 G)``: the derivative with respect
        to its angle, and for a coherent error the value without it.
        """
        engine = self.engine
        identity = "I" * self.compiled.nqubits
        if self.compiled.rotation_event_index[rotation] >= 0:
            # A coherent error: the value without it is Tr(rho O).
            (trace,) = engine.operator_pauli_pair_traces(
                density, observable_operator, [(identity, identity)]
            )
            sweep.rotation_removal_values[rotation] = trace.real
        sweep.kept_squared_norm_fractions.append(
            self._carry_observable_backward(observable_operator, (_ROTATION, rotation))
        )
        # With C = R^dag O R, now in observable_operator:
        # d/dangle Tr(rho R^dag O R) = -i/2 Tr(rho [C, G]) = Im Tr(G rho C).
        (trace,) = engine.operator_pauli_pair_traces(
            density,
            observable_operator,
            [(self.compiled.generators[rotation], identity)],
        )
        sweep.rotation_derivatives[rotation] = trace.imag
        sweep.rotation_reached[rotation] = True


class _ObservableSweep:
    """
    What :meth:`_NoiseMPOPasses.sweep` gathers for one observable, per
    rotation, location, fault and coherence of the compiled chain; the
    ``*_reached`` masks mark the ones its cone reaches.
    """

    def __init__(self, mpo_passes, cone):
        compiled = mpo_passes.compiled
        n_rotations = mpo_passes.n_rotations
        n_locations = len(compiled.location_probs)
        n_faults = len(compiled.fault_probs)
        n_coherences = len(compiled.coherence_weights)
        self.cone = cone
        self.mean = 0.0
        self.rotation_derivatives = np.zeros(n_rotations)
        self.rotation_removal_values = np.zeros(n_rotations)
        self.rotation_reached = np.zeros(n_rotations, dtype=bool)
        self.location_removal_values = np.zeros(n_locations)
        self.location_reached = np.zeros(n_locations, dtype=bool)
        self.fault_derivatives = np.zeros(n_faults)
        self.fault_reached = np.zeros(n_faults, dtype=bool)
        self.coherence_derivatives = np.zeros(n_coherences, dtype=complex)
        self.coherence_reached = np.zeros(n_coherences, dtype=bool)
        self.term_values = {}
        self.kept_squared_norm_fractions = []
        self.largest_bond_dimension = 1
        self.operator_fidelity = 1.0

    def record_bond_dimension(self, bond_dimension: int):
        """Keep the largest bond dimension this observable's MPO reached."""
        self.largest_bond_dimension = max(self.largest_bond_dimension, bond_dimension)


def _chain_elements(compiled: CompiledNoise):
    """
    The chain as a list of elements, ``(_LOCATION, location)`` or
    ``(_ROTATION, rotation)``: position ``t``, after ``t`` rotations, holds
    its noise locations in order and then rotation ``t``.

    Returns:
        ``(chain_elements, first_element_of_position)``, the second the index
        in ``chain_elements`` where each position starts, with one more entry
        for the end of the chain.
    """
    n_rotations = len(compiled.generators)
    locations_by_position = {}
    for location, position in enumerate(compiled.location_position):
        locations_by_position.setdefault(int(position), []).append(location)
    chain_elements, first_element_of_position = [], []
    for position in range(n_rotations + 1):
        first_element_of_position.append(len(chain_elements))
        chain_elements += [
            (_LOCATION, location)
            for location in locations_by_position.get(position, [])
        ]
        if position < n_rotations:
            chain_elements.append((_ROTATION, position))
    first_element_of_position.append(len(chain_elements))
    return chain_elements, first_element_of_position


def _rotation_terms(generator: str, angle: float) -> list[tuple]:
    """
    The conjugation ``O -> R^dag O R`` by ``R = exp(-i angle/2 G)`` as
    ``(weight, L, R)`` terms of ``O -> sum w L O R``: with
    ``c = cos(angle/2)`` and ``s = sin(angle/2)``,

    ``R^dag O R = c^2 O + s^2 G O G + i c s G O - i c s O G``.
    """
    identity = "I" * len(generator)
    cos_half_angle, sin_half_angle = math.cos(angle / 2), math.sin(angle / 2)
    return [
        (cos_half_angle**2, identity, identity),
        (sin_half_angle**2, generator, generator),
        (1j * cos_half_angle * sin_half_angle, generator, identity),
        (-1j * cos_half_angle * sin_half_angle, identity, generator),
    ]


def _heisenberg_channel_terms(compiled: CompiledNoise) -> list[list[_ChannelTerm]]:
    """
    The Heisenberg channel of each location as terms of ``O -> sum w L O R``:
    the no-fault identity first, then each fault ``P O P`` and each coherence
    ``chi B O A`` with its conjugate ``chi* A O B``.
    """
    identity = "I" * compiled.nqubits
    channels = [
        [_ChannelTerm(1.0 - location_probability, identity, identity, _IDENTITY, -1)]
        for location_probability in compiled.location_probs
    ]
    for fault_index, (pauli, probability, location) in enumerate(
        zip(compiled.fault_paulis, compiled.fault_probs, compiled.fault_location)
    ):
        channels[location].append(
            _ChannelTerm(probability, pauli, pauli, _FAULT, fault_index)
        )
    for coherence_index, (ket, bra, weight, location) in enumerate(
        zip(
            compiled.coherence_ket,
            compiled.coherence_bra,
            compiled.coherence_weights,
            compiled.coherence_location,
        )
    ):
        channels[location].append(
            _ChannelTerm(weight, bra, ket, _COHERENCE, coherence_index)
        )
        channels[location].append(
            _ChannelTerm(np.conj(weight), ket, bra, _CONJUGATE, coherence_index)
        )
    return channels
