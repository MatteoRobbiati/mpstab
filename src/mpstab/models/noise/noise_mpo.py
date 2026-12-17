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
from dataclasses import dataclass

import numpy as np

from mpstab.hamiltonians import Observable, pauli_terms
from mpstab.models.noise.compile import CompiledNoise
from mpstab.models.noise.mc_noise_estimator import NoisyExpectation, _strata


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
    """

    split: float = 0.0


def noise_mpo_expectation(
    compiled: CompiledNoise,
    observable: Observable,
    split: float = 0.0,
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

    Returns:
        A :class:`~mpstab.models.noise.NoisyExpectation` with ``stderr``
        zero and nothing sampled. ``operator_bond`` is the largest bond of
        either MPO and ``operator_fidelity`` the product of the squared-norm
        fractions their truncations kept; ``truncation_error``, the sum of
        the absolute coefficients times ``sqrt(1 - operator_fidelity)``,
        estimates the bias the truncation leaves in the value.

    Raises:
        NotImplementedError: if the tensor-network engine cannot build density
            matrices
            (:meth:`~mpstab.engines.TensorNetworkEngine.density_operator`).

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
    passes = _Passes(compiled, [observable])
    meet = int(round(np.clip(split, 0.0, 1.0) * passes.n_rotations))
    operator = passes.backward(meet)
    density = passes.forward(meet)
    value = passes.engine.operator_trace_product(density, operator)
    fidelity = float(np.prod(passes.kept_squared_norm_fractions))
    _, terms = pauli_terms(observable, compiled.nqubits)
    scale = sum(abs(c) for c in terms.values())
    return NoisyExpectation(
        mean=float(np.real(value)),
        stderr=0.0,
        n_patterns=0,
        fidelities=np.zeros(0),
        stratum_weights=_strata(passes.compiled)[-1],
        n_samples=0,
        operator_bond=passes.largest_bond_dimension,
        operator_fidelity=fidelity,
        truncation_error=scale * math.sqrt(max(1.0 - fidelity, 0.0)),
    )


@dataclass
class NoiseGradient:
    """
    Result of :func:`noise_gradient` for one observable.

    Attributes:
        mean: the noisy expectation value.
        gates: derivative of ``mean`` with respect to the angle of each magic
            gate, as the gate defines it, keyed by the gate's index in
            ``ansatz.circuit.queue``.
        events: derivative of ``mean`` with respect to the parameters of each
            noise event, keyed by the event's index in the list given to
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
        removals: the change of ``mean`` when each noise event is removed, the
            value without it minus the value with it, keyed as :attr:`events`:
            how much that one error moves the result. It is exact, not a
            first-order estimate. Events that cannot reach the observable are
            left out, since removing them changes nothing.
        coefficients: with ``coefficients=True``, the derivative with respect
            to each coefficient of the observable, keyed by its Pauli term:
            the noisy value of that term.
        operator_bond: largest bond dimension of the density matrix and of
            this observable's MPO.
        operator_fidelity: product of the squared-norm fractions their
            truncations kept.
    """

    mean: float
    gates: dict[int, float]
    events: dict[int, float | dict]
    removals: dict[int, float]
    coefficients: dict[str, float]
    operator_bond: int
    operator_fidelity: float

    def derivative(
        self, events: dict | None = None, gates: dict | None = None
    ) -> float:
        """
        The change of :attr:`mean` along a change of the parameters, to first
        order.

        Args:
            events: the change of each event's parameters, keyed and shaped
                as :attr:`events`: a float for an angle, ``{P: d probs[P]}``
                for a Pauli channel, ``{A: d chi[A, A], (A, B): d chi[A, B]}``
                for a Kraus channel.
            gates: the change of each gate angle, keyed as :attr:`gates`.

        Returns:
            The sum of each derivative times its change, ``Re(conj(g) d)``
            for a complex entry ``g`` of ``chi``.

        Example:
            The derivative with respect to the rate of an amplitude damping,
            from the change of its process matrix::

                import numpy as np
                from qibo import Circuit, gates
                from mpstab import HSMPO
                from mpstab.models.noise.compile import compile_noise
                from mpstab.models.noise.events import KrausChannel
                from mpstab.models.noise.noise_mpo import noise_gradient

                def damping(gamma):
                    kraus = (
                        np.array([[1, 0], [0, np.sqrt(1 - gamma)]]),
                        np.array([[0, np.sqrt(gamma)], [0, 0]]),
                    )
                    return KrausChannel(after_gate=0, qubits=(0,), kraus=kraus)

                circuit = Circuit(1)
                circuit.add(gates.RY(0, theta=0.4))
                gamma, step = 0.05, 1e-6
                compiled = compile_noise(HSMPO(circuit), [damping(gamma)])
                (gradient,) = noise_gradient(compiled=compiled, observables=["Z"])
                plus, minus = damping(gamma + step).chi, damping(gamma - step).chi
                change = {
                    (a if a == b else (a, b)): (plus[a, b] - minus[a, b]) / (2 * step)
                    for a, b in plus
                    if a < b or a == b != "I"
                }
                print(gradient.derivative(events={0: change}))
        """
        total = 0.0
        for gate, change in (gates or {}).items():
            total += self.gates.get(gate, 0.0) * change
        for event, change in (events or {}).items():
            derivative = self.events.get(event)
            if derivative is None:
                continue
            if isinstance(change, dict):
                for key, delta in change.items():
                    total += float(np.real(np.conj(derivative.get(key, 0.0)) * delta))
            else:
                total += derivative * change
        return total


def noise_gradient(
    compiled: CompiledNoise,
    observables: Sequence[Observable],
    coefficients: bool = False,
    segment: int | None = None,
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

    Memory: the density matrix is stored only every ``segment`` elements of
    the chain and recomputed from there, one segment at a time, as the
    observables pass back through it. That holds about ``E / segment +
    segment`` density MPOs for ``E`` elements, plus one MPO per observable,
    for the price of a second forward pass. The default, ``segment`` close to
    ``sqrt(E)``, keeps the fewest; ``segment >= E`` stores every density
    matrix and needs no second pass.

    Args:
        compiled: the noisy circuit, from :func:`~mpstab.models.noise.compile_noise`.
        observables: the observables, each a Pauli string or any other format
            :func:`~mpstab.hamiltonians.pauli_terms` accepts; a single one
            still goes in a list.
        coefficients: also return the noisy value of each Pauli term of each
            observable (:attr:`NoiseGradient.coefficients`).
        segment: elements of the chain between stored density matrices;
            ``None`` for about ``sqrt(E)``.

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
        print(zz.mean, zz.gates, zz.events, zz.removals)
    """
    passes = _Passes(compiled, list(observables))
    results = passes.sweep(segment=segment, coefficients=coefficients)
    return [_noise_gradient(passes, result) for result in results]


def _noise_gradient(passes, result) -> NoiseGradient:
    """Gather one observable's derivatives and removals by gate and by event."""
    compiled = passes.compiled
    gates, events, removals = {}, {}, {}
    for j in np.flatnonzero(result.seen_rotation):
        source = int(compiled.rotation_source[j])
        derivative = float(result.rotation[j] * compiled.rotation_sign[j])
        if source >= 0:
            gates[source] = gates.get(source, 0.0) + derivative
        else:
            events[-1 - source] = events.get(-1 - source, 0.0) + derivative
            removals[-1 - source] = result.rotation_removal[j] - result.mean
    for l in np.flatnonzero(result.seen_location):
        removals[int(compiled.location_event[l])] = (
            result.location_removal[l] - result.mean
        )
    for f in np.flatnonzero(result.seen_fault):
        event = int(compiled.location_event[compiled.fault_location[f]])
        events.setdefault(event, {})[compiled.fault_labels[f]] = float(result.fault[f])
    for c in np.flatnonzero(result.seen_coherence):
        event = int(compiled.location_event[compiled.coherence_location[c]])
        events.setdefault(event, {})[tuple(compiled.coherence_labels[c])] = complex(
            result.coherence[c]
        )
    return NoiseGradient(
        mean=result.mean,
        gates=gates,
        events=events,
        removals=removals,
        coefficients=result.coefficients,
        operator_bond=max(passes.largest_bond_dimension, result.largest_bond_dimension),
        operator_fidelity=result.fidelity,
    )


# Kinds of chain elements, and of the terms of a channel.
_LOCATION, _ROTATION = 0, 1
_IDENTITY, _FAULT, _COHERENCE, _CONJUGATE = 0, 1, 2, 3


class _Passes:
    """
    The forward and backward MPO passes along one compiled circuit.

    The chain is a list of elements, ``(_LOCATION, location)`` or
    ``(_ROTATION, rotation)``: position ``t``, after ``t`` rotations, holds its
    noise locations in order and then rotation ``t``. The density matrix
    crosses it forward from the initial state, each observable backward from
    the end. Every operation on the two goes through the tensor-network
    engine (:meth:`~mpstab.engines.TensorNetworkEngine.density_operator`,
    :meth:`~mpstab.engines.TensorNetworkEngine.apply_pauli_superoperator`,
    ...), on the operators it hands back.
    """

    def __init__(self, compiled, observables):
        self.hsmpo = compiled.hsmpo
        self.engine = self.hsmpo.tn_engine
        self.max_bond_dimension = self.hsmpo.max_bond_dimension
        n_qubits = compiled.nqubits
        parsed = []
        for observable in observables:
            constant, terms = pauli_terms(observable, n_qubits)
            parsed.append((constant, terms, compiled.dress_observables(list(terms))))
        compiled = compiled.restricted_to(
            [pauli for _, _, dressed in parsed for pauli, _ in dressed]
        )
        self.compiled = compiled
        # Each observable as (dressed Pauli strings, coefficients), with the
        # identity string carrying its constant.
        self.observables = [
            (
                [pauli for pauli, _ in dressed] + ["I" * n_qubits],
                [
                    coefficient * sign
                    for coefficient, (_, sign) in zip(terms.values(), dressed)
                ]
                + [constant],
            )
            for constant, terms, dressed in parsed
        ]
        self.terms = [
            [(label, pauli, sign) for label, (pauli, sign) in zip(terms, dressed)]
            for _, terms, dressed in parsed
        ]
        self.n_rotations = len(compiled.generators)
        self.channels = _channel_terms(compiled)
        locations_by_position = {}
        for location, position in enumerate(compiled.location_position):
            locations_by_position.setdefault(int(position), []).append(location)
        # first_element_of_position[t]: index in ``elements`` where position
        # ``t`` starts; one more entry marks the end of the chain.
        self.elements, self.first_element_of_position = [], []
        for position in range(self.n_rotations + 1):
            self.first_element_of_position.append(len(self.elements))
            self.elements += [
                (_LOCATION, location)
                for location in locations_by_position.get(position, [])
            ]
            if position < self.n_rotations:
                self.elements.append((_ROTATION, position))
        self.first_element_of_position.append(len(self.elements))
        # Each observable's own cone inside the shared one, when they differ.
        self.cones = [None] * len(parsed)
        if len(parsed) > 1:
            self.cones = [
                self._cone([pauli for pauli, _ in dressed]) for _, _, dressed in parsed
            ]
        self.kept_squared_norm_fractions = []
        self.largest_bond_dimension = 1

    def _cone(self, dressed):
        """Which elements, faults and coherences can reach ``dressed``."""
        compiled = self.compiled
        kept_rotations, relevant, coherent = compiled._causal_cone(dressed)
        rotations = np.zeros(self.n_rotations, dtype=bool)
        rotations[kept_rotations] = True
        locations = np.zeros(len(self.channels), dtype=bool)
        locations[compiled.fault_location[relevant]] = True
        locations[compiled.coherence_location[coherent]] = True
        active = np.array(
            [
                rotations[index] if kind == _ROTATION else locations[index]
                for kind, index in self.elements
            ],
            dtype=bool,
        )
        return active, relevant, coherent

    def _track(self, operator):
        """Record the largest bond dimension the passes have reached."""
        self.largest_bond_dimension = max(
            self.largest_bond_dimension, self.engine.operator_bond_dimension(operator)
        )

    def _forward(self, density, element) -> float:
        """
        Carry the density matrix across one element, in place.

        Returns:
            The fraction of its squared norm the truncation kept.
        """
        kind, index = element
        if kind == _LOCATION:
            # Schrödinger picture: the terms with their two sides swapped.
            terms = [
                (weight, right, left)
                for weight, left, right, _, _ in self.channels[index]
            ]
        else:
            # R rho R^dag is the conjugation by the opposite angle.
            terms = _rotation_terms(
                self.compiled.generators[index], -float(self.compiled.angles[index])
            )
        return self.engine.apply_pauli_superoperator(
            density, terms, self.max_bond_dimension
        )

    def _backward(self, operator, element, channel_terms) -> float:
        """
        Carry an observable back across one element, in place: the channel
        ``channel_terms`` of a location, or the rotation of a rotation.

        Returns:
            The fraction of its squared norm the truncation kept.
        """
        kind, index = element
        if kind == _LOCATION:
            terms = [
                (weight, left, right) for weight, left, right, _, _ in channel_terms
            ]
        else:
            terms = _rotation_terms(
                self.compiled.generators[index], float(self.compiled.angles[index])
            )
        return self.engine.apply_pauli_superoperator(
            operator, terms, self.max_bond_dimension
        )

    def _channel(self, location, cone):
        """
        The Heisenberg terms of a location that reach one observable: the
        faults and coherences outside its cone leave it unchanged, so they
        join the no-fault term.
        """
        terms = self.channels[location]
        if cone is None:
            return terms
        _, relevant, coherent = cone
        reaching = [
            term
            for term in terms[1:]
            if (term[3] == _FAULT and relevant[term[4]])
            or (term[3] != _FAULT and coherent[term[4]])
        ]
        fault_probability = sum(term[0] for term in reaching if term[3] == _FAULT)
        return [(1.0 - fault_probability,) + terms[0][1:]] + reaching

    def forward(self, stop: int):
        """
        The density matrix after positions ``0 .. stop - 1``: their
        locations and rotations, so position ``stop`` itself is not reached.
        ``stop = n_rotations + 1`` runs the whole chain.
        """
        density = self.engine.density_operator(self.hsmpo.initial_mps())
        for element in self.elements[: self.first_element_of_position[stop]]:
            self.kept_squared_norm_fractions.append(self._forward(density, element))
            self._track(density)
        return density

    def backward(self, stop: int):
        """
        The first observable after the locations at positions ``stop``
        onwards and the rotations ``stop`` onwards, in the Heisenberg picture.
        """
        operator = self.engine.pauli_sum_operator(
            *self.observables[0], self.max_bond_dimension
        )
        self._track(operator)
        for element in reversed(self.elements[self.first_element_of_position[stop] :]):
            kind, index = element
            channel_terms = self.channels[index] if kind == _LOCATION else None
            self.kept_squared_norm_fractions.append(
                self._backward(operator, element, channel_terms)
            )
            self._track(operator)
        return operator

    def sweep(self, segment=None, coefficients=False) -> list:
        """
        The density matrix forward, checkpointed every ``segment`` elements,
        then every observable backward, recomputing the density matrices of
        one segment at a time to meet them: one :class:`_Sweep` each.
        """
        engine = self.engine
        elements = self.elements
        n_elements = len(elements)
        if segment is None:
            segment = math.isqrt(max(n_elements - 1, 0)) + 1
        segment = max(1, int(segment))
        segment_starts = list(range(0, n_elements, segment))
        last_segment_start = segment_starts[-1] if segment_starts else 0

        # Forward: keep a checkpoint at the start of every segment, and every
        # density matrix of the last one, which the backward pass meets first.
        density = engine.density_operator(self.hsmpo.initial_mps())
        checkpoints, stored = {}, []
        for element_index, element in enumerate(elements):
            if element_index >= last_segment_start:
                stored.append(engine.copy_operator(density))
            elif element_index % segment == 0:
                checkpoints[element_index] = engine.copy_operator(density)
            if element_index < n_elements - 1 or coefficients:
                self.kept_squared_norm_fractions.append(self._forward(density, element))
                self._track(density)

        results = [_Sweep(self, cone) for cone in self.cones]
        if coefficients:
            # The final density matrix gives each Pauli term's noisy value.
            for result, terms in zip(results, self.terms):
                for label, pauli, sign in terms:
                    term_operator = engine.pauli_sum_operator([pauli], [1.0], None)
                    value = engine.operator_trace_product(density, term_operator)
                    result.coefficients[label] = sign * float(np.real(value))
        del density

        # Backward: each observable meets the density matrix just before every
        # element, the segments recomputed from their checkpoints in turn.
        operators = [
            engine.pauli_sum_operator(*observable, self.max_bond_dimension)
            for observable in self.observables
        ]
        for result, operator in zip(results, operators):
            result.largest_bond_dimension = max(
                result.largest_bond_dimension, engine.operator_bond_dimension(operator)
            )
        for segment_start in reversed(segment_starts):
            segment_end = min(segment_start + segment, n_elements)
            if segment_start != last_segment_start:
                density = checkpoints.pop(segment_start)
                stored = []
                for element_index in range(segment_start, segment_end):
                    stored.append(engine.copy_operator(density))
                    if element_index < segment_end - 1:
                        self._forward(density, elements[element_index])
            for element_index in range(segment_end - 1, segment_start - 1, -1):
                density = stored.pop()
                for result, operator in zip(results, operators):
                    self._visit(element_index, density, operator, result)

        initial_density = engine.density_operator(self.hsmpo.initial_mps())
        for result, operator in zip(results, operators):
            result.mean = float(
                np.real(engine.operator_trace_product(initial_density, operator))
            )
            result.fidelity = float(
                np.prod(self.kept_squared_norm_fractions)
                * np.prod(result.kept_squared_norm_fractions)
            )
        return results

    def _visit(self, element_index, density, operator, result):
        """
        One observable, just after element ``element_index``, meets the
        density matrix just before it: record the element's derivatives, and
        the value without it if it is noise, then carry the observable back
        across it.
        """
        cone = result.cone
        if cone is not None and not cone[0][element_index]:
            return
        engine = self.engine
        element = self.elements[element_index]
        kind, index = element
        identity = "I" * self.compiled.nqubits
        if kind == _LOCATION:
            terms = self._channel(index, cone)
            # Tr(rho L O R) = Tr(R rho L O); a coherence's own term is the
            # conjugate of its partner's, so one of the two is enough.
            needed = [term for term in terms if term[3] != _COHERENCE]
            values = engine.operator_pauli_pair_traces(
                density, operator, [(right, left) for _, left, right, _, _ in needed]
            )
            no_fault = values[0]
            result.location_removal[index] = no_fault.real
            result.seen_location[index] = True
            for (_, _, _, term_kind, term_index), value in zip(needed[1:], values[1:]):
                if term_kind == _FAULT:
                    result.fault[term_index] = (value - no_fault).real
                    result.seen_fault[term_index] = True
                else:
                    # w = s chi, value = Tr(rho A' O B'): d/dchi = 2 s value.
                    sign = self.compiled.coherence_signs[term_index]
                    result.coherence[term_index] = 2.0 * sign * value
                    result.seen_coherence[term_index] = True
            result.kept_squared_norm_fractions.append(
                self._backward(operator, element, terms)
            )
        else:
            if self.compiled.rotation_source[index] < 0:
                # A coherent error: the value without it is Tr(rho O).
                (value,) = engine.operator_pauli_pair_traces(
                    density, operator, [(identity, identity)]
                )
                result.rotation_removal[index] = value.real
            result.kept_squared_norm_fractions.append(
                self._backward(operator, element, None)
            )
            # d/dangle Tr(rho R^dag O R) = -i/2 Tr(rho [C, G]) = Im Tr(G rho C).
            (value,) = engine.operator_pauli_pair_traces(
                density, operator, [(self.compiled.generators[index], identity)]
            )
            result.rotation[index] = value.imag
            result.seen_rotation[index] = True
        result.largest_bond_dimension = max(
            result.largest_bond_dimension, engine.operator_bond_dimension(operator)
        )


class _Sweep:
    """What :meth:`_Passes.sweep` gathers for one observable."""

    def __init__(self, passes, cone):
        compiled = passes.compiled
        self.cone = cone
        self.mean = 0.0
        self.rotation = np.zeros(passes.n_rotations)
        self.rotation_removal = np.zeros(passes.n_rotations)
        self.seen_rotation = np.zeros(passes.n_rotations, dtype=bool)
        self.location_removal = np.zeros(len(compiled.location_probs))
        self.seen_location = np.zeros(len(compiled.location_probs), dtype=bool)
        self.fault = np.zeros(len(compiled.fault_probs))
        self.seen_fault = np.zeros(len(compiled.fault_probs), dtype=bool)
        self.coherence = np.zeros(len(compiled.coherence_weights), dtype=complex)
        self.seen_coherence = np.zeros(len(compiled.coherence_weights), dtype=bool)
        self.coefficients = {}
        self.kept_squared_norm_fractions = []
        self.largest_bond_dimension = 1
        self.fidelity = 1.0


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


def _channel_terms(compiled: CompiledNoise) -> list[list]:
    """
    The Heisenberg channel of each location as ``(weight, L, R, kind,
    index)`` terms of ``O -> sum w L O R``: the no-fault identity first, then
    each fault ``P O P`` and each coherence ``chi B O A`` with its conjugate
    ``chi* A O B``, ``index`` pointing at the fault or coherence.
    """
    identity = "I" * compiled.nqubits
    channels = [
        [(1.0 - p, identity, identity, _IDENTITY, -1)] for p in compiled.location_probs
    ]
    for index, (pauli, prob, location) in enumerate(
        zip(compiled.fault_paulis, compiled.fault_probs, compiled.fault_location)
    ):
        channels[location].append((prob, pauli, pauli, _FAULT, index))
    for index, (ket, bra, weight, location) in enumerate(
        zip(
            compiled.coherence_ket,
            compiled.coherence_bra,
            compiled.coherence_weights,
            compiled.coherence_location,
        )
    ):
        channels[location].append((weight, bra, ket, _COHERENCE, index))
        channels[location].append((np.conj(weight), ket, bra, _CONJUGATE, index))
    return channels
