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
value with respect to every rotation angle, and its change when any single
noise location is removed, from one pass each way (:func:`noise_budget`).

Every fault order is included at once, with no sampling and no
quasi-probability: the only approximation is the truncation of the two
MPOs, whose kept fraction of squared norm is recorded at every step. Noise
damps their entanglement, so the stronger the noise, the smaller the bond
they need.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mpstab.engines.tensor_networks._core import kernels
from mpstab.hamiltonians import Observable, pauli_terms
from mpstab.models.noise.compile import CompiledNoise
from mpstab.models.noise.mc_noise_estimator import NoisyExpectation, _strata


def heisenberg_expectation(
    compiled: CompiledNoise,
    observable: Observable,
    operator_bond: int | None = None,
    light_cone: bool = True,
    split: float = 0.0,
) -> NoisyExpectation:
    """
    Expectation value of ``observable`` on the noisy circuit, from MPOs
    carrying every rotation and every noise channel.

    Args:
        compiled: the noisy circuit, from :func:`~mpstab.models.noise.compile_noise`.
        observable: a Pauli string or any other format
            :func:`~mpstab.hamiltonians.pauli_terms` accepts.
        operator_bond: bond cap of the two MPOs; ``None`` uses the
            surrogate's ``max_bond_dimension``.
        light_cone: restrict the circuit to the observable's causal cone
            first (:meth:`~mpstab.models.noise.CompiledNoise.restricted_to`),
            which is exact.
        split: fraction of the rotation chain the density matrix covers
            forward before it meets the observable, which covers the rest
            backward. ``0`` is the Heisenberg picture alone, ``1`` the
            Schrödinger picture alone. Splitting pays off when the bond
            dimension of either grows with the depth it covers.

    Returns:
        A :class:`~mpstab.models.noise.NoisyExpectation` with ``stderr``
        zero and nothing sampled. ``operator_bond`` is the largest bond of
        either MPO and ``operator_fidelity`` the product of the squared-norm
        fractions their truncations kept.

    Raises:
        NotImplementedError: if the tensor-network engine has no site view.

    Example::

        from qibo import Circuit, gates
        from mpstab import HSMPO
        from mpstab.models.noise.compile import compile_noise
        from mpstab.models.noise.events import PauliChannel
        from mpstab.models.noise.heisenberg import heisenberg_expectation

        circuit = Circuit(2)
        circuit.add(gates.RY(0, theta=0.4))
        circuit.add(gates.CNOT(0, 1))
        events = [
            PauliChannel(after_gate=g, qubits=(0, 1), probs={"XX": 0.02, "ZI": 0.01})
            for g in range(2)
        ]
        compiled = compile_noise(HSMPO(circuit), events)
        print(heisenberg_expectation(compiled, "ZZ").mean)
        print(heisenberg_expectation(compiled, "ZZ", split=0.5).mean)  # the same
    """
    passes = _Passes(compiled, observable, operator_bond, light_cone)
    meet = int(round(np.clip(split, 0.0, 1.0) * passes.n_rotations))
    operator = passes.backward(meet)
    if meet == 0:
        state, _ = passes.engine.site_arrays(passes.hsmpo.initial_mps())
        value = kernels.operator_expectation(state, operator, passes.linalg)
    else:
        density = passes.forward(meet)
        value = kernels.operator_trace_product(density, operator, passes.linalg)
    return NoisyExpectation(
        mean=float(np.real(value)),
        stderr=0.0,
        n_patterns=0,
        fidelities=np.zeros(0),
        stratum_weights=_strata(passes.compiled)[-1],
        n_samples=0,
        operator_bond=passes.largest,
        operator_fidelity=float(np.prod(passes.kept)),
    )


@dataclass
class NoiseBudget:
    """
    Result of :func:`noise_budget`.

    Attributes:
        mean: the noisy expectation value.
        location_event: for each noise location in the light cone, the index
            of its event in the list given to
            :func:`~mpstab.models.noise.compile_noise`.
        location_gain: for each of those locations, the value without it
            minus the value with it: how much that one error moves the
            result. Locations outside the light cone move it by exactly zero.
        rotation_source: for each rotation in the light cone, the index of
            its gate in ``ansatz.circuit.queue``, or ``-1 - e`` for the
            coherent-rotation event ``e``.
        rotation_gradient: derivative of ``mean`` with respect to the angle
            of each of those gates, as the gate defines it.
        rotation_gain: for each rotation, the value without it minus the
            value with it; for a coherent error, its share of the error.
        operator_bond: largest bond dimension of either MPO.
        operator_fidelity: product of the squared-norm fractions kept by
            their truncations.
    """

    mean: float
    location_event: np.ndarray
    location_gain: np.ndarray
    rotation_source: np.ndarray
    rotation_gradient: np.ndarray
    rotation_gain: np.ndarray
    operator_bond: int
    operator_fidelity: float


def noise_budget(
    compiled: CompiledNoise,
    observable: Observable,
    operator_bond: int | None = None,
    light_cone: bool = True,
) -> NoiseBudget:
    """
    The noisy value, how much each noise location moves it, and its
    derivative with respect to every rotation angle, from one forward pass of
    the density matrix and one backward pass of the observable.

    With ``rho_t`` the forward MPO just before an element of the chain and
    ``O_t`` the backward one just after it, the value is ``Tr(rho_t E(O_t))``
    for that element ``E``, and every quantity follows from that pair alone:

    - removing a noise location gives ``Tr(rho_t O_t)``, exactly;
    - for a rotation ``R = exp(-i angle/2 G)``, with ``C = R^dag O_t R``,
      the derivative is ``-i/2 Tr(rho_t [C, G])`` and removing it gives
      ``Tr(rho_t O_t)``.

    So this costs about two :func:`heisenberg_expectation` calls plus one
    MPO contraction per location and two per rotation, instead of one
    simulation per location and per angle.

    Args:
        compiled: the noisy circuit, from :func:`~mpstab.models.noise.compile_noise`.
        observable: a Pauli string or any other format
            :func:`~mpstab.hamiltonians.pauli_terms` accepts.
        operator_bond: bond cap of the two MPOs; ``None`` uses the
            surrogate's ``max_bond_dimension``.
        light_cone: restrict the circuit to the observable's causal cone
            first; locations and rotations outside it have zero gain and
            gradient.

    Returns:
        The :class:`NoiseBudget`.

    Example::

        from qibo import Circuit, gates
        from mpstab import HSMPO
        from mpstab.models.noise.compile import compile_noise
        from mpstab.models.noise.events import PauliChannel
        from mpstab.models.noise.heisenberg import noise_budget

        circuit = Circuit(2)
        circuit.add(gates.RY(0, theta=0.4))
        circuit.add(gates.CNOT(0, 1))
        events = [
            PauliChannel(after_gate=0, qubits=(0,), probs={"X": 0.05}),
            PauliChannel(after_gate=1, qubits=(1,), probs={"Z": 0.01}),
        ]
        budget = noise_budget(compile_noise(HSMPO(circuit), events), "ZZ")
        print(budget.location_event, budget.location_gain)
        print(budget.rotation_source, budget.rotation_gradient)
    """
    passes = _Passes(compiled, observable, operator_bond, light_cone)
    forward, backward = {}, {}
    passes.forward(passes.n_rotations + 1, forward)
    operator = passes.backward(0, backward)
    state, _ = passes.engine.site_arrays(passes.hsmpo.initial_mps())
    mean = float(np.real(kernels.operator_expectation(state, operator, passes.linalg)))

    def trace(a, b):
        return complex(kernels.operator_trace_product(a, b, passes.linalg))

    compiled = passes.compiled
    location_gain = np.array(
        [
            trace(forward["location", l], backward["location", l]).real - mean
            for l in range(len(compiled.location_probs))
        ]
    )
    rotation_gradient = np.zeros(passes.n_rotations)
    rotation_gain = np.zeros(passes.n_rotations)
    for j, generator in enumerate(compiled.generators):
        density = forward["rotation", j]
        conjugated = backward["conjugated", j]
        rotation_gain[j] = trace(density, backward["rotation", j]).real - mean
        # -i/2 Tr(rho [C, G]) = -i/2 (Tr(G rho C) - Tr(rho G C)).
        commutator = trace(
            kernels.multiply_pauli(density, generator, True, passes.linalg),
            conjugated,
        ) - trace(
            kernels.multiply_pauli(density, generator, False, passes.linalg),
            conjugated,
        )
        rotation_gradient[j] = (-0.5j * commutator).real
    return NoiseBudget(
        mean=mean,
        location_event=compiled.location_event,
        location_gain=location_gain,
        rotation_source=compiled.rotation_source,
        rotation_gradient=rotation_gradient * compiled.rotation_sign,
        rotation_gain=rotation_gain,
        operator_bond=passes.largest,
        operator_fidelity=float(np.prod(passes.kept)),
    )


class _Passes:
    """
    The forward and backward MPO passes along one compiled circuit.

    Position ``t`` of the chain is after ``t`` rotations; the locations at a
    position act in order, before the next rotation. Both passes record, if
    asked, the MPO they hold around every element they cross, keyed by
    ``("location", l)``, ``("rotation", j)`` and, backward only,
    ``("conjugated", j)``: the density matrix just before the element, the
    observable just after it, and the observable once conjugated by
    rotation ``j``. A record is a shallow copy of the site list, since the
    kernels replace site arrays rather than write into them.
    """

    def __init__(self, compiled, observable, operator_bond, light_cone):
        self.hsmpo = compiled.hsmpo
        self.engine = self.hsmpo.tn_engine
        if not self.engine.has_site_view:
            raise NotImplementedError(
                f"{type(self.engine).__name__} has no site view, which the MPO "
                "passes need."
            )
        self.linalg = self.engine.linalg
        self.cutoff = self.engine.truncation_cutoff
        self.bond = (
            self.hsmpo.max_bond_dimension if operator_bond is None else operator_bond
        )
        n = compiled.nqubits
        constant, terms = pauli_terms(observable, n)
        dressed = compiled.dress_observables(terms)
        if light_cone:
            compiled = compiled.restricted_to([pauli for pauli, _ in dressed])
        self.compiled = compiled
        self.observable = (
            [pauli for pauli, _ in dressed] + ["I" * n],
            [c * sign for c, (_, sign) in zip(terms.values(), dressed)] + [constant],
        )
        self.n_rotations = len(compiled.generators)
        self.channels = _channel_terms(compiled)
        self.by_position = {}
        for location, position in enumerate(compiled.location_position):
            self.by_position.setdefault(int(position), []).append(location)
        self.kept, self.largest = [], 1

    def _track(self, sites):
        self.largest = max(self.largest, _largest_bond(sites))

    def forward(self, stop: int, record: dict | None = None) -> list:
        """
        The density matrix after positions ``0 .. stop - 1``: their
        locations and rotations, so position ``stop`` itself is not reached.
        ``stop = n_rotations + 1`` runs the whole chain.
        """
        state, center = self.engine.site_arrays(self.hsmpo.initial_mps())
        density = kernels.density_sites(state, self.linalg)
        for t in range(stop):
            for location in self.by_position.get(t, []):
                if record is not None:
                    record["location", location] = list(density)
                # Schrödinger picture: the terms with their two sides swapped.
                terms = [(w, b, a) for w, a, b in self.channels[location]]
                center = kernels.operator_channel(
                    density,
                    center,
                    terms,
                    self.bond,
                    self.cutoff,
                    self.linalg,
                    self.kept,
                )
                self._track(density)
            if t < self.n_rotations:
                if record is not None:
                    record["rotation", t] = list(density)
                # R rho R^dag is the conjugation by the opposite angle.
                center = kernels.operator_conjugation(
                    density,
                    center,
                    self.compiled.generators[t],
                    -float(self.compiled.angles[t]),
                    self.bond,
                    self.cutoff,
                    self.linalg,
                    self.kept,
                )
                self._track(density)
        return density

    def backward(self, stop: int, record: dict | None = None) -> list:
        """
        The observable after the locations at positions ``stop`` onwards and
        the rotations ``stop`` onwards, in the Heisenberg picture.
        """
        operator, center = kernels.pauli_sum_operator(
            *self.observable, self.bond, self.cutoff, self.linalg
        )
        self._track(operator)
        for t in range(self.n_rotations, stop - 1, -1):
            # The last location at a position acts first on the observable.
            for location in reversed(self.by_position.get(t, [])):
                if record is not None:
                    record["location", location] = list(operator)
                center = kernels.operator_channel(
                    operator,
                    center,
                    self.channels[location],
                    self.bond,
                    self.cutoff,
                    self.linalg,
                    self.kept,
                )
                self._track(operator)
            if t > stop:
                j = t - 1
                if record is not None:
                    record["rotation", j] = list(operator)
                center = kernels.operator_conjugation(
                    operator,
                    center,
                    self.compiled.generators[j],
                    float(self.compiled.angles[j]),
                    self.bond,
                    self.cutoff,
                    self.linalg,
                    self.kept,
                )
                self._track(operator)
                if record is not None:
                    record["conjugated", j] = list(operator)
        return operator


def _channel_terms(compiled: CompiledNoise) -> list[list]:
    """
    The Heisenberg channel of each location as ``(weight, L, R)`` terms of
    ``O -> sum w L O R``: the no-fault identity, each fault ``P O P`` and
    each coherence ``chi B O A`` with its conjugate ``chi* A O B``.
    """
    identity = "I" * compiled.nqubits
    channels = [[(1.0 - p, identity, identity)] for p in compiled.location_probs]
    for pauli, prob, location in zip(
        compiled.fault_paulis, compiled.fault_probs, compiled.fault_location
    ):
        channels[location].append((prob, pauli, pauli))
    for ket, bra, weight, location in zip(
        compiled.coherence_ket,
        compiled.coherence_bra,
        compiled.coherence_weights,
        compiled.coherence_location,
    ):
        channels[location].append((weight, bra, ket))
        channels[location].append((np.conj(weight), ket, bra))
    return channels


def _largest_bond(operator) -> int:
    return max((site.shape[2] for site in operator[:-1]), default=1)
