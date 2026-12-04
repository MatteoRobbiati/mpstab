"""Noisy expectation values by evolving the observable backward as an MPO.

The dressed observable ``O`` is built as an MPO and carried from the end of
the rotation chain to its start: a rotation conjugates it, ``O <- R^dag O R``,
and a noise location applies its channel in the Heisenberg picture,

- ``O <- q O + sum_P p_P P' O P'`` for the faults of a Pauli channel;
- ``O <- sum_{A, B} chi[A, B] B' O A'`` for a general one, its coherences
  included (:class:`~mpstab.models.noise.events.KrausChannel`), which is the
  adjoint of ``rho -> sum chi[A, B] A' rho B'``.

The noisy value is then ``<0|O|0>`` on the initial state. Every order of
faults is included at once, with no sampling and no quasi-probability: the
only approximation is the truncation of the operator, whose kept fraction of
squared norm is recorded at every step. Noise damps the operator's
entanglement, so the stronger the noise, the smaller the bond it needs.
"""

from __future__ import annotations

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
) -> NoisyExpectation:
    """
    Expectation value of ``observable`` on the noisy circuit, from one
    backward pass of the observable with every noise channel applied.

    Args:
        compiled: the noisy circuit, from :func:`~mpstab.models.noise.compile_noise`.
        observable: a Pauli string or any other format
            :func:`~mpstab.hamiltonians.pauli_terms` accepts.
        operator_bond: bond cap of the operator; ``None`` uses the
            surrogate's ``max_bond_dimension``.
        light_cone: restrict the circuit to the observable's causal cone
            first (:meth:`~mpstab.models.noise.CompiledNoise.restricted_to`),
            which is exact.

    Returns:
        A :class:`~mpstab.models.noise.NoisyExpectation` with ``stderr``
        zero, nothing sampled, and the operator's largest bond and kept
        fraction of squared norm in ``operator_bond`` and
        ``operator_fidelity``.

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
    """
    hsmpo = compiled.hsmpo
    engine = hsmpo.tn_engine
    if not engine.has_site_view:
        raise NotImplementedError(
            f"{type(engine).__name__} has no site view, which the backward "
            "pass of the observable needs."
        )
    linalg, cutoff = engine.linalg, engine.truncation_cutoff
    if operator_bond is None:
        operator_bond = hsmpo.max_bond_dimension
    n = compiled.nqubits

    constant, terms = pauli_terms(observable, n)
    dressed = compiled.dress_observables(terms)
    if light_cone:
        compiled = compiled.restricted_to([pauli for pauli, _ in dressed])
    weights = [
        coefficient * sign for coefficient, (_, sign) in zip(terms.values(), dressed)
    ]
    operator, center = kernels.pauli_sum_operator(
        [pauli for pauli, _ in dressed] + ["I" * n],
        weights + [constant],
        operator_bond,
        cutoff,
        linalg,
    )
    kept = []
    largest = _largest_bond(operator)

    channels = _channel_terms(compiled)
    by_position = {}
    for location, position in enumerate(compiled.location_position):
        by_position.setdefault(int(position), []).append(location)
    for t in range(len(compiled.generators), -1, -1):
        # Heisenberg picture: the last channel at a position acts first.
        for location in reversed(by_position.get(t, [])):
            center = kernels.operator_channel(
                operator,
                center,
                channels[location],
                operator_bond,
                cutoff,
                linalg,
                kept,
            )
            largest = max(largest, _largest_bond(operator))
        if t > 0:
            center = kernels.operator_conjugation(
                operator,
                center,
                compiled.generators[t - 1],
                float(compiled.angles[t - 1]),
                operator_bond,
                cutoff,
                linalg,
                kept,
            )
            largest = max(largest, _largest_bond(operator))

    state, _ = engine.site_arrays(hsmpo.initial_mps())
    value = kernels.operator_expectation(state, operator, linalg)
    return NoisyExpectation(
        mean=float(np.real(value)),
        stderr=0.0,
        n_patterns=0,
        fidelities=np.zeros(0),
        stratum_weights=_strata(compiled)[-1],
        n_samples=0,
        operator_bond=int(largest),
        operator_fidelity=float(np.prod(kept)),
    )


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
