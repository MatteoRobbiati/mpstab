"""
Measurement sampling from an HSMPO state, through the measurement frame of its
Clifford part and a replay of its rotations in the Hadamard-free gauge.

An HSMPO holds the circuit's state as ``|psi> = U |phi>``: ``U`` the Clifford
part and ``|phi> = prod_k exp(-i theta_k/2 P_k) |0>`` an MPS evolved through
the dressed magic rotations. Three steps sample it.

1. The measurement frame (:meth:`~mpstab.engines.StabilizersEngine.measurement_frame`)
   splits ``U = F1 . R``, with ``F1`` mapping basis states to basis states:
   sampling ``|psi>`` is sampling ``R |phi>`` and relabelling each outcome
   ``z`` as ``x = A z + b`` (mod 2).
2. ``R |phi> = prod_k exp(-i theta_k/2 R P_k R^dag) |+_T 0>`` is a replay of
   the conjugated rotations from a product state
   (:meth:`~mpstab.engines.stabilizers._core.frame.MeasurementFrame.replayed`),
   which the tensor-network engine runs in the Hadamard-free gauge
   (:meth:`~mpstab.engines.TensorNetworkEngine.gauged_replay`): after every
   rotation, two-qubit CNOT/CZ/swap gates that map basis states to basis
   states are chosen to keep the bonds small, and they only relabel the
   samples once more.
3. The engine samples the gauged MPS, all shots at once
   (:meth:`~mpstab.engines.TensorNetworkEngine.sample_bitstrings`), and both
   relabellings map the samples back to the circuit's outcomes.

A measurement in another Pauli basis measures other Paulis through ``U``,
which only changes the frame.
"""

import numpy as np
from qibo import Circuit, gates

from mpstab.hamiltonians import Observable, pauli_terms
from mpstab.log import log
from mpstab.qpu.measurement.pauli import group_qwc

#: The one-qubit gates, in order, that take each Pauli's eigenbasis to the
#: computational one, the +1 eigenstate to ``|0>``.
BASIS_CHANGES = {"X": [gates.H], "Y": [gates.SDG, gates.H], "Z": [], "I": []}


def product_state_rotations(initial_state: Circuit) -> list:
    """
    The product state a circuit of one-qubit gates prepares from ``|0>``, as
    Pauli rotations.

    Every one-qubit state is ``exp(-i phi/2 Z) exp(-i theta/2 Y) |0>`` up to a
    phase, with ``cos(theta/2) = |<0|v>|`` and ``phi`` the relative phase of
    its two amplitudes.

    Args:
        initial_state: a circuit of one-qubit gates.

    Returns:
        ``(generator, angle)`` pairs, at most two per qubit the circuit acts
        on, in the order applied.
    """
    nqubits = initial_state.nqubits
    states = {}
    for gate in initial_state.queue:
        (qubit,) = gate.qubits
        vector = states.get(qubit, np.array([1.0, 0.0], dtype=complex))
        states[qubit] = np.asarray(gate.matrix()) @ vector
    rotations = []
    for qubit, vector in sorted(states.items()):
        theta = 2 * np.arccos(np.clip(abs(vector[0]), 0.0, 1.0))
        phi = (
            float(np.angle(vector[1]) - np.angle(vector[0]))
            if abs(vector[1]) > 1e-12
            else 0.0
        )
        for letter, angle in (("Y", theta), ("Z", phi)):
            if abs(angle) > 1e-12:
                rotations.append(
                    ("I" * qubit + letter + "I" * (nqubits - qubit - 1), angle)
                )
    return rotations


def sample_in_basis(hsmpo, setting: str, nshots: int, rng) -> tuple:
    """
    ``nshots`` measurements of the HSMPO's state, each qubit in the basis of
    its letter in ``setting`` (``Z`` for ``I``).

    The measured state ``R |phi>`` of the frame is replayed from the product
    state ``R |0>`` in the Hadamard-free gauge, so the MPS the circuit's
    rotations built is never touched. A state that is no longer the circuit's
    (an HSMPO after a ground-state search) has no rotations to replay: ``R``
    is applied to its MPS instead, as Pauli rotations, in the same gauge.

    Args:
        hsmpo: an :class:`~mpstab.HSMPO`.
        setting: one Pauli letter per qubit.
        nshots: number of shots.
        rng: a numpy ``Generator``.

    Returns:
        ``(outcomes, fidelity)``: an ``(nshots, n)`` array of 0/1 outcomes, 0
        for the +1 eigenvalue, and the squared norm of the sampled MPS, lower
        than 1 by the weight truncation discarded.
    """
    engine = hsmpo.tn_engine
    frame = hsmpo.stab_engine.measurement_frame(hsmpo.clifford_circuit, setting)
    if hsmpo.__dict__.get("_state_replaced"):
        state = engine.copy_state(hsmpo.original_circuit_mps)
        norm = float(np.real(engine.squared_norm(state)))
        rotations = frame.rotations
    else:
        plus = Circuit(hsmpo.nqubits)
        plus.add([gates.H(qubit) for qubit in frame.hadamard_qubits])
        state = engine.build_circuit_mps(
            n=hsmpo.nqubits,
            initial_state_circuit=plus,
            max_bond_dimension=hsmpo.max_bond_dimension,
        )
        norm = 1.0
        rotations = frame.replayed(
            product_state_rotations(hsmpo.initial_state)
            + list(hsmpo._dressed_rotations())
        )
    gauge, kept_fraction = engine.gauged_replay(
        state, rotations, hsmpo.max_bond_dimension
    )
    samples = engine.sample_bitstrings(state, nshots, rng)
    outcomes = frame.relabel(gauge.relabel(samples))
    return outcomes, norm * kept_fraction


def sampled_expectation(hsmpo, observable: Observable, nshots: int, rng) -> tuple:
    """
    Estimate of an observable's expectation value from measurement shots.

    Its Pauli terms are grouped into qubit-wise-commuting settings
    (:func:`~mpstab.qpu.measurement.pauli.group_qwc`), and each setting is
    measured ``nshots`` times: every term of a setting is the mean, over the
    shots, of the product of its qubits' ``+/-1`` outcomes.

    Args:
        hsmpo: an :class:`~mpstab.HSMPO`.
        observable: one observable, as :func:`~mpstab.hamiltonians.pauli_terms`
            takes it.
        nshots: shots per measurement setting.
        rng: a numpy ``Generator``.

    Returns:
        ``(value, fidelity)``: the estimate, and the lowest squared norm among
        the sampled MPSs, 1 if nothing was sampled.
    """
    constant, terms = pauli_terms(observable, hsmpo.nqubits)
    value, fidelity = constant, 1.0
    for group in group_qwc(list(terms), weights=list(terms.values())):
        outcomes, setting_fidelity = sample_in_basis(hsmpo, group.setting, nshots, rng)
        fidelity = min(fidelity, setting_fidelity)
        signs = 1 - 2 * outcomes.astype(np.int8)
        for pauli in group.members:
            support = [qubit for qubit, letter in enumerate(pauli) if letter != "I"]
            value += terms[pauli] * float(np.prod(signs[:, support], axis=1).mean())
    return value, fidelity


#: Marks that :func:`announce_shot_noise` has logged nothing yet.
_NOTHING_ANNOUNCED = object()

#: The shot setting :func:`announce_shot_noise` logged last: ``None`` for exact
#: values, the number of shots otherwise.
_announced_nshots = _NOTHING_ANNOUNCED


def announce_shot_noise(nshots) -> None:
    """
    Log whether expectation values carry shot noise, when that changes.

    Only the first call, and any call that switches between exact values and
    shots or changes the number of shots, logs, so that a loop of calls
    prints one line.

    Args:
        nshots: shots per measurement setting, or ``None`` for exact values.
    """
    global _announced_nshots
    if nshots == _announced_nshots:
        return
    _announced_nshots = nshots
    if nshots is None:
        log.info(
            "🎯 Exact expectation values: no shot noise. Pass nshots=... to "
            "estimate them from measurement shots instead."
        )
    else:
        log.info(
            f"🎲 Expectation values estimated from {nshots} shots per "
            f"measurement setting: they carry shot noise, up to "
            f"1/sqrt(nshots) = {1 / np.sqrt(nshots):.2g} per Pauli term."
        )
