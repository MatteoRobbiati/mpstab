"""
Exact measurement sampling from an HSMPO state, through the Bruhat split of its
Clifford frame.

An HSMPO holds the circuit's state as ``|psi> = U |phi>``: ``U`` the Clifford
part, a Clifford circuit, and ``|phi>`` an MPS evolved through the dressed
magic rotations. Every Clifford splits as ``U = F1 . H_T . F2``, with ``F1`` and
``F2`` free of Hadamards (CNOT, CZ, S and Paulis) and ``H_T`` a layer of
Hadamards on a subset ``T`` of the qubits (Bravyi and Maslov, the Bruhat
decomposition).

A computational-basis measurement does not see ``F1``: it maps every basis
state to one basis state, ``F1 |z> = phase |A z + b>``, so its CZ and S only
add phases, which no probability sees, and its CNOTs and Paulis only relabel
the outcome. Sampling ``|psi>`` is therefore sampling ``H_T F2 |phi>`` and
relabelling every bitstring ``z`` as ``x = A z + b`` (mod 2). Only ``F2`` and
``H_T`` touch the MPS, as Pauli rotations; ``H_T`` acts on one site at a time.

A measurement in another Pauli basis appends one-qubit basis changes to ``U``,
which only changes the split.

The split only needs the Pauli strings ``U^dag Z_j U``, which the HSMPO's
stabilizers engine backpropagates.
"""

from dataclasses import dataclass

import numpy as np
from qibo import Circuit, gates

from mpstab.engines import StabilizersEngine
from mpstab.hamiltonians import Observable, pauli_terms
from mpstab.log import log
from mpstab.qpu.measurement.pauli import group_qwc

HALF_PI = np.pi / 2

#: The one-qubit gates, in order, that take each Pauli's eigenbasis to the
#: computational one, the +1 eigenstate to ``|0>``.
BASIS_CHANGES = {"X": [gates.H], "Y": [gates.SDG, gates.H], "Z": [], "I": []}


@dataclass
class MeasurementFrame:
    """
    What a computational-basis measurement of ``U |phi>`` needs from ``U``.

    Attributes:
        rotations: ``(generator, angle)`` Pauli rotations, ``exp(-i angle/2
            generator)``, that apply ``H_T F2`` to ``|phi>``, in order.
        hadamard_qubits: the subset ``T`` of qubits with a Hadamard.
        n_cnots: CNOTs in ``F2``; those from one control are three rotations
            together.
        n_controlled_z: CZ gates in ``F2``; those from one vertex are three
            rotations together.
        relabel_matrix: the invertible matrix ``A`` over GF(2) with
            ``x = A z + b``.
        relabel_offset: the bit vector ``b``.
    """

    rotations: list
    hadamard_qubits: list
    n_cnots: int
    n_controlled_z: int
    relabel_matrix: np.ndarray
    relabel_offset: np.ndarray

    def relabel(self, bitstrings: np.ndarray) -> np.ndarray:
        """Map sampled ``z`` rows to the circuit's outcomes ``x = A z + b``."""
        return (bitstrings @ self.relabel_matrix.T + self.relabel_offset) % 2


def row_reduce(matrix: np.ndarray, column_order) -> tuple:
    """
    Reduced row echelon form over GF(2), taking pivots in ``column_order``.

    Args:
        matrix: a 0/1 array, one row per vector.
        column_order: the columns to try as pivots, in order.

    Returns:
        ``(reduced, pivot_columns)``: the reduced matrix, whose first
        ``len(pivot_columns)`` rows carry the pivots in order, each pivot
        column holding a single 1.
    """
    reduced = (np.asarray(matrix) % 2).astype(np.uint8)
    pivot_columns = []
    row = 0
    for column in column_order:
        if row == reduced.shape[0]:
            break
        candidates = np.flatnonzero(reduced[row:, column])
        if candidates.size == 0:
            continue
        pivot_row = row + candidates[0]
        reduced[[row, pivot_row]] = reduced[[pivot_row, row]]
        others = np.flatnonzero(reduced[:, column])
        others = others[others != row]
        reduced[others] ^= reduced[row]
        pivot_columns.append(column)
        row += 1
    return reduced, pivot_columns


def _letters(nqubits: int, letters: dict) -> str:
    """The Pauli string with ``letters[q]`` on qubit ``q`` and ``I`` elsewhere."""
    chars = ["I"] * nqubits
    for qubit, letter in letters.items():
        chars[qubit] = letter
    return "".join(chars)


def _controlled_pauli_rotations(control: int, letters: dict, nqubits: int) -> list:
    """
    The controlled Pauli string ``P`` of ``letters``, applied when ``control``
    is ``|1>``, as three Pauli rotations.

    ``(1 - Z_c)/2`` projects the control on ``|1>`` and ``(1 - P)/2`` on the
    ``-1`` eigenspace of ``P``, so ``exp(i pi/4 (1 - Z_c)(1 - P))`` is ``P``
    on ``|1>`` and the identity on ``|0>``. Expanded, it is a rotation about
    ``Z_c``, one about ``P`` and one about ``Z_c P``, up to a global phase. A
    CNOT is the case of one ``X``, a CZ that of one ``Z``; every CNOT from one
    control, or every CZ from one vertex, is a single string, so three
    rotations whatever the number of targets.

    Args:
        control: the control qubit.
        letters: the Pauli letter of each target qubit.
        nqubits: width of the generators.

    Returns:
        ``(generator, angle)`` pairs, in the order applied.
    """
    return [
        (_letters(nqubits, {control: "Z"}), HALF_PI),
        (_letters(nqubits, letters), HALF_PI),
        (_letters(nqubits, {**letters, control: "Z"}), -HALF_PI),
    ]


def pulled_back_measurements(
    stab_engine: StabilizersEngine, clifford_circuit: Circuit
) -> tuple:
    """
    The measured Paulis ``U^dag Z_j U``, one per qubit ``j``, as bits.

    Args:
        stab_engine: the stabilizers engine that backpropagates them.
        clifford_circuit: the Clifford circuit of ``U``.

    Returns:
        ``(x_bits, z_bits, sign_bits)``: row ``j`` of the first two holds the
        X and Z parts of ``U^dag Z_j U`` (``Y`` sets both), and ``sign_bits[j]``
        is 1 when its sign is ``-1``.
    """
    nqubits = clifford_circuit.nqubits
    observables = [_letters(nqubits, {qubit: "Z"}) for qubit in range(nqubits)]
    images = stab_engine.backpropagate_many(observables, clifford_circuit)
    letters = np.array([list(pauli) for pauli, _ in images]).reshape(nqubits, nqubits)
    x_bits = np.isin(letters, ("X", "Y")).astype(np.uint8)
    z_bits = np.isin(letters, ("Y", "Z")).astype(np.uint8)
    sign_bits = np.array([np.real(sign) < 0 for _, sign in images], dtype=np.uint8)
    return x_bits, z_bits, sign_bits


def measurement_frame(
    clifford_circuit: Circuit, stab_engine: StabilizersEngine
) -> MeasurementFrame:
    """
    Split the Clifford ``U`` as ``F1 . H_T . F2`` for a computational-basis
    measurement of ``U |phi>``.

    The measured qubits pull back to the commuting Paulis ``U^dag Z_j U`` on
    ``|phi>``. Row reduction of their X parts picks ``T``, the pivots: ``r``
    of them carry independent X parts, the other ``n - r`` are Z strings and
    commute with the measurement of ``|phi>`` as it is. CNOTs from each pivot
    to the rest of its row's support (``L``) leave the X parts on ``T`` alone,
    so the pulled-back group becomes that of a graph state on ``T`` and basis
    states elsewhere: generators ``X_j Z^{W_j}`` on ``T``, with ``W``
    symmetric, and ``Z_k`` off it. CZ on the off-diagonal of ``W`` and S on
    its diagonal (``D``) prepare that group from ``X_T``, so ``R = H_T D^dag
    L`` maps the measured group onto the pulled-back one, and ``F1 = U
    R^dag`` maps Z strings to Z strings: it is free of Hadamards.

    ``W`` is dense for a scrambling ``U``, ``|T|^2 / 4`` CZs, but the CNOTs of
    one pivot and the CZs of one vertex are each one controlled Pauli string
    (:func:`_controlled_pauli_rotations`), so ``R`` is at most nine rotations
    per qubit of ``T``.

    ``F1`` sends ``|z>`` to ``|A z + b>`` up to a phase, so
    ``F1^dag Z_j F1 = (-1)^{b_j} Z^{A_j}``: row ``j`` of ``A`` and bit ``j``
    of ``b`` are read off the measured Paulis of ``F1``.

    Args:
        clifford_circuit: the Clifford circuit of ``U``, as wide as the state.
        stab_engine: the stabilizers engine that pulls the measured Paulis
            back through the Clifford circuits.

    Returns:
        The :class:`MeasurementFrame` of ``U``.

    Raises:
        RuntimeError: if the split fails its own checks.
    """
    nqubits = clifford_circuit.nqubits
    x_bits, _, _ = pulled_back_measurements(stab_engine, clifford_circuit)
    reduced, hadamard_qubits = row_reduce(x_bits, range(nqubits))

    # L: from each pivot, a CNOT onto every other qubit of its row. The
    # targets are never pivots and the controls always are, so they commute
    # and L is its own inverse.
    cnot_targets = {
        pivot: [
            int(target) for target in np.flatnonzero(reduced[row]) if target != pivot
        ]
        for row, pivot in enumerate(hadamard_qubits)
    }
    cnots = [
        (pivot, target) for pivot, targets in cnot_targets.items() for target in targets
    ]
    linear = Circuit(nqubits)
    linear.add([gates.CNOT(control, target) for control, target in cnots])

    # The pulled-back group after L, that of U L^dag = U L.
    x_after, z_after, _ = pulled_back_measurements(
        stab_engine, linear + clifford_circuit
    )
    on_hadamards = set(hadamard_qubits)
    others = [qubit for qubit in range(nqubits) if qubit not in on_hadamards]
    order = list(hadamard_qubits) + [nqubits + qubit for qubit in others]
    order += [column for column in range(2 * nqubits) if column not in set(order)]
    group, pivots = row_reduce(np.hstack([x_after, z_after]), order)
    if (
        pivots[: len(hadamard_qubits)] != list(hadamard_qubits)
        or len(pivots) != nqubits
    ):
        raise RuntimeError("the CNOT layer did not localize the X parts on T")
    adjacency = group[: len(hadamard_qubits), nqubits:][:, hadamard_qubits]
    if not np.array_equal(adjacency, adjacency.T):
        raise RuntimeError("the graph-state adjacency is not symmetric")

    # R = H_T . D^dag . L as Pauli rotations on |phi>, and R^dag = L . D . H_T
    # as a circuit, which runs H_T first. The CNOTs of one pivot, and the CZs
    # of one vertex, are one controlled Pauli string: R takes three rotations
    # per qubit of T for each, not three per gate.
    rotations = []
    for pivot, targets in cnot_targets.items():
        if targets:
            rotations += _controlled_pauli_rotations(
                pivot, dict.fromkeys(targets, "X"), nqubits
            )
    split_inverse = Circuit(nqubits)
    split_inverse.add([gates.H(qubit) for qubit in hadamard_qubits])
    controlled_z = []
    for i, first in enumerate(hadamard_qubits):
        if adjacency[i, i]:
            split_inverse.add(gates.S(first))
            rotations.append((_letters(nqubits, {first: "Z"}), -HALF_PI))
        neighbours = [
            hadamard_qubits[j]
            for j in range(i + 1, len(hadamard_qubits))
            if adjacency[i, j]
        ]
        if neighbours:
            controlled_z += [(first, second) for second in neighbours]
            split_inverse.add([gates.CZ(first, second) for second in neighbours])
            rotations += _controlled_pauli_rotations(
                first, dict.fromkeys(neighbours, "Z"), nqubits
            )
    split_inverse.add([gates.CNOT(control, target) for control, target in cnots])
    for qubit in hadamard_qubits:
        # H = X . exp(-i pi/4 Y), up to a phase.
        rotations.append((_letters(nqubits, {qubit: "Y"}), HALF_PI))
        rotations.append((_letters(nqubits, {qubit: "X"}), np.pi))

    # F1 = U R^dag must map Z strings to Z strings.
    relabel_x, relabel_z, relabel_signs = pulled_back_measurements(
        stab_engine, split_inverse + clifford_circuit
    )
    if relabel_x.any():
        raise RuntimeError("F1 = U R^dag is not free of Hadamards")
    return MeasurementFrame(
        rotations=rotations,
        hadamard_qubits=list(hadamard_qubits),
        n_cnots=len(cnots),
        n_controlled_z=len(controlled_z),
        relabel_matrix=relabel_z,
        relabel_offset=relabel_signs,
    )


def measured_circuit(clifford_circuit: Circuit, setting: str) -> Circuit:
    """
    The Clifford ``U`` followed by the one-qubit Cliffords that turn a
    measurement of the Pauli letters of ``setting`` into a computational-basis
    one: ``H`` for ``X``, ``S^dag`` then ``H`` for ``Y``, nothing for ``Z``
    and ``I``.

    Args:
        clifford_circuit: the Clifford circuit of ``U``.
        setting: one Pauli letter per qubit.

    Returns:
        A new circuit, ``len(setting)`` qubits wide.
    """
    circuit = Circuit(len(setting))
    circuit.add(clifford_circuit.queue)
    for qubit, letter in enumerate(setting):
        circuit.add([gate(qubit) for gate in BASIS_CHANGES[letter]])
    return circuit


def sample_in_basis(hsmpo, setting: str, nshots: int, rng) -> tuple:
    """
    ``nshots`` measurements of the HSMPO's state, each qubit in the basis of
    its letter in ``setting`` (``Z`` for ``I``).

    The basis change joins the Clifford part, the split (:func:`measurement_frame`)
    puts ``H_T F2`` on a copy of the MPS through the tensor-network engine, and
    the engine samples it (:meth:`~mpstab.engines.TensorNetworkEngine.sample_bitstrings`).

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
    frame = measurement_frame(
        measured_circuit(hsmpo.clifford_circuit, setting), hsmpo.stab_engine
    )
    state = engine.copy_state(hsmpo.original_circuit_mps)
    engine.pauli_rots(state, frame.rotations, hsmpo.max_bond_dimension)
    outcomes = frame.relabel(engine.sample_bitstrings(state, nshots, rng))
    return outcomes, float(np.real(engine.squared_norm(state)))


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
