"""
The original circuit as the device would run it: the part of it that a Pauli
observable sees, and the CNOTs that part needs.

:func:`observable_cone` drops, walking the circuit backwards, every unit that
commutes with the observable and with every later unit kept that it overlaps.
A unit is a gate, or a two-qubit block: two-qubit gates on one pair with only
single-qubit gates on that pair between them, e.g. ``CNOT, S, CNOT``. If ``u``
commutes with ``O`` and with the units ``K`` kept after it, then
``u^dag K^dag O K u = K^dag O K``, so the expectation value is unchanged on any
input. A run of commuting blocks, e.g. a layer of ``ZZ`` rotations, is then
cut to the blocks that touch the cone.

:func:`two_qubit_cost` counts the CNOTs of a circuit block by block: each
two-qubit block costs the CNOTs its unitary needs
(:func:`~mpstab.qpu.synthesis.blocks.minimum_cnots`). Qubits are followed in a
known product state from the input ``|0...0>``: a block that leaves its known
input a product state costs nothing, one that entangles two known qubits costs
one CNOT (any two-qubit state needs at most one), and one with a single known
qubit at most two (an isometry from one qubit to two; Iten et al.,
arXiv:1501.06911). The count is an upper bound on what the block needs.
"""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from qibo import Circuit, gates

from mpstab.gates import gate_matrix
from mpstab.pauli import PAULI_MATRICES
from mpstab.qpu.synthesis.blocks import minimum_cnots

#: Two matrices commute, and a state is a product, to this precision.
_TOLERANCE = 1e-10


def observable_cone(circuit: Circuit, pauli: str) -> Circuit:
    """
    The units of ``circuit`` that the Pauli string ``pauli`` sees, in a circuit
    of the same width with the same expectation value of ``pauli`` on any input.
    Measurements are dropped.
    """
    units = _units(circuit)
    kept: list = []
    by_qubit: dict = defaultdict(list)
    for unit in reversed(units):
        qubits, matrix, _ = unit
        letters = "".join(pauli[q] for q in qubits)
        free = letters.count("I") == len(letters) or _commute(
            (matrix, qubits), (_pauli_matrix(letters), qubits)
        )
        if free:
            later = {id(other): other for q in qubits for other in by_qubit[q]}
            # the closest units first: they are the likeliest not to commute
            ordered = sorted(later.values(), key=lambda other: -other[3])
            free = all(_commute((matrix, qubits), other[1::-1]) for other in ordered)
        if free:
            continue
        entry = (qubits, matrix, unit[2], len(kept))
        kept.append(entry)
        for q in qubits:
            by_qubit[q].append(entry)
    cone = Circuit(circuit.nqubits)
    for entry in reversed(kept):
        cone.add(entry[2])
    return cone


def two_qubit_cost(circuit: Circuit) -> int:
    """
    The CNOTs ``circuit`` needs on ``|0...0>``, block by block, with the qubits
    followed in a known product state (see the module docstring). A unit on
    more than two qubits counts once.
    """
    states: dict = {q: np.array([1, 0], dtype=complex) for q in range(circuit.nqubits)}
    cost = 0
    for qubits, matrix, _ in _units(circuit):
        if len(qubits) == 1:
            (q,) = qubits
            if states[q] is not None:
                states[q] = matrix @ states[q]
            continue
        if len(qubits) > 2:
            cost += 1
            for q in qubits:
                states[q] = None
            continue
        a, b = qubits
        known = (states[a], states[b])
        if known[0] is not None and known[1] is not None:
            output = (matrix @ np.kron(*known)).reshape(2, 2)
            pair = _product(output)
            if pair is None:
                cost += min(1, minimum_cnots(matrix))
                states[a] = states[b] = None
            else:
                states[a], states[b] = pair
            continue
        if known[0] is None and known[1] is None:
            cost += minimum_cnots(matrix)
            continue
        side = 0 if known[0] is not None else 1
        # the 4x2 isometry from the unknown qubit, with the known one fixed
        tensor = matrix.reshape(2, 2, 2, 2)
        if side == 0:
            isometry = np.einsum("abcd,c->abd", tensor, known[0])
            split = isometry.reshape(2, 4)
        else:
            isometry = np.einsum("abcd,d->abc", tensor, known[1])
            split = isometry.transpose(1, 0, 2).reshape(2, 4)
        singular = np.linalg.svd(split, compute_uv=False)
        if singular[1] < _TOLERANCE:
            left = np.linalg.svd(split)[0][:, 0]
            states[qubits[side]] = left
        else:
            cost += min(2, minimum_cnots(matrix))
            states[qubits[side]] = None
    return cost


def _units(circuit: Circuit) -> list:
    """
    ``circuit`` as ``(qubits, matrix, gates)`` units in an order that respects
    every qubit: two-qubit blocks (see the module docstring) and single gates.
    A block sits at its last gate; any gate in between acts on other qubits.
    """
    queue = [gate for gate in circuit.queue if not isinstance(gate, gates.M)]
    owner = list(range(len(queue)))
    open_pair: dict = {}  # qubit -> (pair, block id) of its last two-qubit gate
    pending: dict = defaultdict(list)  # qubit -> one-qubit gates since then
    for position, gate in enumerate(queue):
        qubits = tuple(gate.qubits)
        if len(qubits) == 1:
            pending[qubits[0]].append(position)
            continue
        if len(qubits) == 2:
            pair = tuple(sorted(qubits))
            a, b = pair
            block = open_pair.get(a)
            if block is not None and block[0] == pair and open_pair.get(b) == block:
                for q in pair:
                    for single in pending[q]:
                        owner[single] = block[1]
                owner[position] = block[1]
                for q in pair:
                    pending[q] = []
                continue
            for q in pair:
                open_pair[q] = (pair, position)
                pending[q] = []
            continue
        for q in qubits:
            open_pair.pop(q, None)
            pending[q] = []
    members: dict = defaultdict(list)
    for position, block in enumerate(owner):
        members[block].append(position)
    units = []
    for block, positions in sorted(members.items(), key=lambda item: item[1][-1]):
        unit_gates = [queue[p] for p in positions]
        qubits = tuple(sorted({q for g in unit_gates for q in g.qubits}))
        matrix = np.eye(2 ** len(qubits), dtype=complex)
        for g in unit_gates:
            matrix = _embed(gate_matrix(g), tuple(g.qubits), qubits) @ matrix
        units.append((qubits, matrix, unit_gates))
    return units


def _embed(matrix, qubits, order):
    """``matrix`` on ``qubits`` as a matrix on ``order`` (big-endian), which contains them."""
    rest = [q for q in order if q not in qubits]
    full = np.kron(matrix, np.eye(2 ** len(rest), dtype=complex))
    current = list(qubits) + rest
    perm = [current.index(q) for q in order]
    width = len(order)
    tensor = full.reshape([2] * (2 * width))
    tensor = tensor.transpose(perm + [p + width for p in perm])
    return tensor.reshape(2**width, 2**width)


def _commute(first, second) -> bool:
    """Whether two ``(matrix, qubits)`` operators commute."""
    order = tuple(sorted(set(first[1]) | set(second[1])))
    a = _embed(first[0], tuple(first[1]), order)
    b = _embed(second[0], tuple(second[1]), order)
    return np.allclose(a @ b, b @ a, atol=_TOLERANCE)


def _pauli_matrix(letters: str):
    matrix = np.eye(1, dtype=complex)
    for letter in letters:
        matrix = np.kron(matrix, PAULI_MATRICES[letter])
    return matrix


def _product(output):
    """The factors of a 2x2 two-qubit state that is a product, else ``None``."""
    left, singular, right = np.linalg.svd(output)
    if singular[1] >= _TOLERANCE:
        return None
    return left[:, 0] * singular[0], right[0]
