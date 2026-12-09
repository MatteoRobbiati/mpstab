"""
Exact clean-up passes on a synthesised head, run after every synthesiser.

The head runs on ``|0...0>`` and is followed by its Clifford residual, which is
folded into the observable. Four things are therefore free to change:

- a Clifford gate with no rotation after it on its qubits moves into the
  residual (:func:`push_trailing_cliffords`);
- a gate that leaves ``|0...0>`` as it is, before anything else touched its
  qubits, is dropped (:func:`drop_trivial_on_zero`);
- two equal self-inverse gates that meet, past gates they commute with, cancel
  (:func:`cancel_pairs`);
- single-qubit Clifford gates move forward through rotations, which only
  changes their axes, merge, and are written back with as few gates as
  possible before the two-qubit gates that stop them, or join the residual
  (:func:`push_single_qubit_cliffords`).
"""

from __future__ import annotations

import numpy as np

from mpstab.qpu.synthesis.utils import CLIFFORD_GATES, gate_matrix

#: How a gate acts on each of its qubits, for a sufficient commutation test:
#: ``"Z"`` if diagonal there, ``"X"`` if diagonal in the X basis there.
_ACTION = {
    "RZ": ("Z",),
    "S": ("Z",),
    "Sd": ("Z",),
    "Z": ("Z",),
    "RX": ("X",),
    "X": ("X",),
    "SqrtX": ("X",),
    "SqrtXd": ("X",),
    "CZ": ("Z", "Z"),
    "CNOT": ("Z", "X"),
}

#: Self-inverse gates, which cancel in pairs.
_SELF_INVERSE = {"H", "X", "Y", "Z", "CNOT", "CZ"}

#: Pairs of gates that multiply to the identity.
_INVERSE_PAIRS = {("S", "Sd"), ("Sd", "S"), ("SqrtX", "SqrtXd"), ("SqrtXd", "SqrtX")}

#: Gates leaving a qubit of ``|0>`` as it is (up to a phase), per position.
_TRIVIAL_ON_ZERO = {
    "RZ": (True,),
    "S": (True,),
    "Sd": (True,),
    "Z": (True,),
    "CZ": (True, True),
    "CNOT": (True, False),  # trivial when the control is |0>
}


def _qubits(gate):
    return tuple(gate[1])


def _commute(first, second) -> bool:
    """Whether two gates commute (sufficient test on their shared qubits)."""
    shared = set(_qubits(first)) & set(_qubits(second))
    if not shared:
        return True
    actions = []
    for gate in (first, second):
        action = _ACTION.get(gate[0])
        if action is None:
            return False
        actions.append(dict(zip(_qubits(gate), action)))
    return all(actions[0][q] == actions[1][q] for q in shared)


def _same(first, second) -> bool:
    if len(first) != 2 or len(second) != 2:
        return False
    if first[0] != second[0] and (first[0], second[0]) not in _INVERSE_PAIRS:
        return False
    if first[0] == second[0] and first[0] not in _SELF_INVERSE:
        return False
    if first[0] == "CZ":
        return set(_qubits(first)) == set(_qubits(second))
    return _qubits(first) == _qubits(second)


def cancel_pairs(head: list) -> list:
    """
    Cancel pairs of gates that multiply to the identity and meet past gates
    they commute with, and merge rotations about the same axis that meet,
    until nothing changes.
    """
    head = list(head)
    changed = True
    while changed:
        changed = False
        removed = [False] * len(head)
        for i, gate in enumerate(head):
            if removed[i]:
                continue
            for j in range(i + 1, len(head)):
                if removed[j]:
                    continue
                other = head[j]
                if not set(_qubits(gate)) & set(_qubits(other)):
                    continue
                if _same(gate, other):
                    removed[i] = removed[j] = True
                    changed = True
                    break
                if (
                    len(gate) == 3
                    and len(other) == 3
                    and gate[0] == other[0]
                    and _qubits(gate) == _qubits(other)
                ):
                    head[j] = (gate[0], list(gate[1]), gate[2] + other[2])
                    removed[i] = True
                    changed = True
                    break
                if not _commute(gate, other):
                    break
        head = [gate for gate, gone in zip(head, removed) if not gone]
    return head


def push_trailing_cliffords(head: list, residual: list) -> tuple:
    """
    Move every Clifford gate with no rotation after it on its qubits (through
    the gates it would have to pass) to the front of the residual.
    """
    kept, moved = [], []
    blocked: set = set()
    for gate in reversed(head):
        qubits = set(_qubits(gate))
        if len(gate) == 3 or qubits & blocked:
            kept.append(gate)
            blocked |= qubits
        else:
            moved.append(gate)
    return kept[::-1], moved[::-1] + list(residual)


def drop_trivial_on_zero(head: list) -> list:
    """Drop the gates acting trivially on the untouched qubits of ``|0...0>``."""
    fresh: set = set()
    touched: set = set()
    kept = []
    for gate in head:
        qubits = _qubits(gate)
        fresh = {q for q in qubits if q not in touched}
        trivial = _TRIVIAL_ON_ZERO.get(gate[0])
        if trivial is not None and any(
            ok and q in fresh for ok, q in zip(trivial, qubits)
        ):
            continue
        kept.append(gate)
        touched |= set(qubits)
    return kept


_PAULIS = {
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]], dtype=complex),
    "Z": np.array([[1, 0], [0, -1]], dtype=complex),
}
_SINGLE = ("H", "S", "Sd", "SqrtX", "SqrtXd", "X", "Y", "Z")
_MATRIX = {name: gate_matrix(CLIFFORD_GATES[name](0)) for name in _SINGLE}


def _signed_pauli(matrix):
    """``(label, sign)`` of a matrix that is a signed Pauli."""
    for label, pauli in _PAULIS.items():
        overlap = np.trace(pauli @ matrix).real / 2
        if abs(overlap) > 0.5:
            return label, 1 if overlap > 0 else -1
    raise ValueError("not a signed Pauli")


def _key(unitary) -> tuple:
    """A single-qubit Clifford, up to phase, by how it conjugates X and Z."""
    return tuple(
        _signed_pauli(unitary @ _PAULIS[p] @ unitary.conj().T) for p in ("X", "Z")
    )


def _shortest_words() -> dict:
    """The shortest gate word of each of the 24 single-qubit Cliffords."""
    words = {_key(np.eye(2)): []}
    frontier = [([], np.eye(2, dtype=complex))]
    while frontier and len(words) < 24:
        following = []
        for word, unitary in frontier:
            for name in _SINGLE:
                product = _MATRIX[name] @ unitary
                key = _key(product)
                if key not in words:
                    words[key] = word + [name]
                    following.append((word + [name], product))
        frontier = following
    return words


_WORDS = _shortest_words()
_DIAGONAL = {_key(_MATRIX[name]) for name in ("S", "Sd", "Z")} | {_key(np.eye(2))}
_X_DIAGONAL = {_key(_MATRIX[name]) for name in ("SqrtX", "SqrtXd", "X")} | {
    _key(np.eye(2))
}
#: How each two-qubit gate lets a single-qubit Clifford through, per qubit.
_PASSES = {"CNOT": (_DIAGONAL, _X_DIAGONAL), "CZ": (_DIAGONAL, _DIAGONAL)}


def push_single_qubit_cliffords(head: list, residual: list) -> tuple:
    """
    Move every single-qubit Clifford gate forward: through rotations, whose
    axis it changes (``R_A(t) C = C R_{C^dag A C}(t)``), and through the
    two-qubit gates it commutes with. What reaches a two-qubit gate it does not
    commute with is written before it as the shortest word; what reaches the
    end joins the front of the residual.
    """
    pending: dict = {}  # qubit -> unitary applied so far and not yet written
    kept: list = []

    def flush(qubit):
        unitary = pending.pop(qubit, None)
        if unitary is not None:
            kept.extend((name, [qubit]) for name in _WORDS[_key(unitary)])

    for gate in head:
        qubits = list(gate[1])
        if len(gate) == 3:
            q = qubits[0]
            unitary = pending.get(q)
            if unitary is None:
                kept.append(gate)
            else:
                axis = _PAULIS[gate[0][1]]
                label, sign = _signed_pauli(unitary.conj().T @ axis @ unitary)
                kept.append(("R" + label, [q], gate[2] * sign))
        elif len(qubits) == 1:
            q = qubits[0]
            pending[q] = _MATRIX[gate[0]] @ pending.get(q, np.eye(2, dtype=complex))
        else:
            passes = _PASSES.get(gate[0])
            for k, q in enumerate(qubits):
                if q in pending and (
                    passes is None or _key(pending[q]) not in passes[k]
                ):
                    flush(q)
            kept.append(gate)
    tail = []
    for q in sorted(pending):
        tail.extend((name, [q]) for name in _WORDS[_key(pending[q])])
    return kept, tail + list(residual)


def optimize_head(head: list, residual: list) -> tuple:
    """All the passes, to a fixed point: ``(head, residual)``."""
    while True:
        size = len(head)
        head, residual = push_single_qubit_cliffords(head, residual)
        head = drop_trivial_on_zero(cancel_pairs(head))
        head, residual = push_trailing_cliffords(head, residual)
        if len(head) == size:
            return head, residual
