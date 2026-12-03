"""
Exact clean-up passes on a synthesised head, run after every synthesiser.

The head runs on ``|0...0>`` and is followed by its Clifford residual, which is
folded into the observable. Three things are therefore free to change:

- a Clifford gate with no rotation after it on its qubits moves into the
  residual (:func:`push_trailing_cliffords`);
- a gate that leaves ``|0...0>`` as it is, before anything else touched its
  qubits, is dropped (:func:`drop_trivial_on_zero`);
- two equal self-inverse gates that meet, past gates they commute with, cancel
  (:func:`cancel_pairs`).
"""

from __future__ import annotations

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


def optimize_head(head: list, residual: list) -> tuple:
    """All the passes, to a fixed point: ``(head, residual)``."""
    while True:
        size = len(head)
        head = drop_trivial_on_zero(cancel_pairs(head))
        head, residual = push_trailing_cliffords(head, residual)
        if len(head) == size:
            return head, residual
