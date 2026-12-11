"""
The gate-list format every head synthesiser returns, and what they share.

A synthesised head is a list of two entry shapes: a placed rotation
``(axis, [qubit], angle)`` with ``axis`` in :data:`ROTATION_GATES`, or a Clifford
gate ``(name, qubits)`` with ``name`` in :data:`CLIFFORD_GATES`.
"""

from __future__ import annotations

import inspect
from contextlib import contextmanager
from contextvars import ContextVar

import numpy as np
from qibo import Circuit, gates

from mpstab.gates import gate_matrix
from mpstab.pauli import PAULI_LABELS, pauli_matrix

#: Clifford gate names appearing in a synthesised gate list, and their qibo gates.
CLIFFORD_GATES = {
    "H": gates.H,
    "S": gates.S,
    "Sd": gates.SDG,
    "SqrtX": gates.SX,
    "SqrtXd": gates.SXDG,
    "X": gates.X,
    "Y": gates.Y,
    "Z": gates.Z,
    "CNOT": gates.CNOT,
    "CZ": gates.CZ,
}


#: Rotation axis names appearing in a synthesised gate list, and their qibo gates.
ROTATION_GATES = {"RX": gates.RX, "RY": gates.RY, "RZ": gates.RZ}


def _conjugation_table(gate_class) -> dict:
    """
    ``U P U^dag`` for every Pauli ``P`` on the gate's qubits, as
    ``{local_label: (image_label, sign)}``, read off the gate's qibo matrix.
    The gate's width is the number of qubits its constructor requires.
    """
    width = sum(
        parameter.default is parameter.empty
        and parameter.kind is parameter.POSITIONAL_OR_KEYWORD
        for parameter in inspect.signature(gate_class).parameters.values()
    )
    unitary = gate_matrix(gate_class(*range(width)))
    if unitary.shape != (2**width, 2**width):
        raise ValueError(
            f"{gate_class.__name__} takes {width} qubits but its matrix is "
            f"{unitary.shape}: give it a conjugation table by hand."
        )
    labels = [""]
    for _ in range(width):
        labels = [label + letter for label in labels for letter in PAULI_LABELS]
    table = {}
    for label in labels:
        image = unitary @ pauli_matrix(label) @ unitary.conj().T
        for candidate in labels:
            overlap = np.trace(pauli_matrix(candidate) @ image).real / 2**width
            if abs(overlap) > 0.5:
                table[label] = (candidate, 1 if overlap > 0 else -1)
                break
    return table


#: How each Clifford gate of :data:`CLIFFORD_GATES` maps the Paulis on its
#: qubits under conjugation ``P -> U P U^dag``: ``{name: {local: (image, sign)}}``.
CLIFFORD_CONJUGATION = {
    name: _conjugation_table(gate) for name, gate in CLIFFORD_GATES.items()
}


class PauliImage:
    """
    A signed Pauli string carried forward through Clifford gates,
    ``P -> U P U^dag``, one gate at a time: each update touches only the
    gate's qubits.
    """

    __slots__ = ("labels", "sign", "weight")

    def __init__(self, pauli: str, sign: int = 1):
        self.labels = list(pauli)
        self.sign = sign
        self.weight = sum(label != "I" for label in pauli)

    def after(self, name: str, qubits) -> None:
        """Conjugate by the Clifford gate ``name`` on ``qubits``, in place."""
        local = "".join(self.labels[q] for q in qubits)
        image, sign = CLIFFORD_CONJUGATION[name][local]
        for qubit, before, label in zip(qubits, local, image):
            self.weight += (label != "I") - (before != "I")
            self.labels[qubit] = label
        self.sign *= sign

    def __str__(self) -> str:
        return "".join(self.labels)


_AXIS_ROTATION = {"X": "RX", "Y": "RY", "Z": "RZ"}


#: Angles closer than this to a multiple of ``pi / 2`` make Clifford rotations.
CLIFFORD_TOLERANCE = 1e-10


#: The decisions on symbolic angles being recorded, if any (see
#: :func:`record_decisions`).
_DECISIONS: ContextVar = ContextVar("decisions", default=None)


def quarter_turns(angle: float):
    """
    ``k`` if ``angle`` is ``k * pi / 2`` (mod ``2 pi``), else ``None``. On a
    :class:`SymbolicAngle`, the answer is recorded while
    :func:`record_decisions` is on: it is the only test of an angle's value a
    synthesis makes.
    """
    k = float(angle) / (np.pi / 2)
    nearest = round(k)
    turns = (
        int(nearest) % 4
        if abs(k - nearest) * (np.pi / 2) < CLIFFORD_TOLERANCE
        else None
    )
    decisions = _DECISIONS.get()
    if decisions is not None and isinstance(angle, SymbolicAngle):
        decisions.add((angle.terms, turns))
    return turns


@contextmanager
def record_decisions():
    """
    Record every :func:`quarter_turns` of a :class:`SymbolicAngle` made inside
    the block, as a set of ``(terms, turns)``: a head synthesised there holds
    for any input angles giving the same answers (:func:`decisions_hold`).
    """
    decisions: set = set()
    token = _DECISIONS.set(decisions)
    try:
        yield decisions
    finally:
        _DECISIONS.reset(token)


def decisions_hold(decisions, inputs) -> bool:
    """Whether the input angles ``inputs`` answer ``decisions`` the same way."""
    return all(
        quarter_turns(sum(c * inputs[i] for i, c in terms)) == turns
        for terms, turns in decisions
    )


class SymbolicAngle(float):
    """
    A rotation angle that remembers which input angles it is made of:
    ``terms`` is ``((index, coefficient), ...)``, the angle being
    ``sum(coefficient * inputs[index])``. It is a ``float`` with the value of
    the inputs it was built from, so a synthesis runs on it unchanged; sums and
    sign flips keep the terms, so the head it gives can be evaluated again on
    other inputs (:func:`evaluate_angle`).
    """

    __slots__ = ("terms",)

    def __new__(cls, value, terms):
        angle = super().__new__(cls, value)
        angle.terms = tuple(terms)
        return angle

    def __add__(self, other):
        if not isinstance(other, SymbolicAngle):
            return float(self) + other
        terms = dict(self.terms)
        for index, coefficient in other.terms:
            terms[index] = terms.get(index, 0) + coefficient
        return SymbolicAngle(
            float(self) + float(other),
            sorted((i, c) for i, c in terms.items() if c),
        )

    __radd__ = __add__

    def __mul__(self, other):
        if isinstance(other, int) and not isinstance(other, bool):
            return SymbolicAngle(
                float(self) * other, [(i, c * other) for i, c in self.terms]
            )
        return float(self) * other

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __reduce__(self):
        return (SymbolicAngle, (float(self), self.terms))


def evaluate_angle(angle, inputs):
    """The value of ``angle`` for the input angles ``inputs``."""
    if isinstance(angle, SymbolicAngle):
        return float(sum(c * inputs[i] for i, c in angle.terms))
    return float(angle)


def product_state_rotations(circuit: Circuit) -> tuple:
    """
    The product state a circuit of one-qubit gates prepares from ``|0...0>``,
    as Pauli rotations ``(pauli, angle)`` applied in order to ``|0...0>``: on
    each qubit ``RY(b)`` then ``RZ(a)``, which prepare its state up to a global
    phase. Rotations by multiples of ``2 pi`` are left out, so ``|0...0>``
    gives none.
    """
    unitaries: dict = {}
    for gate in circuit.queue:
        if isinstance(gate, gates.M):
            continue
        (qubit,) = gate.qubits
        unitaries[qubit] = gate_matrix(gate) @ unitaries.get(qubit, np.eye(2))
    return qubit_state_rotations(
        {qubit: unitary[:, 0] for qubit, unitary in unitaries.items()},
        circuit.nqubits,
    )


def qubit_state_rotations(states: dict, nqubits: int) -> tuple:
    """
    The rotations of :func:`product_state_rotations` that prepare the
    one-qubit state ``states[q]``, a normalised 2-vector, on each qubit ``q``
    from ``|0>``; the other qubits stay in ``|0>``.
    """
    rotations = []
    for qubit in sorted(states):
        up, down = states[qubit]
        polar = 2 * float(np.arctan2(abs(down), abs(up)))
        azimuth = 0.0
        if abs(up) > CLIFFORD_TOLERANCE and abs(down) > CLIFFORD_TOLERANCE:
            phase = float(np.angle(down) - np.angle(up))
            azimuth = (phase + np.pi) % (2 * np.pi) - np.pi
        for letter, angle in (("Y", polar), ("Z", azimuth)):
            if quarter_turns(angle) != 0:
                label = "".join(letter if q == qubit else "I" for q in range(nqubits))
                rotations.append((label, angle))
    return tuple(rotations)


def place_rotations(skeleton, paulis, angles, nqubits) -> list:
    """
    Interleave one single-qubit rotation per Pauli into a Clifford ``skeleton``.

    A rotation can be emitted once its Pauli image has collapsed onto a single
    qubit and no earlier unresolved rotation anticommutes with it. Each image is
    carried as a :class:`PauliImage` and updated only when a skeleton gate
    touches its support; the anticommutation graph is precomputed as bitmasks so
    the blocking test is a counter rather than a scan.
    """
    n_rotations = len(paulis)
    x_mask = [0] * n_rotations
    z_mask = [0] * n_rotations
    for i, pauli in enumerate(paulis):
        for qubit, label in enumerate(pauli):
            if label in ("X", "Y"):
                x_mask[i] |= 1 << qubit
            if label in ("Z", "Y"):
                z_mask[i] |= 1 << qubit

    blockers = [0] * n_rotations
    blocks = [[] for _ in range(n_rotations)]
    for i in range(n_rotations):
        for j in range(i):
            anticommutes = (
                (x_mask[i] & z_mask[j]) ^ (z_mask[i] & x_mask[j])
            ).bit_count() & 1
            if anticommutes:
                blockers[i] += 1
                blocks[j].append(i)

    images = [PauliImage(pauli) for pauli in paulis]
    resolved = [False] * n_rotations
    head: list = []

    def emit(i):
        image = images[i]
        support = [q for q in range(nqubits) if image.labels[q] != "I"]
        qubit = support[0] if support else 0
        axis = image.labels[qubit] if support else "Z"
        head.append((_AXIS_ROTATION[axis], [qubit], angles[i] * int(image.sign)))
        resolved[i] = True
        for later in blocks[i]:
            blockers[later] -= 1

    def drain():
        progress = True
        while progress:
            progress = False
            for i in range(n_rotations):
                if not resolved[i] and blockers[i] == 0 and images[i].weight <= 1:
                    emit(i)
                    progress = True

    drain()
    for name, qubits in skeleton:
        for i in range(n_rotations):
            if resolved[i]:
                continue
            image = images[i]
            if any(image.labels[q] != "I" for q in qubits):
                image.after(name, qubits)
        head.append((name, qubits))
        drain()

    if not all(resolved):
        unplaced = [i for i, done in enumerate(resolved) if not done]
        raise RuntimeError(f"failed to place rotations at indices {unplaced}")
    return head


def head_to_qibo_circuit(head: list[tuple], nqubits: int) -> Circuit:
    """Convert a synthesised gate list into a runnable qibo ``Circuit``."""
    circuit = Circuit(nqubits)
    for entry in head:
        if len(entry) == 3:
            axis, qubits, angle = entry
            circuit.add(ROTATION_GATES[axis](qubits[0], theta=angle))
        else:
            name, qubits = entry
            circuit.add(CLIFFORD_GATES[name](*qubits))
    return circuit


def count_two_qubit_gates(head: list[tuple]) -> int:
    """Number of two-qubit gates in a synthesised gate list."""
    return sum(1 for entry in head if len(entry) == 2 and len(entry[1]) == 2)


#: The inverse of every Clifford gate name of :data:`CLIFFORD_GATES`.
CLIFFORD_INVERSE = {
    "H": "H",
    "S": "Sd",
    "Sd": "S",
    "SqrtX": "SqrtXd",
    "SqrtXd": "SqrtX",
    "X": "X",
    "Y": "Y",
    "Z": "Z",
    "CNOT": "CNOT",
    "CZ": "CZ",
}

_QIBO_CLIFFORDS = {
    "h": [("H", 0)],
    "s": [("S", 0)],
    "sdg": [("Sd", 0)],
    "sx": [("SqrtX", 0)],
    "sxdg": [("SqrtXd", 0)],
    "x": [("X", 0)],
    "y": [("Y", 0)],
    "z": [("Z", 0)],
    "id": [],
    "cx": [("CNOT", 0, 1)],
    "cz": [("CZ", 0, 1)],
    "cy": [("Sd", 1), ("CNOT", 0, 1), ("S", 1)],
    "swap": [("CNOT", 0, 1), ("CNOT", 1, 0), ("CNOT", 0, 1)],
}

#: Rotations by ``k * pi / 2`` as Clifford gates, up to a global phase.
_QUARTER_TURNS = {
    "rz": {1: ["S"], 2: ["Z"], 3: ["Sd"]},
    "rx": {1: ["SqrtX"], 2: ["X"], 3: ["SqrtXd"]},
    "ry": {1: ["Z", "H"], 2: ["Y"], 3: ["H", "Z"]},
}


def qibo_gate_to_gates(gate, clifford_only: bool = False, angle=None):
    """
    A qibo gate in the gate-list format, or ``None`` if it has no such form.

    Args:
        gate: a qibo gate.
        clifford_only: only Clifford gates, rotations by a multiple of
            ``pi / 2`` among them; any other rotation gives ``None``.
        angle: the rotation angle to write, e.g. a :class:`SymbolicAngle`
            (default: the gate's own).
    """
    qubits = list(gate.qubits)
    name = gate.name
    if name in _QIBO_CLIFFORDS:
        return [
            (entry[0], [qubits[i] for i in entry[1:]])
            for entry in _QIBO_CLIFFORDS[name]
        ]
    if name in ("rx", "ry", "rz", "rzz"):
        value = float(gate.parameters[0])
        turns = value / (np.pi / 2)
        k = int(round(turns)) % 4
        if abs(turns - round(turns)) < 1e-10:
            if name == "rzz":
                body = {1: ["S"], 2: ["Z"], 3: ["Sd"]}.get(k, [])
                core = [(gate_name, [qubits[1]]) for gate_name in body]
                if not core:
                    return []
                return [("CNOT", qubits)] + core + [("CNOT", qubits)]
            return [
                (gate_name, qubits) for gate_name in _QUARTER_TURNS[name].get(k, [])
            ]
        if clifford_only:
            return None
        if angle is None:
            angle = value
        if name == "rzz":
            return [("CNOT", qubits), ("RZ", [qubits[1]], angle), ("CNOT", qubits)]
        return [(name.upper(), qubits, angle)]
    return None


def two_qubit_depth(head: list[tuple], nqubits: int) -> int:
    """Depth of a gate list counting its two-qubit gates only."""
    level = [0] * nqubits
    for entry in head:
        qubits = entry[1]
        if len(entry) == 2 and len(qubits) == 2:
            depth = max(level[q] for q in qubits) + 1
            for q in qubits:
                level[q] = depth
    return max(level, default=0)


def head_cost(head: list[tuple], nqubits: int, distances=None) -> tuple:
    """
    How heads are ranked: two-qubit gates, their depth, then all gates. With
    the ``distances`` of a device, a two-qubit gate between qubits at distance
    ``d`` counts ``1 + 3 (d - 1)``, the SWAPs that route it.
    """
    if distances is None:
        two_qubit = count_two_qubit_gates(head)
    else:
        two_qubit = sum(
            1 + 3 * (distances[entry[1][0]][entry[1][1]] - 1)
            for entry in head
            if len(entry) == 2 and len(entry[1]) == 2
        )
    return (two_qubit, two_qubit_depth(head, nqubits), len(head))
