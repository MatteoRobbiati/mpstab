"""
Single- and two-qubit Pauli algebra on small integer codes, shared by the
synthesisers.

A single-qubit Pauli is a code ``x | z << 1``: ``0`` is ``I``, ``1`` ``X``,
``2`` ``Z`` and ``3`` ``Y``, so that the product of two Paulis, up to a phase,
is the XOR of their codes. A Pauli on an ordered pair of qubits ``(a, b)`` is
the code ``code_a + 4 * code_b``.

The two-qubit Cliffords the synthesisers place are the controlled Paulis
``C(A, B) = (I + A_a) / 2 + (I - A_a) / 2 B_b``, one for every pair of
non-identity ``A, B``: the CNOT is ``C(Z, X)``, the CZ ``C(Z, Z)``. Up to
single-qubit Cliffords they are all the CNOT, and each is its own inverse.
"""

from __future__ import annotations

import numpy as np

#: Code of each Pauli label, and back.
CODE = {"I": 0, "X": 1, "Z": 2, "Y": 3}
LABEL = "IXZY"

_MATRICES = (
    np.eye(2, dtype=complex),
    np.array([[0, 1], [1, 0]], dtype=complex),
    np.array([[1, 0], [0, -1]], dtype=complex),
    np.array([[0, -1j], [1j, 0]], dtype=complex),
)

#: ``PHASE[p, q]``: ``sigma_p sigma_q = i**PHASE[p, q] sigma_(p ^ q)``.
PHASE = np.zeros((4, 4), dtype=np.int64)
for _p in range(4):
    for _q in range(4):
        _product = _MATRICES[_p] @ _MATRICES[_q]
        _ratio = np.trace(_MATRICES[_p ^ _q].conj().T @ _product) / 2
        PHASE[_p, _q] = int(round(np.angle(_ratio) / (np.pi / 2))) % 4


def anticommute(p: int, q: int) -> bool:
    """Whether the single-qubit Paulis of codes ``p`` and ``q`` anticommute."""
    return p != 0 and q != 0 and p != q


def _pair_matrix(code: int) -> np.ndarray:
    return np.kron(_MATRICES[code & 3], _MATRICES[code >> 2])


def _controlled_pauli(a: int, b: int) -> np.ndarray:
    eye = np.eye(2)
    return np.kron((eye + _MATRICES[a]) / 2, eye) + np.kron(
        (eye - _MATRICES[a]) / 2, _MATRICES[b]
    )


#: The controlled Paulis ``C(A, B)`` as ``(A, B)`` codes; ``GATE_INDEX`` is
#: the inverse map.
CONTROLLED_PAULIS = tuple((a, b) for a in (1, 2, 3) for b in (1, 2, 3))
GATE_INDEX = {pair: index for index, pair in enumerate(CONTROLLED_PAULIS)}


def _conjugation_tables():
    """
    ``image[g, c]`` and ``sign[g, c]``: ``C P C^dag = sign * image`` for the
    controlled Pauli ``g`` and the pair Pauli ``c``.
    """
    images = np.zeros((len(CONTROLLED_PAULIS), 16), dtype=np.int64)
    signs = np.zeros((len(CONTROLLED_PAULIS), 16), dtype=np.int64)
    for g, (a, b) in enumerate(CONTROLLED_PAULIS):
        unitary = _controlled_pauli(a, b)
        for code in range(16):
            image = unitary @ _pair_matrix(code) @ unitary.conj().T
            for candidate in range(16):
                overlap = np.trace(_pair_matrix(candidate) @ image).real / 4
                if abs(overlap) > 0.5:
                    images[g, code] = candidate
                    signs[g, code] = 1 if overlap > 0 else -1
                    break
    return images, signs


PAIR_IMAGE, PAIR_SIGN = _conjugation_tables()

_PAIR_WEIGHT = np.array([(c & 3 != 0) + (c >> 2 != 0) for c in range(16)])

#: ``PAIR_WEIGHT_CHANGE[g, c]``: how the weight of the pair Pauli ``c`` changes
#: under the controlled Pauli ``g``.
PAIR_WEIGHT_CHANGE = _PAIR_WEIGHT[PAIR_IMAGE] - _PAIR_WEIGHT[None, :]


#: Single-qubit Cliffords taking a Pauli to ``Z`` (``U A U^dag = Z``) and to
#: ``X``, as gate names of :mod:`~mpstab.qpu.synthesis.utils`, with inverses.
_TO_Z = {1: ["H"], 2: [], 3: ["SqrtX"]}
_TO_X = {1: [], 2: ["H"], 3: ["Sd"]}
_INVERSE = {"H": "H", "SqrtX": "SqrtXd", "Sd": "S"}


def controlled_pauli_gates(a_code: int, b_code: int, qubit_a: int, qubit_b: int):
    """
    ``C(A, B)`` on ``(qubit_a, qubit_b)`` as a gate list: local Cliffords take
    ``A`` to ``Z`` and ``B`` to ``X``, then a CNOT, then the local Cliffords are
    undone.
    """
    before = [(name, [qubit_a]) for name in _TO_Z[a_code]] + [
        (name, [qubit_b]) for name in _TO_X[b_code]
    ]
    after = [(_INVERSE[name], qubits) for name, qubits in reversed(before)]
    return before + [("CNOT", [qubit_a, qubit_b])] + after


def pauli_gates(codes, qubits=None) -> list:
    """The Pauli string of ``codes`` as single-qubit gates."""
    qubits = range(len(codes)) if qubits is None else qubits
    return [(LABEL[c], [q]) for q, c in zip(qubits, codes) if c]


def pauli_rotation_gates(codes, quarter_turns: int) -> list:
    """
    ``exp(-i k pi/4 P)`` (the rotation by ``k * pi/2``) for ``k`` the
    ``quarter_turns``, a Clifford, as a gate list up to a global phase.
    """
    k = quarter_turns % 4
    support = [q for q, c in enumerate(codes) if c]
    if k == 0 or not support:
        return []
    if k == 2:
        return pauli_gates(codes)
    basis = []
    for q in support:
        basis += [(name, [q]) for name in _TO_Z[int(codes[q])]]
    undo = [(_INVERSE[name], qubits) for name, qubits in reversed(basis)]
    ladder = [("CNOT", [q0, q1]) for q0, q1 in zip(support[:-1], support[1:])]
    centre = [("S" if k == 1 else "Sd", [support[-1]])]
    return basis + ladder + centre + ladder[::-1] + undo
