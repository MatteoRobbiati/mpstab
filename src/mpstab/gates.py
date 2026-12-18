"""
The gate vocabulary shared across mpstab: which qibo gates are magic
rotations, which Pauli each one rotates about, which gates every engine drops,
and the dense matrix of a gate.

Engine-specific gate tables (a stim instruction or a tableau class per gate)
stay with their engine.
"""

import numpy as np
from qibo.backends import NumpyBackend

#: Pauli rotations ``exp(-i theta/2 P...P)``, Clifford at multiples of pi/2.
PAULI_ROTATIONS = ("rx", "ry", "rz", "rxx", "ryy", "rzz")

#: The Pauli each supported magic gate rotates about, on every qubit it targets:
#: ``RZZ(theta) = exp(-i theta/2 Z Z)`` has generator ``"ZZ"`` on its two qubits.
GATE_GENERATORS = {
    "rx": "X",
    "ry": "Y",
    "rz": "Z",
    "t": "Z",
    "rxx": "X",
    "ryy": "Y",
    "rzz": "Z",
}

#: Rotation angles of magic gates that carry no parameter.
FIXED_ANGLES = {"t": np.pi / 4}

#: Gates that leave the Pauli frame untouched and are simply dropped. ``align``
#: is qibo's :class:`~qibo.gates.Align`, a wait that acts as the identity.
IGNORED_GATES = ("measure", "id", "barrier", "align")

#: Gate matrices are read on qibo's numpy backend, whatever the global one.
_QIBO_NUMPY = NumpyBackend()


def gate_matrix(gate) -> np.ndarray:
    """The dense matrix of a qibo gate, as a complex numpy array."""
    return np.asarray(gate.matrix(_QIBO_NUMPY), dtype=complex)


def is_magic_gate(gate) -> bool:
    """
    Whether ``gate`` is a magic gate of the rotation chain: not Clifford, and
    not one of the :data:`IGNORED_GATES`, such as a measurement or a wait.
    """
    return not gate.clifford and gate.name not in IGNORED_GATES


def gate_angle(gate) -> float:
    """The rotation angle of a magic gate, including fixed-angle ones like ``T``."""
    if gate.name in FIXED_ANGLES:
        return FIXED_ANGLES[gate.name]
    return gate.parameters[0]


def gate_generator(gate, nqubits: int) -> str:
    """
    The full-width Pauli string generating ``gate``'s rotation.

    Raises:
        ValueError: if ``gate`` is not one of the supported rotations.
    """
    if gate.name not in GATE_GENERATORS:
        raise ValueError(
            f"Gate {gate.name!r} is not a supported magic gate; mpstab handles "
            f"{sorted(GATE_GENERATORS)}."
        )
    letters = ["I"] * nqubits
    for q in gate.target_qubits:
        letters[q] = GATE_GENERATORS[gate.name]
    return "".join(letters)
