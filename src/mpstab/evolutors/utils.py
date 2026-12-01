"""Helpers shared by the evolutors."""

import numpy as np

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
