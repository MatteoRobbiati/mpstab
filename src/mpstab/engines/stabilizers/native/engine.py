"""
Pure-Python stabilizers engine.

Backpropagation in the Heisenberg picture: for a circuit ``U = G_k ... G_2 G_1``
(``G_1`` applied first),

    ``U^dag O U = G_1^dag ... G_k^dag  O  G_k ... G_1``,

so the observable is conjugated by the inverse of the *last* gate first, then
by the inverse of the one before, and so on back to the first gate. Each step
is a single-gate conjugation ``G^dag P G``, read off the tableau of ``G^dag``
in :mod:`~mpstab.engines.stabilizers.native.tableaus`.
"""

import math

from qibo import gates
from qibo.models import Circuit

from mpstab.engines.stabilizers.abstract import StabilizersEngine
from mpstab.engines.stabilizers.native import tableaus
from mpstab.engines.stabilizers.native.pauli_string import Pauli

#: qibo gate names mapped to the tableau class in
#: :mod:`~mpstab.engines.stabilizers.native.tableaus` that implements them.
GATE_TABLEAUS = {
    "cx": "CNOT",
    "h": "H",
    "s": "S",
    "sdg": "Sdg",
    "x": "X",
    "y": "Y",
    "z": "Z",
    "swap": "SWAP",
    "cz": "CZ",
    "rx": "RX",
    "ry": "RY",
    "rz": "RZ",
    "gpi2": "GPI2",
}

#: Square roots of X, as the quarter turns of ``RX`` they equal up to a phase.
_SQRT_X_ANGLES = {"sx": math.pi / 2, "sxdg": -math.pi / 2}

#: Gates that leave the Pauli frame untouched and are simply dropped.
_IGNORED_GATES = ("measure", "id", "barrier")


def _two_qubit_rotation(gate) -> list:
    """
    ``RXX``, ``RYY`` or ``RZZ`` as an equivalent sequence of supported gates.

    ``RZZ(theta) = CNOT . RZ_target(theta) . CNOT``: the CNOT copies the parity
    of the two qubits onto the target, the ``RZ`` rotates by that parity, and
    the second CNOT undoes the copy. ``RXX`` and ``RYY`` are the same rotation
    in a different basis, so they are ``RZZ`` sandwiched between one-qubit
    Cliffords that rotate ``Z`` into ``X`` or ``Y``. The identities are exact,
    so the Pauli frame and its sign come out right; the ``RZ`` raises on a
    non-Clifford angle as usual.

    Args:
        gate: a qibo ``RXX``, ``RYY`` or ``RZZ`` gate.

    Returns:
        The replacement qibo gates, in circuit order.
    """
    first_qubit, second_qubit = gate.qubits
    theta = gate.parameters[0]
    zz_rotation = [
        gates.CNOT(first_qubit, second_qubit),
        gates.RZ(second_qubit, theta),
        gates.CNOT(first_qubit, second_qubit),
    ]
    axis = gate.name.lower()[-1]
    if axis == "z":
        return zz_rotation
    if axis == "x":  # H Z H = X
        basis_change = [gates.H(first_qubit), gates.H(second_qubit)]
        return basis_change + zz_rotation + basis_change
    # V Z V^dag = Y for V = S H: RYY = V RZZ V^dag, V^dag = H S^dag.
    before = [
        gates.SDG(first_qubit),
        gates.SDG(second_qubit),
        gates.H(first_qubit),
        gates.H(second_qubit),
    ]
    after = [
        gates.H(first_qubit),
        gates.H(second_qubit),
        gates.S(first_qubit),
        gates.S(second_qubit),
    ]
    return before + zz_rotation + after


def _expanded(queue) -> list:
    """
    The circuit's gates, with two-qubit Pauli rotations expanded.

    Args:
        queue: the qibo gates of a circuit, in circuit order.

    Returns:
        The same gates, each ``RXX``, ``RYY`` or ``RZZ`` replaced by
        :func:`_two_qubit_rotation`.
    """
    expanded = []
    for gate in queue:
        if gate.name.lower() in ("rxx", "ryy", "rzz"):
            expanded += _two_qubit_rotation(gate)
        else:
            expanded.append(gate)
    return expanded


class NativeStabilizersEngine(StabilizersEngine):
    """
    Clifford backpropagation by composing per-gate tableaus.

    A pure-Python example of the :class:`StabilizersEngine` interface, written
    to be read rather than to be fast: use :class:`~mpstab.engines.StimEngine`
    for real workloads.
    """

    def backpropagate(self, observable: str, clifford_circuit: Circuit):
        """
        Evolve ``observable`` back through ``clifford_circuit``, applying each
        gate's inverse in reverse order.

        Args:
            observable: Pauli string label, e.g. ``"XIZ"``.
            clifford_circuit: circuit made only of supported Clifford gates.

        Returns:
            ``(pauli_string, sign)`` for ``U^dag . O . U``, with ``U`` the circuit.

        Raises:
            ValueError: on a gate with no tableau, or a rotation at a
                non-Clifford angle.
        """
        propagator = Pauli(observable)

        for gate in reversed(_expanded(clifford_circuit.queue)):
            if gate.name.lower() in _IGNORED_GATES:
                continue
            # Conjugating by the tableau of G^dag gives G^dag P G.
            inverse_gate = gate.dagger()
            name = inverse_gate.name.lower()
            if name in _SQRT_X_ANGLES:
                propagator.apply(
                    tableaus.RX(*inverse_gate.qubits, angle=_SQRT_X_ANGLES[name])
                )
                continue
            tableau_name = GATE_TABLEAUS.get(name)
            if tableau_name is None:
                # Skipping it would silently give a wrong Pauli frame.
                raise ValueError(
                    f"Gate {gate.name!r} is not supported by "
                    f"{type(self).__name__}: use {sorted(GATE_TABLEAUS)}, sx, "
                    "sxdg, rxx, ryy or rzz."
                )

            tableau_class = getattr(tableaus, tableau_name)
            if inverse_gate.parameters:
                tableau = tableau_class(
                    *inverse_gate.qubits, angle=inverse_gate.parameters[0]
                )
            else:
                tableau = tableau_class(*inverse_gate.qubits)
            propagator.apply(tableau)

        signed_label = propagator.to_string()
        if signed_label[0] not in "IXYZ":  # a leading sign or phase character
            return signed_label[1:], -1 if signed_label.startswith("-") else 1
        return signed_label, 1.0
