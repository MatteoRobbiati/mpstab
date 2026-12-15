"""
Stabilizers engine backed by stim.

The qibo circuit is translated into stim's text format, one instruction line per
gate, and stim's tableau simulator does the Clifford algebra in C++. A stim
``Tableau`` called on a ``stim.PauliString`` returns the conjugated string, which
is all backpropagation needs.
"""

from functools import lru_cache
from typing import Sequence

import numpy as np
import stim
from qibo import Circuit, gates

from mpstab.engines.stabilizers.abstract import StabilizersEngine
from mpstab.gates import IGNORED_GATES, PAULI_ROTATIONS


def from_stim(pauli: stim.PauliString) -> tuple[str, int]:
    """
    Split a ``stim.PauliString`` into an unsigned label and its ``+/-1`` sign.

    stim prints a Pauli string as a sign followed by one character per qubit,
    with ``_`` for the identity (e.g. ``"-X_Z"``); mpstab uses ``I`` instead.

    Args:
        pauli: the stim Pauli string, with a real sign.

    Returns:
        ``(label, sign)``, e.g. ``("XIZ", -1)``.
    """
    text = str(pauli)
    sign = -1 if text.startswith("-") else 1
    return text.lstrip("+-").replace("_", "I"), sign


def conjugate(pauli: str, tableau: stim.Tableau) -> tuple[str, int]:
    """
    Conjugate a Pauli string by a Clifford tableau, ``U P U^dag``, padding it
    with identities to the tableau's width.

    Args:
        pauli: Pauli string label, no longer than the tableau is wide.
        tableau: the stim tableau of the Clifford ``U``.

    Returns:
        ``(pauli, sign)`` for the conjugated operator.
    """
    padded = pauli.ljust(len(tableau), "I")
    return from_stim(tableau(stim.PauliString(padded)))


#: The qibo gate of each instruction in a Clifford circuit stim synthesizes.
_QIBO_GATES = {
    "H": gates.H,
    "S": gates.S,
    "S_DAG": gates.SDG,
    "X": gates.X,
    "Y": gates.Y,
    "Z": gates.Z,
    "CX": gates.CNOT,
    "CZ": gates.CZ,
    "SWAP": gates.SWAP,
}


def clifford_circuit(xs: Sequence[str], zs: Sequence[str]) -> Circuit:
    """
    The Clifford circuit ``C`` with ``C X_k C^dag = xs[k]`` and
    ``C Z_k C^dag = zs[k]`` for every qubit ``k``.

    stim builds the tableau and synthesizes the circuit by Gaussian
    elimination, with ``H``, ``S`` and ``CX`` gates and Pauli gates for the
    signs. ``C`` prepares from ``|0...0>`` the stabilizer state of ``zs``.

    Args:
        xs: the image of every ``X_k``, as an unsigned Pauli string.
        zs: the image of every ``Z_k``, as an unsigned Pauli string.

    Raises:
        ValueError: if the strings do not commute as the ``X_k`` and ``Z_k``
            do: all pairs commute except ``xs[k]`` and ``zs[k]``.
    """
    tableau = stim.Tableau.from_conjugated_generators(
        xs=[stim.PauliString(pauli) for pauli in xs],
        zs=[stim.PauliString(pauli) for pauli in zs],
    )
    circuit = Circuit(len(tableau))
    for instruction in tableau.to_circuit("elimination").flattened():
        gate = _QIBO_GATES[instruction.name]
        width = 2 if stim.gate_data(instruction.name).is_two_qubit_gate else 1
        targets = [target.value for target in instruction.targets_copy()]
        for start in range(0, len(targets), width):
            circuit.add(gate(*targets[start : start + width]))
    return circuit


#: Clifford qibo gates that map one-to-one onto a stim instruction.
_DIRECT_GATES = {
    "h": "H",
    "x": "X",
    "y": "Y",
    "z": "Z",
    "cx": "CNOT",
    "cnot": "CNOT",
    "cz": "CZ",
    "swap": "SWAP",
    "s": "S",
    "sdg": "S_DAG",
    "sx": "SQRT_X",
    "sxdg": "SQRT_X_DAG",
}


def _is_multiple_of(angle, reference_angle, absolute_tolerance: float = 1e-5) -> bool:
    """
    Whether ``angle`` equals ``reference_angle`` modulo ``2 pi``.

    Args:
        angle: the angle to test, in radians.
        reference_angle: the angle to compare with, in radians.
        absolute_tolerance: how close the two must be, in radians. The distance
            is checked on both sides of the ``0 = 2 pi`` wrap-around.

    Returns:
        ``True`` if the two angles coincide on the circle.
    """
    difference = (angle - reference_angle) % (2 * np.pi)
    return (
        difference < absolute_tolerance
        or abs(difference - 2 * np.pi) < absolute_tolerance
    )


def gate_instruction(gate):
    """
    The stim instruction line for one Clifford qibo gate, or ``None`` if it is
    a no-op on the Pauli frame.

    The line is the stim gate name followed by the target qubits, e.g.
    ``"CNOT 0 1"``.

    Args:
        gate: a qibo gate.

    Returns:
        The instruction line, or ``None`` for a gate that can be dropped.

    Raises:
        ValueError: on a non-Clifford rotation angle, or a gate with no stim
            equivalent.
    """
    name = gate.name.lower()
    if name in _DIRECT_GATES:
        instruction = _DIRECT_GATES[name]
    elif name in IGNORED_GATES:
        return None
    elif name == "gpi2":
        instruction = _gpi2_instruction(gate)
    elif name in PAULI_ROTATIONS:
        # The last letter of "rx", "rzz", ... is the rotation axis.
        instruction = _rotation_instruction(gate, axis=name[-1].upper())
        if instruction is None:  # a zero-angle rotation is a no-op
            return None
    else:
        raise ValueError(
            f"Gate {name!r} has no stim equivalent. The Clifford part of "
            "the circuit must use gates this engine supports: "
            f"{sorted(_DIRECT_GATES)}, gpi2, {', '.join(PAULI_ROTATIONS)}."
        )
    return " ".join([instruction, *map(str, gate.qubits)])


def _rotation_instruction(gate, axis: str):
    """
    The stim instruction for an ``R{axis}`` or ``R{axis}{axis}`` gate, or
    ``None`` if it is a no-op.

    At ``pi`` the rotation is the Pauli ``axis`` on every target qubit, up to a
    phase, so the single-qubit instruction is broadcast over them. At ``pi/2``
    it is stim's ``SQRT_{axis}`` or ``SQRT_{axis}{axis}``, again up to a phase.
    Global phases do not affect conjugation, so dropping them is exact here.

    Args:
        gate: a qibo ``RX``, ``RY``, ``RZ``, ``RXX``, ``RYY`` or ``RZZ`` gate.
        axis: ``"X"``, ``"Y"`` or ``"Z"``.

    Returns:
        The stim gate name, or ``None`` for an angle that is a multiple of
        ``2 pi``.

    Raises:
        ValueError: if the angle is not a multiple of ``pi/2``.
    """
    theta = gate.parameters[0]
    # "SQRT_X" for one target qubit, "SQRT_XX" for two.
    sqrt_instruction = "SQRT_" + axis * len(gate.qubits)
    if _is_multiple_of(theta, 0):
        return None
    if _is_multiple_of(theta, np.pi):
        return axis
    if _is_multiple_of(theta, np.pi / 2):
        return sqrt_instruction
    if _is_multiple_of(theta, -np.pi / 2):
        return f"{sqrt_instruction}_DAG"
    raise ValueError(f"Gate {gate} is not Clifford.")


def _gpi2_instruction(gate) -> str:
    """
    The stim instruction for a ``GPI2(phi)`` gate.

    ``GPI2(phi)`` is a pi/2 rotation about the axis ``(cos phi, sin phi, 0)``, so
    it is Clifford only at multiples of pi/2. The mapping below was verified by
    comparing ``U P U^dag`` against stim's named-gate tableaus.

    Args:
        gate: a qibo ``GPI2`` gate.

    Returns:
        The stim gate name.

    Raises:
        ValueError: if ``phi`` is not a multiple of ``pi/2``.
    """
    phi = gate.parameters[0]
    for clifford_phi, instruction in (
        (0, "SQRT_X"),
        (np.pi / 2, "SQRT_Y"),
        (np.pi, "SQRT_X_DAG"),
        (-np.pi / 2, "SQRT_Y_DAG"),
    ):
        if _is_multiple_of(phi, clifford_phi):
            return instruction
    raise ValueError(f"Gate {gate} is not Clifford.")


def circuit_instructions(circuit: Circuit) -> list:
    """
    One stim instruction line per gate of ``circuit``, ``None`` for no-ops.

    Args:
        circuit: a qibo circuit of Clifford gates.

    Returns:
        The lines of :func:`gate_instruction`, in circuit order.
    """
    return [gate_instruction(gate) for gate in circuit.queue]


@lru_cache(maxsize=32)
def _inverse_tableau(width: int, instructions: tuple) -> stim.Tableau:
    """
    ``U^dag`` for the circuit given as stim instructions.

    Cached on the circuit's content, so in-place parameter changes can never
    hit a stale one.

    Args:
        width: number of qubits the tableau must cover.
        instructions: stim instruction lines, ``None`` entries are skipped.

    Returns:
        The tableau of ``U^dag``, with ``U`` the circuit.
    """
    simulator = stim.TableauSimulator()
    # An identity on the last qubit forces stim to size the simulator to
    # ``width`` qubits, even when no gate touches the highest ones.
    simulator.do(
        stim.Circuit("\n".join([f"I {width - 1}", *filter(None, instructions)]))
    )
    # current_inverse_tableau() is U^dag, so conjugating by it gives U^dag O U.
    return simulator.current_inverse_tableau()


class StimEngine(StabilizersEngine):
    """Clifford backpropagation of Pauli observables, powered by stim."""

    def backpropagate(self, observable: str, clifford_circuit: Circuit):
        """
        Evolve ``observable`` back through ``clifford_circuit`` (Heisenberg picture).

        Args:
            observable: Pauli string label, e.g. ``"XIZ"``.
            clifford_circuit: circuit made only of Clifford gates.

        Returns:
            ``(pauli_string, sign)`` for ``U^dag . O . U``, with ``U`` the circuit.
        """
        return self._tableau_many([observable], clifford_circuit)[0]

    def backpropagate_many(self, observables, clifford_circuit: Circuit) -> list:
        """
        :meth:`backpropagate` every observable through the same circuit.

        The circuit's ``U^dag`` tableau is built once and cached, so a whole
        Hamiltonian costs one stim simulation plus one tableau lookup per term,
        and repeated calls on an unchanged circuit skip the simulation too. A
        circuit of one-qubit gates goes qubit by qubit instead
        (:meth:`~mpstab.engines.StabilizersEngine.local_frames`).

        Args:
            observables: iterable of Pauli string labels.
            clifford_circuit: circuit made only of Clifford gates.

        Returns:
            One ``(pauli_string, sign)`` per observable, in order.
        """
        frames = self.local_frames(clifford_circuit)
        if frames is not None:
            return frames.backpropagate_many(list(observables))
        return self._tableau_many(observables, clifford_circuit)

    def _tableau_many(self, observables, clifford_circuit: Circuit) -> list:
        """:meth:`backpropagate_many` through the circuit's cached stim tableau."""
        observables = list(observables)
        if not observables:
            return []
        # Size the tableau to at least the observables: stim sizes a circuit by
        # the highest qubit any gate touches, which may be lower.
        tableau = _inverse_tableau(
            max(map(len, observables)), tuple(self.instructions(clifford_circuit))
        )
        return [conjugate(observable, tableau) for observable in observables]

    def backpropagate_at(
        self,
        observables: Sequence[str],
        breakpoints: Sequence[int],
        clifford_circuit: Circuit,
    ) -> list:
        """
        Backpropagate each observable through its own prefix of
        ``clifford_circuit`` with one stim tableau pass.

        The circuit is simulated once, a segment at a time in breakpoint order,
        and each observable is conjugated by the inverse tableau of its prefix,
        so the cost is one pass over the circuit plus one conjugation per
        observable. A circuit of one-qubit gates goes qubit by qubit instead
        (:meth:`~mpstab.engines.StabilizersEngine.local_frames`).

        Args:
            observables: Pauli string labels, one per breakpoint.
            breakpoints: for each observable, how many leading gates of
                ``clifford_circuit`` to backpropagate it through.
            clifford_circuit: circuit made only of Clifford gates.

        Returns:
            One ``(pauli_string, sign)`` per observable, in the input order.

        Raises:
            ValueError: on a breakpoint outside ``[0, len(clifford_circuit.queue)]``.
        """
        observables = list(observables)
        if not observables:
            return []
        frames = self.local_frames(clifford_circuit)
        if frames is not None:
            return frames.backpropagate_at(observables, list(breakpoints))
        instructions = self.instructions(clifford_circuit)
        width = max(clifford_circuit.nqubits, *map(len, observables))
        simulator = stim.TableauSimulator()
        simulator.do(stim.Circuit(f"I {width - 1}"))

        results = [None] * len(observables)
        # How many leading gates the simulator has applied so far, and the
        # inverse tableau of that prefix.
        n_simulated_gates, inverse_tableau = 0, None
        # Visit the observables by increasing breakpoint, so the simulator only
        # ever moves forward through the circuit.
        for observable_index in sorted(
            range(len(observables)), key=breakpoints.__getitem__
        ):
            breakpoint_index = breakpoints[observable_index]
            if not 0 <= breakpoint_index <= len(instructions):
                raise ValueError(
                    f"Breakpoint {breakpoint_index} is outside the circuit's "
                    f"{len(instructions)} gates."
                )
            if inverse_tableau is None or breakpoint_index > n_simulated_gates:
                segment = filter(None, instructions[n_simulated_gates:breakpoint_index])
                simulator.do(stim.Circuit("\n".join(segment)))
                n_simulated_gates = breakpoint_index
                # current_inverse_tableau() is U^dag for the prefix U.
                inverse_tableau = simulator.current_inverse_tableau()
            results[observable_index] = conjugate(
                observables[observable_index], inverse_tableau
            )
        return results

    def instructions(self, circuit: Circuit) -> list:
        """
        One stim instruction line per gate of ``circuit``, ``None`` for gates
        that leave the Pauli frame untouched.

        stim parses a whole program from text far faster than it appends
        instructions one call at a time, so circuits are assembled as text.

        Args:
            circuit: a qibo circuit of Clifford gates.

        Returns:
            The instruction lines, in circuit order.

        Raises:
            ValueError: on a non-Clifford rotation angle, or a gate with no stim
                equivalent. Unsupported gates fail loudly rather than being
                dropped, which would silently give a wrong Pauli frame.
        """
        return circuit_instructions(circuit)
