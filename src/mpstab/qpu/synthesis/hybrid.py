"""
A head made of a prefix of the original circuit followed by a synthesis of the
rest.

Running the original circuit up to its ``j``-th magic gate leaves the
remaining rotations dressed only by the Clifford gates after that point, so
they are light, and leaves a state whose stabilizers the synthesis can use.
Deep circuits whose Clifford part scrambles the dressed rotations are better
served by such a prefix than by synthesising the whole head; shallow ones by a
short prefix or none. :func:`original_then_extraction` tries several prefixes
and keeps the shortest head.
"""

from __future__ import annotations

from mpstab.qpu.synthesis.extraction import extract
from mpstab.qpu.synthesis.optimize import optimize_head
from mpstab.qpu.synthesis.stabilizers import StabilizerGroup, apply_named_gate
from mpstab.qpu.synthesis.utils import (
    CLIFFORD_INVERSE,
    PauliImage,
    head_cost,
    qibo_gate_to_gates,
)


def circuit_gates(clifford_queue, magic_gates):
    """
    A partitioned circuit in the gate-list format, hashable: ``(cliffords,
    magics)`` with ``cliffords`` one gate list per Clifford gate and
    ``magics`` the ``(breakpoint, gate list)`` of every magic gate; ``None`` if
    a gate has no gate-list form.
    """
    cliffords = []
    for gate in clifford_queue:
        converted = qibo_gate_to_gates(gate, clifford_only=True)
        if converted is None:
            return None
        cliffords.append(_frozen(converted))
    magics = []
    for breakpoint_index, gate in magic_gates:
        converted = qibo_gate_to_gates(gate)
        if converted is None:
            return None
        magics.append((breakpoint_index, _frozen(converted)))
    return tuple(cliffords), tuple(magics)


def _frozen(gates) -> tuple:
    return tuple((entry[0], tuple(entry[1]), *entry[2:]) for entry in gates)


def _prefix(circuit, split, cut_index):
    """
    The circuit before its ``split``-th magic gate (all of it up to the last
    head rotation if ``split == cut_index``), as a gate list, and its Clifford
    gates alone.
    """
    cliffords, magics = circuit
    end = magics[split][0] if split < cut_index else magics[cut_index - 1][0]
    head, clifford_gates, position = [], [], 0
    for index in range(split + 1):
        stop = magics[index][0] if index < split else end
        for gates in cliffords[position:stop]:
            head += [(name, list(qubits)) for name, qubits in gates]
            clifford_gates += [(name, list(qubits)) for name, qubits in gates]
        position = max(position, stop)
        if index < split:
            head += [
                (entry[0], list(entry[1]), *entry[2:]) for entry in magics[index][1]
            ]
    return head, clifford_gates


def original_then_extraction(
    circuit,
    dressed,
    cut_index: int,
    nqubits: int,
    splits,
    **extract_options,
):
    """
    The shortest ``(head, residual, split)`` over the prefixes of ``splits``.

    Args:
        circuit: the partitioned circuit, from :func:`circuit_gates`.
        dressed: the dressed ``(generator, angle)`` of every magic gate.
        cut_index: the head is the first ``cut_index`` rotations.
        nqubits: number of qubits.
        splits: the prefix lengths, in magic gates, to try.
        extract_options: forwarded to
            :func:`~mpstab.qpu.synthesis.extraction.extract`.

    Returns:
        ``None`` if no split is in ``(0, cut_index]``.
    """
    best = None
    for split in sorted(set(splits)):
        if not 0 < split <= cut_index:
            continue
        head, cliffords = _prefix(circuit, split, cut_index)
        group = StabilizerGroup(nqubits)
        for entry in head:
            if len(entry) == 3:
                code = "IXZY".index(entry[0][1])
                group.apply_rotation(entry[1][0], code)
            else:
                apply_named_gate(group, entry[0], entry[1])
        paulis, angles = [], []
        for generator, angle in dressed[split:cut_index]:
            image = PauliImage(generator)
            for name, qubits in cliffords:
                image.after(name, qubits)
            paulis.append(str(image))
            angles.append(float(angle) * image.sign)
        rest, residual = (
            extract(paulis, angles, nqubits, stabilizers=group, **extract_options)
            if paulis
            else ([], [])
        )
        undo = [
            (CLIFFORD_INVERSE[name], qubits) for name, qubits in reversed(cliffords)
        ]
        candidate_head, candidate_residual = optimize_head(head + rest, residual + undo)
        key = head_cost(candidate_head, nqubits)
        if best is None or key < best[0]:
            best = (key, candidate_head, candidate_residual, split)
    return None if best is None else best[1:]
