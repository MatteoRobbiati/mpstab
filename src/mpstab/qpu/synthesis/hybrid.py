"""
A head made of a prefix of the original circuit followed by a synthesis of the
rest.

The original circuit up to the cut is itself a head (:func:`original_head`).
Running it only up to its ``j``-th magic gate leaves the remaining rotations
dressed only by the Clifford gates after that point, so they are light, and
leaves a state whose stabilizers the synthesis can use. Deep circuits whose
Clifford part scrambles the dressed rotations are better served by such a
prefix than by synthesising the whole head; shallow ones by a short prefix or
none. :func:`original_then_extraction` tries several prefixes and keeps the
shortest head.

:class:`OriginalSynthesis` (``"original"``) runs the original circuit up to the
cut as the head, without competing with any synthesis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from mpstab.qpu.synthesis.abstract import HeadSynthesis
from mpstab.qpu.synthesis.optimize import optimize_head
from mpstab.qpu.synthesis.search import resynthesize_suffix
from mpstab.qpu.synthesis.utils import CLIFFORD_INVERSE, head_cost, qibo_gate_to_gates


def circuit_gates(clifford_queue, magic_gates, angles=None):
    """
    A partitioned circuit in the gate-list format, hashable: ``(cliffords,
    magics)`` with ``cliffords`` one gate list per Clifford gate and
    ``magics`` the ``(breakpoint, gate list)`` of every magic gate; ``None`` if
    a gate has no gate-list form.

    Args:
        angles: what to write as the angle of each magic gate, e.g. a marker
            to substitute later (default: the gates' own angles).
    """
    cliffords = []
    for gate in clifford_queue:
        converted = qibo_gate_to_gates(gate, clifford_only=True)
        if converted is None:
            return None
        cliffords.append(_frozen(converted))
    magics = []
    for index, (breakpoint_index, gate) in enumerate(magic_gates):
        angle = None if angles is None else angles[index]
        converted = qibo_gate_to_gates(gate, angle=angle)
        if converted is None:
            return None
        magics.append((breakpoint_index, _frozen(converted)))
    return tuple(cliffords), tuple(magics)


def _frozen(gates) -> tuple:
    return tuple((entry[0], tuple(entry[1]), *entry[2:]) for entry in gates)


def original_head(circuit, cut_index: int, keep=None):
    """
    The original circuit up to its ``cut_index``-th magic gate, as a head and
    its residual: the residual undoes the Clifford gates, so that ``residual .
    head |0>`` is the dressed rotations applied to ``|0>``.

    Args:
        circuit: the partitioned circuit, from :func:`circuit_gates`.
        cut_index: magic gates in the head.
        keep: indices of the magic gates to keep (``None``: all). Dropping a
            magic gate from the circuit drops its dressed rotation, so a light
            cone carries over as is.

    Returns:
        ``(head, residual, starts)``, ``starts[k]`` the position in ``head``
        where the ``k``-th magic gate begins (``None`` if dropped).
    """
    cliffords, magics = circuit
    head, clifford_gates, starts, position = [], [], [], 0
    for index in range(cut_index):
        stop = magics[index][0]
        for gates in cliffords[position:stop]:
            entries = [(name, list(qubits)) for name, qubits in gates]
            head += entries
            clifford_gates += entries
        position = max(position, stop)
        if keep is None or index in keep:
            starts.append(len(head))
            head += [
                (entry[0], list(entry[1]), *entry[2:]) for entry in magics[index][1]
            ]
        else:
            starts.append(None)
    residual = [
        (CLIFFORD_INVERSE[name], qubits) for name, qubits in reversed(clifford_gates)
    ]
    return head, residual, starts


@dataclass(frozen=True)
class OriginalSynthesis(HeadSynthesis):
    """
    The original circuit up to the cut as the head, not resynthesised: the
    device runs the circuit's own gates, the magic gates outside the light cone
    dropped, and the residual undoes their Clifford gates.

    It is chosen as is, not compared with any synthesis, e.g. for a circuit
    native to the device, whose structure the compiler handles better than a
    resynthesis of the dressed strings. It needs the circuit, not only its
    dressed rotations, so it is built by
    :meth:`~mpstab.evolutors.hqsmpo.HQSMPO.resynthesize_head` and has no
    :meth:`synthesize`. In a list of syntheses it competes with the others like
    any of them.

    Args:
        absorb: clean the head up with
            :func:`~mpstab.qpu.synthesis.optimize.optimize_head`: the Clifford
            gates with no magic gate in their future move into the residual,
            equal gates that meet cancel and one-qubit Clifford gates are
            rewritten. ``False`` runs the gates exactly as in the circuit.
    """

    absorb: bool = True

    name: ClassVar[str] = "original"

    def _synthesize(self, paulis, angles, nqubits):
        raise TypeError(
            "The original head needs the circuit, not only its dressed rotations: "
            "build it with HQSMPO(..., head_synthesis='original')."
        )

    def head(self, circuit, cut_index: int, keep=None) -> tuple:
        """
        ``(head, residual)`` of the circuit cut after its ``cut_index``-th magic
        gate, see :func:`original_head`.

        Args:
            circuit: the partitioned circuit, from :func:`circuit_gates`.
            cut_index: magic gates in the head.
            keep: indices of the magic gates to keep (``None``: all).
        """
        if cut_index == 0:
            return [], []
        head, residual, _ = original_head(circuit, cut_index, keep)
        if self.absorb:
            return optimize_head(head, residual)
        return head, residual


def original_then_extraction(
    circuit, cut_index: int, nqubits: int, splits, keep=None, **extract_options
):
    """
    The shortest ``(head, residual)`` among the original circuit up to the cut
    and the heads that run it up to its ``j``-th magic gate, ``j`` in
    ``splits``, and synthesise the rest
    (:func:`~mpstab.qpu.synthesis.search.resynthesize_suffix`).

    Args:
        circuit: the partitioned circuit, from :func:`circuit_gates`.
        cut_index: the head is the first ``cut_index`` magic gates.
        nqubits: number of qubits.
        splits: the prefix lengths, in magic gates, to try.
        keep: indices of the magic gates to keep, see :func:`original_head`.
        extract_options: forwarded to
            :func:`~mpstab.qpu.synthesis.extraction.extract`.
    """
    head, residual, starts = original_head(circuit, cut_index, keep)
    best_head, best_residual = optimize_head(head, residual)
    best = head_cost(best_head, nqubits)
    for split in sorted(set(splits)):
        if not 0 <= split < cut_index or starts[split] is None:
            continue
        candidate = resynthesize_suffix(
            head, residual, starts[split], nqubits, **extract_options
        )
        key = head_cost(candidate[0], nqubits)
        if key < best:
            best, (best_head, best_residual) = key, candidate
    return best_head, best_residual
