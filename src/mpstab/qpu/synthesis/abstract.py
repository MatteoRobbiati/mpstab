"""The interface every head synthesiser implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import ClassVar

from mpstab.qpu.synthesis.optimize import optimize_head


class HeadSynthesis(ABC):
    """
    How a head of dressed Pauli rotations becomes a runnable gate list plus a
    pure-Clifford residual, applied last.

    Subclasses are frozen dataclasses holding their own options, so an instance
    is hashable and :meth:`~mpstab.evolutors.hqsmpo.HQSMPO.resynthesize_head`
    can cache resyntheses on it. They implement :meth:`_synthesize`.
    """

    #: Short name, reported as
    #: :attr:`~mpstab.evolutors.hqsmpo.ResynthesizedHead.method`.
    name: ClassVar[str]

    #: Whether :meth:`synthesize` cleans the head up with
    #: :func:`~mpstab.qpu.synthesis.optimize.optimize_head`.
    optimize: ClassVar[bool] = True

    #: Whether the synthesis uses that the head starts from ``|0...0>``. The
    #: syntheses that can do without it make this an option: off, head and
    #: residual are the unitary of the rotations, valid on any input state.
    state_aware: ClassVar[bool] = True

    def synthesize(
        self, paulis: list[str], angles: list[float], nqubits: int | None = None
    ) -> tuple:
        """
        Synthesise the rotations ``exp(-i angle P / 2)``, in order, on
        ``|0...0>``: the head followed by the residual prepares the same state
        as the rotations, not necessarily the same unitary (the same unitary
        with :attr:`state_aware` off). The head is then cleaned up by
        :func:`~mpstab.qpu.synthesis.optimize.optimize_head`, unless
        :attr:`optimize` is off.

        Args:
            paulis: dressed Pauli axis strings (qubit-0-leftmost), in circuit
                order.
            angles: matching rotation angles.
            nqubits: circuit width; defaults to the width of the strings, and
                sizes the residual of an empty head.

        Returns:
            ``(head, residual_gates)``: the head and the Clifford residual, as
            gate lists in the format of :mod:`~mpstab.qpu.synthesis.utils`.
            :func:`~mpstab.qpu.synthesis.utils.head_to_qibo_circuit` turns
            either into a qibo circuit; the residual's circuit is what a
            stabilizers engine conjugates observables through.
        """
        paulis, angles = list(paulis), list(angles)
        if nqubits is None:
            nqubits = len(paulis[0]) if paulis else 0
        if not paulis:
            return [], []
        head, residual = self._synthesize(paulis, angles, nqubits)
        if not self.optimize:
            return head, list(residual)
        return optimize_head(head, residual, self.state_aware)

    @abstractmethod
    def _synthesize(self, paulis: list[str], angles: list[float], nqubits: int):
        """``(head, residual_gates)`` for a non-empty head."""
