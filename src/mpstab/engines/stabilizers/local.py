"""Backpropagation through a Clifford circuit of one-qubit gates only.

Such a circuit is a product of independent one-qubit Cliffords, so it maps a
Pauli string letter by letter. :class:`LocalFrames` tracks, for every qubit,
where the gates so far send each of ``I, X, Y, Z``: a gate costs ``O(1)`` and a
string ``O(n)`` array work, with no ``n``-qubit tableau. Any stabilizers engine
gets it through :meth:`~mpstab.engines.StabilizersEngine.local_frames`, which
reads each gate's action off the engine's own :meth:`backpropagate`.
"""

from typing import List, Sequence, Tuple

import numpy as np

LETTERS = "IXYZ"
_CODE = np.zeros(256, dtype=np.int64)
for _index, _letter in enumerate(LETTERS):
    _CODE[ord(_letter)] = _index
_LETTER_BYTES = np.frombuffer(LETTERS.encode("ascii"), dtype=np.uint8)

#: How one gate acts on its qubit: ``g^dag P g = signs[P] * letters[P]``,
#: letters and signs indexed by ``I, X, Y, Z``.
GateTable = Tuple[np.ndarray, np.ndarray]


class LocalFrames:
    """
    Backpropagation through a circuit of one-qubit Clifford gates.

    Args:
        nqubits: width of the circuit.
        steps: per gate of the circuit, in order, the ``(qubit, table)`` it
            applies, ``table`` a :data:`GateTable`.
    """

    def __init__(self, nqubits: int, steps: List[Tuple[int, GateTable]]):
        self.nqubits = nqubits
        self.steps = steps

    def _fresh(self):
        return np.tile(np.arange(4), (self.nqubits, 1)), np.ones(
            (self.nqubits, 4), dtype=np.int64
        )

    @staticmethod
    def _apply(letters, signs, step):
        qubit, (gate_letters, gate_signs) = step
        signs[qubit] = gate_signs * signs[qubit][gate_letters]
        letters[qubit] = letters[qubit][gate_letters]

    def _dress(self, letters, signs, pauli: str) -> Tuple[str, int]:
        codes = _CODE[np.frombuffer(pauli.encode("ascii"), dtype=np.uint8)]
        sites = np.arange(len(codes))
        images = letters[sites, codes]
        sign = int(np.prod(signs[sites, codes]))
        return _LETTER_BYTES[images].tobytes().decode("ascii"), sign

    def backpropagate_many(self, observables: Sequence[str]) -> list:
        """``U^dag P U`` for every observable, ``U`` the whole circuit."""
        letters, signs = self._fresh()
        for step in self.steps:
            self._apply(letters, signs, step)
        return [self._dress(letters, signs, pauli) for pauli in observables]

    def backpropagate_at(
        self, observables: Sequence[str], breakpoints: Sequence[int]
    ) -> list:
        """``U_k^dag P U_k`` for every observable, ``U_k`` its prefix of gates."""
        for breakpoint_index in breakpoints:
            if not 0 <= breakpoint_index <= len(self.steps):
                raise ValueError(
                    f"Breakpoint {breakpoint_index} is outside the circuit's "
                    f"{len(self.steps)} gates."
                )
        letters, signs = self._fresh()
        results = [None] * len(observables)
        simulated = 0
        for index in sorted(range(len(observables)), key=breakpoints.__getitem__):
            for step in self.steps[simulated : breakpoints[index]]:
                self._apply(letters, signs, step)
            simulated = max(simulated, breakpoints[index])
            results[index] = self._dress(letters, signs, observables[index])
        return results
