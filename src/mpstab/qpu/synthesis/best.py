"""Head synthesis by a portfolio: run several synthesisers, keep the shortest head."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import ClassVar

from mpstab.qpu.synthesis.abstract import HeadSynthesis
from mpstab.qpu.synthesis.extraction import ExtractionSynthesis
from mpstab.qpu.synthesis.rustiq import RustiqSynthesis
from mpstab.qpu.synthesis.utils import head_cost


@dataclass(frozen=True)
class BestSynthesis(HeadSynthesis):
    """
    Run every synthesiser of ``candidates`` and keep the head with the fewest
    two-qubit gates, then the lowest two-qubit depth, then the fewest gates.
    A candidate whose optional dependency is missing is skipped.

    Args:
        candidates: the synthesisers to try. By default extraction, as is and
            with many more restarts, and rustiq with qubit shuffles for both of
            its metrics; it is never worse than any of them.
    """

    candidates: tuple = field(
        default=(
            ExtractionSynthesis(),
            ExtractionSynthesis(restarts=32, seed=1),
            RustiqSynthesis(metric="count", nshuffles=20),
            RustiqSynthesis(metric="depth", nshuffles=20),
        )
    )

    name: ClassVar[str] = "best"

    def _synthesize(self, paulis, angles, nqubits):
        best = None
        for candidate in self.candidates:
            try:
                head, residual = candidate.synthesize(paulis, angles, nqubits)
            except ImportError:
                continue
            key = head_cost(head, nqubits)
            if best is None or key < best[0]:
                best = (key, head, residual)
        if best is None:
            raise ImportError("No candidate of the BestSynthesis could run.")
        return best[1], best[2]
