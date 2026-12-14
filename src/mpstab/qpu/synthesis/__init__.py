"""
Step 1 of the QPU pipeline: head synthesis.

A head of dressed Pauli rotations is turned into a hardware-native gate list
plus a pure-Clifford residual applied last::

    target = U(residual) . U(head)
    <target|O|target> = <head 0| residual^dag . O . residual |head 0>

The residual is therefore reabsorbed into the observable by the model's
stabilizers engine, which backpropagates the observable through the residual
circuit, never with dense matrices.

A synthesiser is a :class:`~mpstab.qpu.synthesis.abstract.HeadSynthesis`
holding its own options. The head runs on ``|0...0>`` and only the state it
prepares matters, which the synthesisers use. Five are available:

- :class:`~mpstab.qpu.synthesis.extraction.ExtractionSynthesis`: Clifford
  extraction aware of the input state, dependency-free and connectivity-aware.
- :class:`~mpstab.qpu.synthesis.search.SearchSynthesis`: spends a time budget
  on a beam search and on resynthesising suffixes of the best head.
- :class:`~mpstab.qpu.synthesis.rustiq.RustiqSynthesis`: rustiq's Pauli-network
  synthesis (optional dependency, needed only when synthesising).
- :class:`~mpstab.qpu.synthesis.cnot_ladder.CnotLadderSynthesis`: the textbook
  decomposition, with an identity residual.
- :class:`~mpstab.qpu.synthesis.hybrid.OriginalSynthesis`: no synthesis, the
  original circuit up to the cut.

Every head but the CNOT ladder's is cleaned up by
:func:`~mpstab.qpu.synthesis.optimize.optimize_head`.
:mod:`~mpstab.qpu.synthesis.hybrid` builds the heads that run a prefix of the
original circuit and synthesise the rest.

``synthesize(paulis, angles)`` returns ``(head, residual_gates)``, both in the
gate-list format of :mod:`~mpstab.qpu.synthesis.utils`.
"""

from mpstab.qpu.synthesis.abstract import HeadSynthesis
from mpstab.qpu.synthesis.cnot_ladder import CnotLadderSynthesis
from mpstab.qpu.synthesis.extraction import ExtractionSynthesis
from mpstab.qpu.synthesis.hybrid import OriginalSynthesis
from mpstab.qpu.synthesis.rustiq import RustiqSynthesis
from mpstab.qpu.synthesis.search import SearchSynthesis
from mpstab.qpu.synthesis.utils import (
    count_two_qubit_gates,
    head_to_qibo_circuit,
    two_qubit_depth,
)

#: The synthesisers by name, for the string shorthand of :func:`resolve_synthesis`.
SYNTHESES = {
    cls.name: cls
    for cls in (
        RustiqSynthesis,
        ExtractionSynthesis,
        CnotLadderSynthesis,
        SearchSynthesis,
        OriginalSynthesis,
    )
}


def resolve_synthesis(synthesis) -> HeadSynthesis:
    """
    A :class:`~mpstab.qpu.synthesis.abstract.HeadSynthesis` from either an
    instance, returned as is, or its name, giving the default options.

    Raises:
        ValueError: on an unknown name.
    """
    if isinstance(synthesis, HeadSynthesis):
        return synthesis
    if synthesis not in SYNTHESES:
        raise ValueError(
            f"Unknown head synthesis {synthesis!r}, expected a HeadSynthesis or "
            f"one of {tuple(SYNTHESES)}."
        )
    return SYNTHESES[synthesis]()


__all__ = [
    "CnotLadderSynthesis",
    "ExtractionSynthesis",
    "HeadSynthesis",
    "OriginalSynthesis",
    "RustiqSynthesis",
    "SearchSynthesis",
    "count_two_qubit_gates",
    "head_to_qibo_circuit",
    "resolve_synthesis",
    "two_qubit_depth",
]
