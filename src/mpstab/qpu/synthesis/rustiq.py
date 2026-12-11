"""
Head synthesis with rustiq's Pauli-network synthesis, which cancels gates across
rotations.

``rustiq`` is optional and not on PyPI: this module imports without it, and
synthesising raises an ``ImportError`` with the install hint
``pip install git+https://github.com/smartiel/rustiq.git``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

from mpstab.qpu.synthesis.abstract import HeadSynthesis
from mpstab.qpu.synthesis.utils import place_rotations

#: The inverse of each gate a rustiq skeleton is made of.
_INVERSE = {
    "CNOT": "CNOT",
    "CZ": "CZ",
    "H": "H",
    "S": "Sd",
    "Sd": "S",
    "SqrtX": "SqrtXd",
    "SqrtXd": "SqrtX",
}

try:
    from rustiq import Metric, pauli_network_synthesis
except ImportError:  # optional dependency
    Metric = pauli_network_synthesis = None


def _require_rustiq(synthesis=pauli_network_synthesis):
    """
    Raise an ``ImportError`` with the install hint if rustiq is missing, i.e.
    if ``synthesis``, rustiq's ``pauli_network_synthesis`` as the guarded
    import left it, is ``None``.
    """
    if synthesis is None:
        raise ImportError(
            "rustiq is required for Pauli-network resynthesis. Install it with: "
            "pip install git+https://github.com/smartiel/rustiq.git"
        )


@dataclass(frozen=True)
class RustiqSynthesis(HeadSynthesis):
    """
    rustiq's Pauli-network synthesis, which cancels gates across rotations.

    ``rustiq.pauli_network_synthesis`` (with ``fix_clifford=False``) returns a
    Clifford skeleton into which the rotations are placed. The head is the
    skeleton with its rotations; the residual undoes the skeleton's Clifford,
    its gates inverted in reverse order.

    Args:
        metric: what rustiq minimises, ``"count"`` or ``"depth"``.
        preserve_order: keep the (non-commuting) rotation order.
        nshuffles: qubit-ordering shuffles rustiq tries, keeping the best.
        state_aware: let the head clean-up use that the head starts from
            ``|0...0>``.
    """

    metric: str = "count"
    preserve_order: bool = True
    nshuffles: int = 0
    state_aware: bool = True

    name: ClassVar[str] = "rustiq"

    def synthesize(self, paulis, angles, nqubits=None):
        _require_rustiq()  # fail with the install hint even on an empty head
        return super().synthesize(paulis, angles, nqubits)

    def _synthesize(self, paulis, angles, nqubits):
        _require_rustiq()
        metric = Metric(self.metric)
        skeleton = pauli_network_synthesis(
            paulis, metric, self.preserve_order, self.nshuffles, fix_clifford=False
        )
        head = place_rotations(skeleton, paulis, angles, nqubits)
        residual = [(_INVERSE[name], qubits) for name, qubits in reversed(skeleton)]
        return head, residual
