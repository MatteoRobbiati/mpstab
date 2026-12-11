"""
The stabilizer group a head's state is known to have, kept as Pauli generators
on Python-int bit masks, for the state-aware synthesis.

A Pauli is ``(x, z, sign)``, bit ``q`` of ``x`` (``z``) set when it has an
``X`` or ``Y`` (``Z`` or ``Y``) on qubit ``q``, ``Y`` being the Hermitian one.
"""

from __future__ import annotations

from mpstab.pauli import SYMPLECTIC_CODES, SYMPLECTIC_LABELS
from mpstab.qpu.synthesis.paulis import PAIR_IMAGE, PAIR_SIGN
from mpstab.qpu.synthesis.utils import CLIFFORD_CONJUGATION


def multiply(first, second):
    """The product of two commuting Paulis ``(x, z, sign)``."""
    x1, z1, s1 = first
    x2, z2, s2 = second
    x, z = x1 ^ x2, z1 ^ z2
    exponent = (
        (x1 & z1).bit_count()
        + (x2 & z2).bit_count()
        + 2 * (z1 & x2).bit_count()
        - (x & z).bit_count()
    ) % 4
    return x, z, s1 * s2 * (1 if exponent == 0 else -1)


def anticommute(first, second) -> bool:
    """Whether two Paulis ``(x, z, sign)`` anticommute."""
    return bool(
        ((first[0] & second[1]).bit_count() + (first[1] & second[0]).bit_count()) & 1
    )


def _code(pauli, q):
    return ((pauli[0] >> q) & 1) | (((pauli[1] >> q) & 1) << 1)


def _with_code(pauli, q, code):
    bit = 1 << q
    x = (pauli[0] & ~bit) | (bit if code & 1 else 0)
    z = (pauli[1] & ~bit) | (bit if code & 2 else 0)
    return x, z, pauli[2]


class StabilizerGroup:
    """
    Generators of a group of Paulis the current state is a ``+1`` eigenstate
    of, with :attr:`local` the single-qubit elements: ``local[q]`` is
    ``(code, sign)`` when ``sign * P_q`` is in the group, else ``None``.
    """

    def __init__(self, nqubits: int, generators=None):
        self.nqubits = nqubits
        if generators is None:  # |0...0>
            generators = [(0, 1 << q, 1) for q in range(nqubits)]
        self.generators = list(generators)
        self.local = [None] * nqubits
        for q in range(nqubits):
            self._update_local(q)

    def copy(self):
        other = StabilizerGroup.__new__(StabilizerGroup)
        other.nqubits = self.nqubits
        other.generators = list(self.generators)
        other.local = list(self.local)
        return other

    # ------------------------------------------------------------ evolution
    def apply_controlled_pauli(self, g, a, b):
        """The state went through the controlled Pauli ``g`` on ``(a, b)``."""
        updated = []
        for pauli in self.generators:
            pair = _code(pauli, a) + 4 * _code(pauli, b)
            if pair:
                image = int(PAIR_IMAGE[g, pair])
                pauli = _with_code(_with_code(pauli, a, image & 3), b, image >> 2)
                pauli = (pauli[0], pauli[1], pauli[2] * int(PAIR_SIGN[g, pair]))
            updated.append(pauli)
        self.generators = updated
        self._update_local(a)
        self._update_local(b)

    def apply_rotation(self, q, code):
        """The state went through a (non-Clifford) rotation about ``code`` on ``q``."""
        axis = (code & 1) << q, ((code >> 1) & 1) << q, 1
        anti = [i for i, g in enumerate(self.generators) if anticommute(g, axis)]
        if anti:
            pivot = self.generators[anti[0]]
            for i in anti[1:]:
                self.generators[i] = multiply(self.generators[i], pivot)
            del self.generators[anti[0]]
        self.local[q] = None

    # ------------------------------------------------------------- queries
    def _update_local(self, q):
        """Find whether the group has a single-qubit element on ``q``."""
        bit = 1 << q
        rest = ~bit
        rows = list(self.generators)
        # Gaussian elimination on every bit but qubit q's
        width = self.nqubits
        pivot_row = 0
        for column in range(2 * width):
            qubit, part = column % width, column // width
            if qubit == q:
                continue
            mask = 1 << qubit
            for r in range(pivot_row, len(rows)):
                if rows[r][part] & mask:
                    rows[pivot_row], rows[r] = rows[r], rows[pivot_row]
                    for other in range(len(rows)):
                        if other != pivot_row and rows[other][part] & mask:
                            rows[other] = multiply(rows[other], rows[pivot_row])
                    pivot_row += 1
                    break
        self.local[q] = None
        for x, z, sign in rows[pivot_row:]:
            if (x | z) & rest:
                continue
            code = ((x >> q) & 1) | (((z >> q) & 1) << 1)
            if code:
                self.local[q] = (code, sign)
                return

    def reduce(self, pauli):
        """
        ``(reduced, sign)``: a lighter Pauli acting on the state as ``pauli``
        does, found by multiplying in commuting group elements greedily.
        """
        anti = [g for g in self.generators if anticommute(g, pauli)]
        commuting = [g for g in self.generators if not anticommute(g, pauli)]
        if anti:
            commuting += [multiply(g, anti[0]) for g in anti[1:]]
        current = pauli
        weight = (current[0] | current[1]).bit_count()
        improved = True
        while improved and weight:
            improved = False
            for g in commuting:
                candidate = multiply(current, g)
                w = (candidate[0] | candidate[1]).bit_count()
                if w < weight:
                    current, weight, improved = candidate, w, True
        return current


def input_stabilizers(nqubits: int, state_aware: bool = True) -> StabilizerGroup:
    """What a synthesis knows of its input: ``|0...0>``, or nothing."""
    return StabilizerGroup(nqubits, None if state_aware else [])


def _label(pauli, q):
    return SYMPLECTIC_LABELS[_code(pauli, q)]


def apply_named_gate(group: StabilizerGroup, name: str, qubits) -> None:
    """The state of ``group`` went through the Clifford gate ``name`` on ``qubits``."""
    table = CLIFFORD_CONJUGATION[name]
    updated = []
    for pauli in group.generators:
        local = "".join(_label(pauli, q) for q in qubits)
        if local.strip("I"):
            image, sign = table[local]
            for q, label in zip(qubits, image):
                pauli = _with_code(pauli, q, SYMPLECTIC_CODES[label])
            pauli = (pauli[0], pauli[1], pauli[2] * sign)
        updated.append(pauli)
    group.generators = updated
    for q in qubits:
        group._update_local(q)
