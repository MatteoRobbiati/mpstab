"""
The measurement frame of a Clifford: what a computational-basis measurement of
``U |phi>`` needs from ``U``.

Every Clifford splits as ``U = F1 . H_T . F2``, with ``F1`` and ``F2`` free of
Hadamards (CNOT, CZ, S and Paulis) and ``H_T`` a layer of Hadamards on a subset
``T`` of the qubits (Bravyi and Maslov, the Bruhat decomposition). A
computational-basis measurement does not see ``F1``: it maps every basis state
to one basis state, ``F1 |z> = phase |A z + b>``, so its CZ and S only add
phases, which no probability sees, and its CNOTs and Paulis only relabel the
outcome. Sampling ``U |phi>`` is therefore sampling ``R |phi>``, ``R = H_T F2``,
and relabelling every bitstring ``z`` as ``x = A z + b`` (mod 2).

The split needs only the measured Paulis pulled back through ``U``, ``U^dag
Z_j U``, which a stabilizers engine computes in one pass; the rest is linear
algebra over GF(2) and the conjugation of Paulis through the frame's own short
layers (:mod:`.conjugation`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mpstab.engines.stabilizers._core.conjugation import (
    backpropagate_through,
    pauli_bits,
)
from mpstab.gf2 import gf2_matmul, row_reduce

HALF_PI = np.pi / 2


def _letters(nqubits: int, letters: dict) -> str:
    """The Pauli string with ``letters[q]`` on qubit ``q`` and ``I`` elsewhere."""
    chars = ["I"] * nqubits
    for qubit, letter in letters.items():
        chars[qubit] = letter
    return "".join(chars)


def _controlled_pauli_rotations(control: int, letters: dict, nqubits: int) -> list:
    """
    The controlled Pauli string ``P`` of ``letters``, applied when ``control``
    is ``|1>``, as three Pauli rotations.

    ``(1 - Z_c)/2`` projects the control on ``|1>`` and ``(1 - P)/2`` on the
    ``-1`` eigenspace of ``P``, so ``exp(i pi/4 (1 - Z_c)(1 - P))`` is ``P``
    on ``|1>`` and the identity on ``|0>``. Expanded, it is a rotation about
    ``Z_c``, one about ``P`` and one about ``Z_c P``, up to a global phase. A
    CNOT is the case of one ``X``, a CZ that of one ``Z``; every CNOT from one
    control, or every CZ from one vertex, is a single string, so three
    rotations whatever the number of targets.

    Args:
        control: the control qubit.
        letters: the Pauli letter of each target qubit.
        nqubits: width of the generators.

    Returns:
        ``(generator, angle)`` pairs, in the order applied.
    """
    return [
        (_letters(nqubits, {control: "Z"}), HALF_PI),
        (_letters(nqubits, letters), HALF_PI),
        (_letters(nqubits, {**letters, control: "Z"}), -HALF_PI),
    ]


@dataclass
class MeasurementFrame:
    """
    The split ``U = F1 . R``, ``R = H_T F2``, of a Clifford ``U`` for a
    computational-basis measurement of ``U |phi>``.

    Attributes:
        nqubits: width of ``U``.
        hadamard_qubits: the subset ``T`` of qubits with a Hadamard.
        split_inverse: ``R^dag`` as ``(name, qubits)`` gates in the order a
            circuit runs them (``H`` on ``T``, then ``S`` and ``CZ``, then
            ``CNOT``), as :func:`~.conjugation.backpropagate_through` takes
            them.
        rotations: ``(generator, angle)`` Pauli rotations, ``exp(-i angle/2
            generator)``, that apply ``R`` to any state, in order.
        n_cnots: CNOTs in ``F2``.
        n_controlled_z: CZ gates in ``F2``.
        relabel_matrix: the invertible matrix ``A`` over GF(2) with
            ``x = A z + b``.
        relabel_offset: the bit vector ``b``.
    """

    nqubits: int
    hadamard_qubits: list
    split_inverse: list
    rotations: list
    n_cnots: int
    n_controlled_z: int
    relabel_matrix: np.ndarray
    relabel_offset: np.ndarray

    def replayed(self, rotations) -> list:
        """
        The rotations about ``R P R^dag`` for rotations about ``P``.

        With ``|phi> = prod_k exp(-i theta_k/2 P_k) |0>``, ``R |phi> = prod_k
        exp(-i theta_k/2 R P_k R^dag) R |0>``, and ``R |0>`` is ``|+>`` on
        :attr:`hadamard_qubits` and ``|0>`` elsewhere: the measured state is a
        replay of the conjugated rotations from a product state.

        Args:
            rotations: ``(generator, angle)`` pairs.

        Returns:
            The conjugated ``(generator, angle)`` pairs, in the same order, a
            sign of the conjugated generator moved into its angle.
        """
        rotations = list(rotations)
        conjugated = backpropagate_through(
            [generator for generator, _ in rotations],
            np.ones(len(rotations), dtype=np.int64),
            self.split_inverse,
        )
        return [
            (generator, sign * angle)
            for (generator, sign), (_, angle) in zip(conjugated, rotations)
        ]

    def relabel(self, bitstrings: np.ndarray) -> np.ndarray:
        """Map sampled ``z`` rows to the circuit's outcomes ``x = A z + b``."""
        return gf2_matmul(bitstrings, self.relabel_matrix.T) ^ self.relabel_offset


def _sign_bits(measured: list) -> np.ndarray:
    return np.array([sign < 0 for _, sign in measured], dtype=np.uint8)


def split_measured(measured: list) -> MeasurementFrame:
    """
    The measurement frame of ``U`` from its pulled-back measured Paulis.

    The measured qubits pull back to the commuting Paulis ``U^dag Z_j U`` on
    ``|phi>``. Row reduction of their X parts picks ``T``, the pivots: ``r``
    of them carry independent X parts, the other ``n - r`` are Z strings and
    commute with the measurement of ``|phi>`` as it is. CNOTs from each pivot
    to the rest of its row's support (``L``) leave the X parts on ``T`` alone,
    so the pulled-back group becomes that of a graph state on ``T`` and basis
    states elsewhere: generators ``X_j Z^{W_j}`` on ``T``, with ``W``
    symmetric, and ``Z_k`` off it. CZ on the off-diagonal of ``W`` and S on
    its diagonal (``D``) prepare that group from ``X_T``, so ``R = H_T D^dag
    L`` maps the measured group onto the pulled-back one, and ``F1 = U R^dag``
    maps Z strings to Z strings: it is free of Hadamards.

    ``W`` is dense for a scrambling ``U``, ``|T|^2 / 4`` CZs, but the CNOTs of
    one pivot and the CZs of one vertex are each one controlled Pauli string
    (:func:`_controlled_pauli_rotations`), so ``R`` is at most nine rotations
    per qubit of ``T``.

    ``F1`` sends ``|z>`` to ``|A z + b>`` up to a phase, so ``F1^dag Z_j F1 =
    (-1)^{b_j} Z^{A_j}``: row ``j`` of ``A`` and bit ``j`` of ``b`` are read
    off the measured Paulis pulled back through ``F1``.

    Args:
        measured: the ``(pauli, sign)`` pulled back from each measured qubit,
            in qubit order.

    Returns:
        The :class:`MeasurementFrame` of ``U``.

    Raises:
        RuntimeError: if the split fails its own checks.
    """
    nqubits = len(measured)
    paulis = [pauli for pauli, _ in measured]
    signs = np.array([sign for _, sign in measured], dtype=np.int64)
    x_bits, _ = pauli_bits(paulis)
    reduced, hadamard_qubits = row_reduce(x_bits, range(nqubits))

    # L: from each pivot, a CNOT onto every other qubit of its row. The
    # targets are never pivots and the controls always are, so they commute
    # and L is its own inverse.
    cnot_targets = {
        pivot: [
            int(target) for target in np.flatnonzero(reduced[row]) if target != pivot
        ]
        for row, pivot in enumerate(hadamard_qubits)
    }
    cnots = [
        ("CNOT", (pivot, target))
        for pivot, targets in cnot_targets.items()
        for target in targets
    ]

    # The pulled-back group after L, that of U L^dag = U L.
    after = backpropagate_through(paulis, signs, cnots)
    x_after, z_after = pauli_bits([pauli for pauli, _ in after])
    on_hadamards = set(hadamard_qubits)
    others = [qubit for qubit in range(nqubits) if qubit not in on_hadamards]
    order = list(hadamard_qubits) + [nqubits + qubit for qubit in others]
    order += [column for column in range(2 * nqubits) if column not in set(order)]
    group, pivots = row_reduce(np.hstack([x_after, z_after]), order)
    if (
        pivots[: len(hadamard_qubits)] != list(hadamard_qubits)
        or len(pivots) != nqubits
    ):
        raise RuntimeError("the CNOT layer did not localize the X parts on T")
    adjacency = group[: len(hadamard_qubits), nqubits:][:, hadamard_qubits]
    if not np.array_equal(adjacency, adjacency.T):
        raise RuntimeError("the graph-state adjacency is not symmetric")

    # R = H_T . D^dag . L as Pauli rotations, and R^dag = L . D . H_T as
    # gates, H_T first. The CNOTs of one pivot, and the CZs of one vertex, are
    # one controlled Pauli string: three rotations each, not three per gate.
    rotations = []
    for pivot, targets in cnot_targets.items():
        if targets:
            rotations += _controlled_pauli_rotations(
                pivot, dict.fromkeys(targets, "X"), nqubits
            )
    split_inverse = [("H", (qubit,)) for qubit in hadamard_qubits]
    n_controlled_z = 0
    for i, first in enumerate(hadamard_qubits):
        if adjacency[i, i]:
            split_inverse.append(("S", (first,)))
            rotations.append((_letters(nqubits, {first: "Z"}), -HALF_PI))
        neighbours = [
            hadamard_qubits[j] for j in np.flatnonzero(adjacency[i, i + 1 :]) + i + 1
        ]
        if neighbours:
            n_controlled_z += len(neighbours)
            split_inverse += [("CZ", (first, second)) for second in neighbours]
            rotations += _controlled_pauli_rotations(
                first, dict.fromkeys(neighbours, "Z"), nqubits
            )
    split_inverse += cnots
    for qubit in hadamard_qubits:
        # H = X . exp(-i pi/4 Y), up to a phase.
        rotations.append((_letters(nqubits, {qubit: "Y"}), HALF_PI))
        rotations.append((_letters(nqubits, {qubit: "X"}), np.pi))

    # F1 = U R^dag must map Z strings to Z strings.
    relabelled = backpropagate_through(paulis, signs, split_inverse)
    relabel_x, relabel_z = pauli_bits([pauli for pauli, _ in relabelled])
    if relabel_x.any():
        raise RuntimeError("F1 = U R^dag is not free of Hadamards")
    return MeasurementFrame(
        nqubits=nqubits,
        hadamard_qubits=[int(qubit) for qubit in hadamard_qubits],
        split_inverse=split_inverse,
        rotations=rotations,
        n_cnots=len(cnots),
        n_controlled_z=n_controlled_z,
        relabel_matrix=relabel_z,
        relabel_offset=_sign_bits(relabelled),
    )
