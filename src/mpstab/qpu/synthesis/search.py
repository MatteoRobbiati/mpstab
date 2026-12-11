"""
Improving a head by resynthesising its suffixes, a fixed number of times.

Any head with its residual, run on ``|0...0>``, can be cut after any of its
gates. The gates after the cut, followed by the residual, are a Clifford circuit
with rotations in it: pushing its Clifford gates to the end turns it into Pauli
rotations, in the frame of the cut, followed by a Clifford that joins the
residual. Those rotations can be synthesised again
(:func:`~mpstab.qpu.synthesis.extraction.extract`), from the stabilizers of the
state the prefix prepares, and the new head kept if it is cheaper
(:func:`resynthesize_suffix`). :func:`improve` repeats this on random cuts and
settings, a fixed number of iterations: a large-neighbourhood search that never
makes a head worse and, for a given seed, always finds the same head.
"""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from mpstab.pauli import SYMPLECTIC_CODES, SYMPLECTIC_LABELS
from mpstab.qpu.synthesis.abstract import HeadSynthesis
from mpstab.qpu.synthesis.blocks import consolidate_blocks
from mpstab.qpu.synthesis.extraction import connectivity_distances, extract
from mpstab.qpu.synthesis.optimize import optimize_head
from mpstab.qpu.synthesis.stabilizers import (
    StabilizerGroup,
    apply_named_gate,
    input_stabilizers,
)
from mpstab.qpu.synthesis.utils import (
    CLIFFORD_CONJUGATION,
    CLIFFORD_INVERSE,
    SymbolicAngle,
    count_two_qubit_gates,
    head_cost,
)


def _tables():
    """
    ``{name: (image, sign)}``: how each Clifford gate conjugates the Pauli
    codes on its qubits (``code_a + 4 * code_b`` for two qubits).
    """
    tables = {}
    for name, table in CLIFFORD_CONJUGATION.items():
        width = len(next(iter(table)))
        image = np.zeros(4**width, dtype=np.int64)
        sign = np.ones(4**width, dtype=np.int64)
        for local, (target, s) in table.items():
            source = sum(SYMPLECTIC_CODES[c] * 4**k for k, c in enumerate(local))
            image[source] = sum(
                SYMPLECTIC_CODES[c] * 4**k for k, c in enumerate(target)
            )
            sign[source] = s
        tables[name] = (image, sign)
    return tables


_TABLES = _tables()


def _conjugate(codes, signs, name, qubits):
    """``P -> U P U^dag`` for the gate ``U`` named ``name``, on every row."""
    image, sign = _TABLES[name]
    local = sum(codes[:, q] * 4**k for k, q in enumerate(qubits))
    signs *= sign[local]
    mapped = image[local]
    for k, q in enumerate(qubits):
        codes[:, q] = (mapped >> (2 * k)) & 3


def suffix_rotations(gates, nqubits):
    """
    The rotations of a gate list as Pauli rotations in the frame before it,
    and its Clifford gates alone: ``gates = cliffords . rotations``.

    Returns:
        ``(paulis, angles, cliffords)``, the rotations in order.
    """
    rotations = [i for i, gate in enumerate(gates) if len(gate) == 3]
    codes = np.zeros((len(rotations), nqubits), dtype=np.int64)
    signs = np.ones(len(rotations), dtype=np.int64)
    for row, i in enumerate(rotations):
        codes[row, gates[i][1][0]] = SYMPLECTIC_CODES[gates[i][0][1]]
    # each rotation is conjugated back through the Clifford gates before it
    active = len(rotations)
    for i in range(len(gates) - 1, -1, -1):
        gate = gates[i]
        if len(gate) == 3:
            active -= 1
            continue
        if active < len(rotations):
            rows = slice(active, len(rotations))
            block, block_signs = codes[rows], signs[rows]
            _conjugate(block, block_signs, CLIFFORD_INVERSE[gate[0]], gate[1])
            codes[rows], signs[rows] = block, block_signs
    paulis = ["".join(SYMPLECTIC_LABELS[c] for c in row) for row in codes]
    angles = [gates[i][2] * int(s) for i, s in zip(rotations, signs)]
    cliffords = [gate for gate in gates if len(gate) == 2]
    return paulis, angles, cliffords


def prefix_stabilizers(gates, nqubits, state_aware: bool = True) -> StabilizerGroup:
    """
    The stabilizers known of the state ``gates`` prepare from ``|0...0>``, or,
    with ``state_aware`` off, from an unknown state.
    """
    group = input_stabilizers(nqubits, state_aware)
    for gate in gates:
        if len(gate) == 3:
            group.apply_rotation(gate[1][0], SYMPLECTIC_CODES[gate[0][1]])
        else:
            apply_named_gate(group, gate[0], gate[1])
    return group


def resynthesize_suffix(
    head, residual, start, nqubits, state_aware: bool = True, **extract_options
):
    """
    ``(head, residual)`` with the gates of ``head`` from ``start`` on
    synthesised again by extraction, from the stabilizers of the prefix state.
    """
    prefix, suffix = list(head[:start]), list(head[start:])
    paulis, angles, cliffords = suffix_rotations(suffix, nqubits)
    if paulis:
        rest, rest_residual = extract(
            paulis,
            angles,
            nqubits,
            stabilizers=prefix_stabilizers(prefix, nqubits, state_aware),
            **extract_options,
        )
    else:
        rest, rest_residual = [], []
    return optimize_head(
        prefix + rest, rest_residual + cliffords + list(residual), state_aware
    )


def rotation_cuts(head) -> list:
    """The positions just before each rotation of ``head``, and ``0``."""
    return sorted({0} | {i for i, gate in enumerate(head) if len(gate) == 3})


def improve(
    head,
    residual,
    nqubits,
    iterations: int,
    seed: int = 0,
    beam_width: int = 0,
    connectivity=None,
    time_budget: float | None = None,
    state_aware: bool = True,
):
    """
    Resynthesise suffixes of ``head`` at ``iterations`` random cuts, with
    random settings, keeping every improvement. The same ``seed`` and
    ``iterations`` give the same head. ``time_budget`` (seconds) stops it
    earlier, with a warning, since the head then depends on the machine.
    """
    rng = np.random.default_rng(seed)
    distances = connectivity_distances(connectivity, nqubits)
    best = (head_cost(head, nqubits, distances), list(head), list(residual))
    deadline = None if time_budget is None else time.monotonic() + time_budget
    for iteration in range(iterations):
        if deadline is not None and time.monotonic() > deadline:
            warnings.warn(
                f"The search stopped on its time budget after {iteration} of "
                f"{iterations} iterations: the head is not reproducible.",
                stacklevel=2,
            )
            break
        cuts = rotation_cuts(best[1])
        start = int(rng.choice(cuts))
        options = {
            "restarts": int(rng.choice([0, 2, 4])),
            "seed": int(rng.integers(2**31)),
            "beam_width": int(rng.choice([0, beam_width])) if beam_width else 0,
            "connectivity": connectivity,
        }
        candidate = resynthesize_suffix(
            best[1], best[2], start, nqubits, state_aware, **options
        )
        key = head_cost(candidate[0], nqubits, distances)
        if key < best[0]:
            best = (key, *candidate)
    return best[1], best[2]


@dataclass(frozen=True)
class SearchSynthesis(HeadSynthesis):
    """
    Extraction with a beam search, then :func:`improve` on the best head found,
    resynthesising its suffixes, and finally every run of gates on one pair of
    qubits written with as few CNOTs as its unitary needs
    (:func:`~mpstab.qpu.synthesis.blocks.consolidate_blocks`).

    The search is reproducible: it runs a fixed number of ``iterations``, and
    the same ``seed`` gives the same head. With ``trials`` above one it runs
    that many independent searches (seeds ``seed``, ``seed + 1``, ...) from the
    same start and keeps the shortest; :meth:`improve` also returns the
    two-qubit gates of each, their spread.

    The last step depends on the angles: on symbolic angles
    (:class:`~mpstab.qpu.synthesis.utils.SymbolicAngle`, as
    :meth:`~mpstab.evolutors.hqsmpo.HQSMPO.resynthesize_head` passes them) it
    is left to the caller, which runs it once the angles are known.

    Args:
        iterations: suffix resyntheses of each search.
        time_budget: optional cap in seconds on each search; reaching it warns,
            since the head then depends on the machine.
        trials: independent searches; the shortest head is kept.
        beam_width: width of the beam searches.
        restarts: randomised runs of the first extraction.
        connectivity: as for
            :class:`~mpstab.qpu.synthesis.extraction.ExtractionSynthesis`.
        seed: seed of every random choice.
        consolidate: write the two-qubit blocks with as few CNOTs as they need.
        state_aware: use that the head starts from ``|0...0>``.
    """

    iterations: int = 400
    time_budget: float | None = None
    trials: int = 1
    beam_width: int = 8
    restarts: int = 16
    connectivity: object = None
    seed: int = 0
    consolidate: bool = True
    state_aware: bool = True

    name: ClassVar[str] = "search"

    def __post_init__(self):
        connectivity = self.connectivity
        if connectivity is not None and not isinstance(connectivity, str):
            connectivity = tuple(tuple(edge) for edge in connectivity)
            object.__setattr__(self, "connectivity", connectivity)
        if self.iterations < 0 or self.trials < 1:
            raise ValueError("Needs iterations >= 0 and trials >= 1.")

    def initial(self, paulis, angles, nqubits):
        """The head :meth:`improve` starts from: extraction with a beam search."""
        head, residual = extract(
            paulis,
            angles,
            nqubits,
            self.connectivity,
            self.restarts,
            self.seed,
            stabilizers=input_stabilizers(nqubits, self.state_aware),
            beam_width=self.beam_width,
        )
        return optimize_head(head, residual, self.state_aware)

    def _synthesize(self, paulis, angles, nqubits):
        head, residual = self.initial(paulis, angles, nqubits)
        head, residual, _ = self.improve(head, residual, nqubits)
        if self.consolidate and not any(isinstance(a, SymbolicAngle) for a in angles):
            head = consolidate_blocks(head, self.seed)
        return head, residual

    def improve(self, head, residual, nqubits):
        """
        :func:`improve` with this synthesis' options, once per trial:
        ``(head, residual, trials)``, the shortest head and the two-qubit gates
        of every trial's head.
        """
        distances = connectivity_distances(self.connectivity, nqubits)
        found = [
            improve(
                head,
                residual,
                nqubits,
                self.iterations,
                self.seed + trial,
                self.beam_width,
                self.connectivity,
                self.time_budget,
                self.state_aware,
            )
            for trial in range(self.trials)
        ]
        best = min(found, key=lambda pair: head_cost(pair[0], nqubits, distances))
        return (*best, tuple(count_two_qubit_gates(pair[0]) for pair in found))
