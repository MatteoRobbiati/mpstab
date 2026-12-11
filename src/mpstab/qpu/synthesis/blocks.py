"""
Two-qubit block consolidation: any run of gates acting on one pair of qubits is
a two-qubit unitary, which never needs more than three CNOTs.

:func:`consolidate_blocks` collects the maximal runs of a gate list that act on
a single pair, finds from the unitary's invariants how few CNOTs it needs
(Shende, Bullock and Markov, quant-ph/0308045), and, if fewer than it has,
writes it again with that many CNOTs and single-qubit rotations, fitted to the
unitary and kept only if they reproduce it to machine precision. It depends on
the angles, so it runs on a head with numeric angles, after any caching.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from mpstab.pauli import PAULI_MATRICES
from mpstab.qpu.synthesis.utils import head_to_qibo_circuit

_YY = np.kron(PAULI_MATRICES["Y"], PAULI_MATRICES["Y"])
_CNOT = np.array(
    [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex
)

#: A fit is kept when it reproduces the block to this precision.
_TOLERANCE = 1e-10


def collect_blocks(head) -> list:
    """
    The maximal runs of ``head`` acting on one pair of qubits, as
    ``(pair, positions)``: a two-qubit gate opens a run unless both its qubits
    are in the same open run, closing the runs it takes a qubit from, and a
    single-qubit gate joins the run open on its qubit. Every other gate between
    the first and the last of a run acts on other qubits, so the run can be
    gathered at its last position.
    """
    blocks, open_block = [], {}
    for position, gate in enumerate(head):
        qubits = tuple(gate[1])
        if len(qubits) == 2:
            a, b = qubits
            block = open_block.get(a)
            if block is not None and block is open_block.get(b):
                block[1].append(position)
            else:
                # a run that loses a qubit is closed on both: its gates must
                # not move past this one
                for qubit in (a, b):
                    old = open_block.get(qubit)
                    if old is not None:
                        for other in old[0]:
                            if open_block.get(other) is old:
                                del open_block[other]
                block = (tuple(sorted(qubits)), [position])
                blocks.append(block)
                open_block[a] = open_block[b] = block
        elif qubits[0] in open_block:
            open_block[qubits[0]][1].append(position)
    return blocks


def _block_unitary(gates, pair):
    local = {pair[0]: 0, pair[1]: 1}
    relabelled = [(g[0], [local[q] for q in g[1]], *g[2:]) for g in gates]
    return np.asarray(head_to_qibo_circuit(relabelled, 2).unitary())


def minimum_cnots(unitary) -> int:
    """CNOTs a two-qubit unitary needs (0 to 3), from its invariants."""
    special = unitary / np.linalg.det(unitary) ** 0.25
    gamma = special @ _YY @ special.T @ _YY
    trace = np.trace(gamma)
    if np.allclose(gamma, np.eye(4), atol=1e-9) or np.allclose(
        gamma, -np.eye(4), atol=1e-9
    ):
        return 0
    if abs(trace) < 1e-9 and np.allclose(gamma @ gamma, -np.eye(4), atol=1e-9):
        return 1
    if abs(trace.imag) < 1e-9:
        return 2
    return 3


def _rz(theta):
    return np.diag([np.exp(-0.5j * theta), np.exp(0.5j * theta)])


def _ry(theta):
    c, s = np.cos(theta / 2), np.sin(theta / 2)
    return np.array([[c, -s], [s, c]], dtype=complex)


def _local(params):
    """``RZ RY RZ`` on each qubit, from six angles."""
    a = _rz(params[2]) @ _ry(params[1]) @ _rz(params[0])
    b = _rz(params[5]) @ _ry(params[4]) @ _rz(params[3])
    return np.kron(a, b)


def _template(params, n_cnots):
    unitary = _local(params[:6])
    for layer in range(n_cnots):
        unitary = _local(params[6 * (layer + 1) : 6 * (layer + 2)]) @ _CNOT @ unitary
    return unitary


def _fit(target, n_cnots, rng, attempts=12):
    """Angles of the template with ``n_cnots`` CNOTs equal to ``target`` up to phase."""
    size = 6 * (n_cnots + 1)

    def residual(x):
        difference = _template(x[:-1], n_cnots) - np.exp(1j * x[-1]) * target
        return np.concatenate([difference.real.ravel(), difference.imag.ravel()])

    for _ in range(attempts):
        start = np.r_[rng.uniform(-np.pi, np.pi, size), rng.uniform(-np.pi, np.pi)]
        solution = least_squares(
            residual, start, xtol=1e-15, ftol=1e-15, gtol=1e-15, method="lm"
        )
        if np.max(np.abs(residual(solution.x))) < _TOLERANCE:
            return solution.x[:-1]
    return None


def _template_gates(params, n_cnots, pair):
    a, b = pair
    gates = []

    def local(angles):
        for qubit, (first, middle, last) in ((a, angles[:3]), (b, angles[3:])):
            gates.extend(
                [("RZ", [qubit], float(first)), ("RY", [qubit], float(middle))]
            )
            gates.append(("RZ", [qubit], float(last)))

    local(params[:6])
    for layer in range(n_cnots):
        gates.append(("CNOT", [a, b]))
        local(params[6 * (layer + 1) : 6 * (layer + 2)])
    return gates


def consolidate_blocks(head, seed: int = 0) -> list:
    """
    ``head`` with every two-qubit block that needs fewer CNOTs than it has
    written again with as few. The unitary is unchanged, up to a global phase.
    """
    rng = np.random.default_rng(seed)
    head = list(head)
    replace = {}
    removed = set()
    for pair, positions in collect_blocks(head):
        gates = [head[p] for p in positions]
        n_cnots = sum(1 for g in gates if len(g[1]) == 2)
        if n_cnots < 2:
            continue
        unitary = _block_unitary(gates, pair)
        needed = minimum_cnots(unitary)
        if needed >= n_cnots:
            continue
        params = _fit(unitary, needed, rng)
        if params is None:
            continue
        replace[positions[-1]] = _template_gates(params, needed, pair)
        removed.update(positions[:-1])
    if not replace:
        return head
    result = []
    for position, gate in enumerate(head):
        if position in replace:
            result.extend(replace[position])
        elif position not in removed:
            result.append(gate)
    return result
