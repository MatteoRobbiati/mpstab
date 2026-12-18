"""
Exact bitstring sampling from an HSMPO state, through the Bruhat split of its
Clifford frame.

An HSMPO holds the circuit's state as ``|psi> = U |phi>``: ``U`` the Clifford
part, a stim tableau, and ``|phi>`` an MPS evolved through the dressed magic
rotations. Every Clifford splits as ``U = F1 . H_T . F2``, with ``F1`` and
``F2`` free of Hadamards (CNOT, CZ, S and Paulis) and ``H_T`` a layer of
Hadamards on a subset ``T`` of the qubits (Bravyi and Maslov, the Bruhat
decomposition).

A computational-basis measurement does not see ``F1``: it maps every basis
state to one basis state, ``F1 |z> = phase |A z + b>``, so its CZ and S only
add phases, which no probability sees, and its CNOTs and Paulis only relabel
the outcome. Sampling ``|psi>`` is therefore sampling ``H_T F2 |phi>`` and
relabelling every bitstring ``z`` as ``x = A z + b`` (mod 2). Only ``F2`` and
``H_T`` touch the MPS, as Pauli rotations; ``H_T`` acts on one site at a time.
"""

from dataclasses import dataclass

import numpy as np
import stim

from mpstab.engines.stabilizers.stim import StimEngine, _inverse_tableau
from mpstab.engines.tensor_networks._core import kernels

HALF_PI = np.pi / 2


@dataclass
class MeasurementFrame:
    """
    What a computational-basis measurement of ``U |phi>`` needs from ``U``.

    Attributes:
        rotations: ``(generator, angle)`` Pauli rotations, ``exp(-i angle/2
            generator)``, that apply ``H_T F2`` to ``|phi>``, in order.
        hadamard_qubits: the subset ``T`` of qubits with a Hadamard.
        n_cnots: CNOTs in ``F2``, each a rotation about a two-qubit
            ``Z X`` string, plus two one-qubit rotations.
        n_controlled_z: CZ gates in ``F2``.
        relabel_matrix: the invertible matrix ``A`` over GF(2) with
            ``x = A z + b``.
        relabel_offset: the bit vector ``b``.
    """

    rotations: list
    hadamard_qubits: list
    n_cnots: int
    n_controlled_z: int
    relabel_matrix: np.ndarray
    relabel_offset: np.ndarray

    def relabel(self, bitstrings: np.ndarray) -> np.ndarray:
        """Map sampled ``z`` rows to the circuit's outcomes ``x = A z + b``."""
        return (bitstrings @ self.relabel_matrix.T + self.relabel_offset) % 2


def row_reduce(matrix: np.ndarray, column_order) -> tuple:
    """
    Reduced row echelon form over GF(2), taking pivots in ``column_order``.

    Args:
        matrix: a 0/1 array, one row per vector.
        column_order: the columns to try as pivots, in order.

    Returns:
        ``(reduced, pivot_columns)``: the reduced matrix, whose first
        ``len(pivot_columns)`` rows carry the pivots in order, each pivot
        column holding a single 1.
    """
    reduced = (np.asarray(matrix) % 2).astype(np.uint8)
    pivot_columns = []
    row = 0
    for column in column_order:
        if row == reduced.shape[0]:
            break
        candidates = np.flatnonzero(reduced[row:, column])
        if candidates.size == 0:
            continue
        pivot_row = row + candidates[0]
        reduced[[row, pivot_row]] = reduced[[pivot_row, row]]
        others = np.flatnonzero(reduced[:, column])
        others = others[others != row]
        reduced[others] ^= reduced[row]
        pivot_columns.append(column)
        row += 1
    return reduced, pivot_columns


def _measured_paulis(tableau: stim.Tableau) -> tuple:
    """X and Z bits of ``V^dag Z_j V`` for every qubit ``j``, ``V`` the tableau."""
    _, _, z_to_x, z_to_z, _, _ = tableau.inverse().to_numpy()
    return z_to_x.astype(np.uint8), z_to_z.astype(np.uint8)


def _cnot_rotations(control: int, target: int, nqubits: int) -> list:
    """``CNOT = exp(i pi/4 (1 - Z_c)(1 - X_t))`` as three Pauli rotations."""
    z_control = _letters(nqubits, {control: "Z"})
    x_target = _letters(nqubits, {target: "X"})
    both = _letters(nqubits, {control: "Z", target: "X"})
    return [(z_control, HALF_PI), (x_target, HALF_PI), (both, -HALF_PI)]


def _controlled_z_rotations(first: int, second: int, nqubits: int) -> list:
    """``CZ = exp(i pi/4 (1 - Z_a)(1 - Z_b))`` as three Pauli rotations."""
    return [
        (_letters(nqubits, {first: "Z"}), HALF_PI),
        (_letters(nqubits, {second: "Z"}), HALF_PI),
        (_letters(nqubits, {first: "Z", second: "Z"}), -HALF_PI),
    ]


def _letters(nqubits: int, letters: dict) -> str:
    chars = ["I"] * nqubits
    for qubit, letter in letters.items():
        chars[qubit] = letter
    return "".join(chars)


def measurement_frame(clifford_tableau: stim.Tableau) -> MeasurementFrame:
    """
    Split the Clifford ``U`` as ``F1 . H_T . F2`` for a computational-basis
    measurement of ``U |phi>``.

    The measured qubits pull back to the commuting Paulis ``U^dag Z_j U`` on
    ``|phi>``. Row reduction of their X parts picks ``T``, the pivots: ``r``
    of them carry independent X parts, the other ``n - r`` are Z strings and
    commute with the measurement of ``|phi>`` as it is. CNOTs from each pivot
    to the rest of its row's support (``L``) leave the X parts on ``T`` alone,
    so the pulled-back group becomes that of a graph state on ``T`` and basis
    states elsewhere: generators ``X_j Z^{W_j}`` on ``T``, with ``W``
    symmetric, and ``Z_k`` off it. CZ on the off-diagonal of ``W`` and S on
    its diagonal (``D``) prepare that group from ``X_T``, so ``R = H_T D^dag
    L`` maps the measured group onto the pulled-back one, and ``F1 = U
    R^dag`` maps Z strings to Z strings: it is free of Hadamards.

    Args:
        clifford_tableau: the stim tableau of ``U``.

    Returns:
        The :class:`MeasurementFrame` of ``U``.

    Raises:
        RuntimeError: if the split fails its own checks.
    """
    nqubits = len(clifford_tableau)
    x_bits, _ = _measured_paulis(clifford_tableau)
    reduced, hadamard_qubits = row_reduce(x_bits, range(nqubits))

    # L: from each pivot, a CNOT onto every other qubit of its row. The
    # targets are never pivots and the controls always are, so they commute.
    cnots = [
        (pivot, target)
        for row, pivot in enumerate(hadamard_qubits)
        for target in np.flatnonzero(reduced[row])
        if target != pivot
    ]
    linear = stim.Circuit()
    for control, target in cnots:
        linear.append("CNOT", [control, int(target)])
    linear.append("I", [nqubits - 1])
    linear_tableau = stim.Tableau.from_circuit(linear)

    # The pulled-back group after L: generators of (U L^dag)^dag Z_j (U L^dag).
    x_after, z_after = _measured_paulis(linear_tableau.inverse().then(clifford_tableau))
    others = [qubit for qubit in range(nqubits) if qubit not in set(hadamard_qubits)]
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

    # R = H_T . D^dag . L, as a stim circuit and as Pauli rotations.
    split = linear.copy()
    rotations = [
        rotation
        for control, target in cnots
        for rotation in _cnot_rotations(control, int(target), nqubits)
    ]
    controlled_z = []
    for i, first in enumerate(hadamard_qubits):
        if adjacency[i, i]:
            split.append("S_DAG", [first])
            rotations.append((_letters(nqubits, {first: "Z"}), -HALF_PI))
        for j in range(i + 1, len(hadamard_qubits)):
            if adjacency[i, j]:
                second = hadamard_qubits[j]
                controlled_z.append((first, second))
                split.append("CZ", [first, second])
                rotations += _controlled_z_rotations(first, second, nqubits)
    for qubit in hadamard_qubits:
        split.append("H", [qubit])
        # H = X . exp(-i pi/4 Y), up to a phase.
        rotations.append((_letters(nqubits, {qubit: "Y"}), HALF_PI))
        rotations.append((_letters(nqubits, {qubit: "X"}), np.pi))

    # F1 = U R^dag must map Z strings to Z strings.
    relabel_tableau = stim.Tableau.from_circuit(split).inverse().then(clifford_tableau)
    x_to_x, _, z_to_x, _, _, _ = relabel_tableau.to_numpy()
    if z_to_x.any():
        raise RuntimeError("F1 = U R^dag is not free of Hadamards")
    simulator = stim.TableauSimulator()
    simulator.do_tableau(relabel_tableau, list(range(nqubits)))
    offset = np.array(simulator.measure_many(*range(nqubits)), dtype=np.uint8)
    return MeasurementFrame(
        rotations=rotations,
        hadamard_qubits=list(hadamard_qubits),
        n_cnots=len(cnots),
        n_controlled_z=len(controlled_z),
        relabel_matrix=x_to_x.T.astype(np.uint8),
        relabel_offset=offset,
    )


def clifford_tableau(hsmpo) -> stim.Tableau:
    """The stim tableau of an HSMPO's Clifford part ``U``."""
    instructions = tuple(StimEngine().instructions(hsmpo.clifford_circuit))
    return _inverse_tableau(hsmpo.nqubits, instructions).inverse()


def measured_state(hsmpo, frame: MeasurementFrame, max_bond_dimension=None):
    """A copy of the HSMPO's MPS with ``H_T F2`` applied: ``R |phi>``."""
    engine = hsmpo.tn_engine
    state = engine.copy_state(hsmpo.original_circuit_mps)
    for generator, angle in frame.rotations:
        engine.pauli_rot(state, generator, angle, max_bond_dimension)
    return state


def sample_mps(engine, state, nshots: int, rng) -> np.ndarray:
    """
    Exact computational-basis samples of an MPS, all shots at once.

    The chain rule of Ferris and Vidal: with the orthogonality center on the
    first site, every site to its right is a right isometry, so each site's
    outcome probabilities, given the outcomes before it, are the squared
    norms of the partially contracted chain.

    Args:
        engine: the tensor-network engine holding ``state``.
        state: the engine's state object.
        nshots: number of bitstrings.
        rng: a numpy ``Generator``.

    Returns:
        An ``(nshots, n)`` array of 0/1 outcomes.
    """
    view = engine.state_sites(state)
    view.center = kernels.move_center(view, view.center, 0, engine.linalg)
    sites = [np.asarray(view[site]) for site in range(len(view))]
    view.commit()
    left = np.ones((nshots, 1), dtype=np.result_type(*sites))
    bitstrings = np.empty((nshots, len(sites)), dtype=np.uint8)
    for site, array in enumerate(sites):
        bond_left, _, bond_right = array.shape
        branches = (left @ array.reshape(bond_left, -1)).reshape(nshots, 2, bond_right)
        weights = (np.abs(branches) ** 2).sum(axis=2)
        outcome = rng.random(nshots) * weights.sum(axis=1) < weights[:, 1]
        bitstrings[:, site] = outcome
        chosen = branches[np.arange(nshots), outcome.astype(int)]
        left = (
            chosen / np.sqrt(weights[np.arange(nshots), outcome.astype(int)])[:, None]
        )
    return bitstrings


def sample(hsmpo, nshots: int, seed=None, max_bond_dimension=None) -> np.ndarray:
    """
    ``nshots`` computational-basis measurements of the HSMPO's state.

    Args:
        hsmpo: an :class:`~mpstab.HSMPO`.
        nshots: number of bitstrings.
        seed: seed of the random generator.
        max_bond_dimension: bond cap while ``H_T F2`` is applied, ``None``
            for the HSMPO's own.

    Returns:
        An ``(nshots, n)`` array of 0/1 outcomes, qubit 0 first.
    """
    frame = measurement_frame(clifford_tableau(hsmpo))
    cap = hsmpo.max_bond_dimension if max_bond_dimension is None else max_bond_dimension
    state = measured_state(hsmpo, frame, cap)
    samples = sample_mps(hsmpo.tn_engine, state, nshots, np.random.default_rng(seed))
    return frame.relabel(samples)
