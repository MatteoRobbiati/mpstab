"""
The replay of the measured state with the Hadamard-free gauge.

Sampling an HSMPO ``U |phi>`` goes through the measurement frame of ``U``: up
to a relabelling of the outcomes, the state to sample is ``R |phi>``, and with
``|phi> = prod_k exp(-i theta_k/2 P_k) |0>`` that is the replay

    R |phi> = prod_k exp(-i theta_k/2 Q_k) |+_T 0>,    Q_k = R P_k R^dag,

a product state with the rotations about the ``Q_k`` applied in order. After
each rotation a greedy disentangler visits the bonds it changed and, on each,
applies the two-qubit Hadamard-free gate (:mod:`.gauge`) that leaves the least
entanglement across it: the lowest rank at a tolerance, then the lowest
entanglement entropy. Every later rotation is conjugated through the gates
chosen so far, and the samples of the gauged state are relabelled back
(:meth:`~.gauge.HadamardFreeGauge.relabel`).

A rotation doubles the bonds of its window; their truncation is the first
half-sweep of the disentangler, so each two-site tensor of the window is
factorized once, after its best gate. The twelve candidates of a bond are
scored from one Gram matrix of the four blocks of its two-site tensor.
Bonds below :data:`SMALL_BOND` on both sides are visited in compiled code on
the CPU, where the Python overhead of a visit would cost more than its
algebra.
"""

from __future__ import annotations

import numba
import numpy as np

from mpstab.engines.tensor_networks._core.gauge import (
    CANDIDATE_PERMUTATIONS,
    CANDIDATE_SIGNS,
    CANDIDATES,
    HadamardFreeGauge,
)
from mpstab.engines.tensor_networks._core.kernels import (
    _branch_block_site,
    apply_pauli,
    bounds,
    move_center,
)
from mpstab.engines.tensor_networks._core.linalg import NUMPY, Linalg

#: Spectral weight a bond's rank may leave out when candidates are scored.
RANK_TOLERANCE = 1e-10

#: Bonds whose two sides are both below this are visited in compiled code.
SMALL_BOND = 32

#: Gauge sweeps after a rotation, over its window, and at the end, over the chain.
SWEEPS_PER_ROTATION = 2
FINAL_SWEEPS = 10


def _gram_terms(left_side: bool) -> dict:
    """
    Where every block of a candidate's Gram matrix comes from.

    With ``p = 2 s_k + s_k+1`` and the sixteen products ``B[p, q]`` of the
    four blocks of the two-site tensor (``theta_p theta_q^dag`` on the left
    side, ``theta_p^dag theta_q`` on the right), block ``(o, o')`` of the Gram
    matrix of candidate ``g`` is ``sum_t SIGN SIGN B[PERM[g, p(o, t)],
    PERM[g, p(o', t)]]``, with ``(o, t) = (s_k, s_k+1)`` on the left side and
    ``(s_k+1, s_k)`` on the right.

    Returns:
        ``{(o, o'): [(p, q, sign) for t = 0, 1]}``, arrays over the candidates.
    """
    terms = {}
    for outer_first in range(2):
        for outer_second in range(2):
            pairs = []
            for summed in range(2):
                if left_side:
                    first, second = 2 * outer_first + summed, 2 * outer_second + summed
                else:
                    first, second = 2 * summed + outer_first, 2 * summed + outer_second
                pairs.append(
                    (
                        CANDIDATE_PERMUTATIONS[:, first],
                        CANDIDATE_PERMUTATIONS[:, second],
                        CANDIDATE_SIGNS[:, first] * CANDIDATE_SIGNS[:, second],
                    )
                )
            terms[outer_first, outer_second] = pairs
    return terms


_GRAM_TERMS = {True: _gram_terms(True), False: _gram_terms(False)}


def _objectives(spectra: np.ndarray) -> np.ndarray:
    """
    Rank at :data:`RANK_TOLERANCE` plus ``1e-3`` times the entropy (in bits)
    of each row of eigenvalues, ascending: the rank decides, the entropy
    breaks ties, since it never exceeds ``log2`` of the rank.
    """
    weights = np.clip(spectra, 0.0, None)
    weights = weights / weights.sum(axis=1, keepdims=True)
    ranks = (np.cumsum(weights, axis=1) > RANK_TOLERANCE).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        entropies = -np.where(weights > 0, weights * np.log2(weights), 0.0).sum(axis=1)
    return ranks + 1e-3 * entropies


def _pick(objectives: np.ndarray) -> tuple[int, bool]:
    """
    The first candidate within ``1e-9`` of the best objective, and whether it
    beats the identity by more than that: rounding never breaks a tie.
    """
    best = int(np.flatnonzero(objectives <= objectives.min() + 1e-9)[0])
    return best, bool(best != 0 and objectives[best] < objectives[0] - 1e-9)


def _gated(two_site, candidate: int):
    """The two-site tensor ``(l, 2, 2, r)`` with candidate gate ``candidate`` applied."""
    left_bond, _, _, right_bond = two_site.shape
    blocks = two_site.reshape(left_bond, 4, right_bond)
    signs = CANDIDATE_SIGNS[candidate][None, :, None]
    return (blocks[:, CANDIDATE_PERMUTATIONS[candidate], :] * signs).reshape(
        left_bond, 2, 2, right_bond
    )


# ---------------------------------------------------------------- compiled path
@numba.njit(cache=True)
def _objective(gram, rank_tolerance):
    """:func:`_objectives` of one Gram matrix."""
    weights = np.maximum(np.linalg.eigvalsh(gram), 0.0)
    weights = weights / weights.sum()
    cumulative, rank, entropy = 0.0, 0, 0.0
    for weight in weights:
        cumulative += weight
        if cumulative > rank_tolerance:
            rank += 1
        if weight > 0:
            entropy -= weight * np.log2(weight)
    return rank + 1e-3 * entropy


@numba.njit(cache=True)
def _gated_matrix(two_site, permutations, signs, candidate):
    """The gated two-site tensor as a ``(2 l, 2 r)`` matrix, rows ``(l, s_k)``."""
    left_bond, _, right_bond = two_site.shape
    matrix = np.empty((2 * left_bond, 2 * right_bond), dtype=np.complex128)
    for left in range(left_bond):
        for first in range(2):
            for second in range(2):
                letter = 2 * first + second
                source = permutations[candidate, letter]
                sign = signs[candidate, letter]
                for right in range(right_bond):
                    matrix[2 * left + first, second * right_bond + right] = (
                        sign * two_site[left, source, right]
                    )
    return matrix


@numba.njit(cache=True)
def _kept_rank(singular_values, cutoff, max_bond):
    """:func:`~.linalg.base.n_kept` and the numerical rank of the NumPy backend, at once."""
    squares = singular_values * singular_values
    size = squares.shape[0]
    keep = size
    if cutoff > 0.0 and size > 1:
        tail = np.cumsum(squares[::-1])[::-1]
        keep = int(np.sum(tail > cutoff * tail[0]))
    if max_bond > 0:
        keep = min(keep, max_bond)
    keep = max(keep, 1)
    floor = size * np.finfo(np.float64).eps * squares[0]
    rank = max(int(np.sum(squares > floor)), 1)
    return min(keep, rank)


@numba.njit(cache=True)
def _visit_small(
    left_site, right_site, center_right, cutoff, max_bond, permutations, signs
):
    """
    A visit of a small bond: score the twelve candidates as :func:`_objectives`
    and :func:`_pick` do, apply the best, split with the truncation rule.

    Returns:
        ``(candidate, moved, left_site, right_site, kept_fraction)``.
    """
    left_bond, _, middle = left_site.shape
    right_bond = right_site.shape[2]
    two_site = (
        left_site.reshape(2 * left_bond, middle)
        @ right_site.reshape(middle, 2 * right_bond)
    ).reshape(left_bond, 4, right_bond)
    n_candidates = permutations.shape[0]
    objectives = np.empty(n_candidates)
    for candidate in range(n_candidates):
        matrix = _gated_matrix(two_site, permutations, signs, candidate)
        if left_bond <= right_bond:
            gram = matrix @ np.conj(matrix.T)
        else:
            gram = np.conj(matrix.T) @ matrix
        objectives[candidate] = _objective(gram, 1e-10)
    lowest = objectives.min()
    best = 0
    while objectives[best] > lowest + 1e-9:
        best += 1
    moved = best != 0 and objectives[best] < objectives[0] - 1e-9
    if not moved:
        best = 0
    matrix = _gated_matrix(two_site, permutations, signs, best)
    total = np.sum(np.abs(matrix) ** 2)
    matrix_u, singular_values, matrix_vh = np.linalg.svd(matrix, full_matrices=False)
    rank = _kept_rank(singular_values, cutoff, max_bond)
    matrix_u = np.ascontiguousarray(matrix_u[:, :rank])
    matrix_vh = np.ascontiguousarray(matrix_vh[:rank])
    kept = np.sum(singular_values[:rank] ** 2)
    for index in range(rank):
        if center_right:
            matrix_vh[index] *= singular_values[index]
        else:
            matrix_u[:, index] *= singular_values[index]
    kept_fraction = kept / total if total > 0 else 1.0
    return (
        best,
        moved,
        matrix_u.reshape(left_bond, 2, rank),
        matrix_vh.reshape(rank, 2, right_bond),
        kept_fraction,
    )


@numba.njit(cache=True)
def _move_right_small(site, next_site):
    """QR of ``site``, ``R`` into ``next_site``: the center moves one site right."""
    left_bond, physical, right_bond = site.shape
    matrix_q, matrix_r = np.linalg.qr(site.reshape(left_bond * physical, right_bond))
    matrix_q = np.ascontiguousarray(matrix_q)
    absorbed = matrix_r @ next_site.reshape(next_site.shape[0], -1)
    return (
        matrix_q.reshape(left_bond, physical, matrix_q.shape[1]),
        absorbed.reshape(matrix_r.shape[0], next_site.shape[1], next_site.shape[2]),
    )


@numba.njit(cache=True)
def _move_left_small(site, previous_site):
    """LQ of ``site``, ``L`` into ``previous_site``: the center moves one site left."""
    left_bond, physical, right_bond = site.shape
    transposed = np.ascontiguousarray(
        np.conj(site.reshape(left_bond, physical * right_bond).T)
    )
    matrix_q, matrix_r = np.linalg.qr(transposed)
    isometry = np.ascontiguousarray(np.conj(matrix_q.T))
    absorbed = previous_site.reshape(-1, previous_site.shape[2]) @ np.ascontiguousarray(
        np.conj(matrix_r.T)
    )
    return (
        isometry.reshape(isometry.shape[0], physical, right_bond),
        absorbed.reshape(
            previous_site.shape[0], previous_site.shape[1], absorbed.shape[1]
        ),
    )


# ---------------------------------------------------------------- the replay
class _GaugedReplay:
    """The state of a replay: sites, center, gauge, bonds to revisit, kept weight."""

    def __init__(self, mps_sites, center, max_bond, cutoff, linalg: Linalg):
        self.sites = mps_sites
        self.center = center
        self.nqubits = len(mps_sites)
        self.max_bond = max_bond
        self.cutoff = cutoff
        self.linalg = linalg
        self.xp = linalg.xp
        self.compiled = linalg.xp is np
        self.gauge = HadamardFreeGauge(self.nqubits)
        # bonds whose scores may have changed since their last visit: a clean
        # bond kept the identity then, and would keep it again
        self.dirty = np.zeros(max(self.nqubits - 1, 0), dtype=bool)
        self.kept_fraction = 1.0

    def move_center(self, target: int):
        self.center = move_center(self.sites, self.center, target, self.linalg)

    def rotate(self, generator: str, angle: float):
        """``exp(-i angle/2 P)`` with ``P`` conjugated through the gauge, then the sweeps."""
        generator, sign = self.gauge.conjugate(generator)
        angle = sign * angle
        window = bounds(generator)
        cos_half_angle, sin_half_angle = float(np.cos(angle / 2)), float(
            np.sin(angle / 2)
        )
        if window is None:
            self.sites[self.center] = self.sites[self.center] * (
                cos_half_angle - 1j * sin_half_angle
            )
            return
        first, last = window
        if first == last:
            tensor = self.sites[first]
            self.sites[first] = (
                cos_half_angle * tensor
                - 1j * sin_half_angle * apply_pauli(tensor, generator[first], self.xp)
            )
            return
        self.move_center(first)
        weights = (cos_half_angle, -1j * sin_half_angle)
        for site in range(first, last + 1):
            tensor = self.sites[site]
            self.sites[site] = _branch_block_site(
                [tensor, apply_pauli(tensor, generator[site], self.xp)],
                site,
                window,
                weights,
                self.xp,
            )
        # right isometries from the last site back: the center is on the first
        self.center = move_center(self.sites, last, first, self.linalg)
        self.dirty[max(first - 1, 0) : min(last + 1, self.nqubits - 1)] = True
        # the truncation of the window is the first half-sweep of the disentangler
        self.sweep(first, last, SWEEPS_PER_ROTATION)

    def sweep(self, first: int, last: int, max_sweeps: int):
        """Greedy round trips over the bonds ``first .. last - 1`` until none moves."""
        if last <= first:
            return
        self.move_center(first)
        for _ in range(max_sweeps):
            moved = 0
            for bond in range(first, last):
                moved += self._visit(bond, center_right=True)
            self.center = last
            for bond in range(last - 1, first - 1, -1):
                moved += self._visit(bond, center_right=False)
            self.center = first
            if not moved:
                break

    def _visit(self, bond: int, center_right: bool) -> bool:
        """
        The best gate on ``bond`` (sites ``bond``, ``bond + 1``, the center
        on one of them), then the split with the center moving on.
        """
        left_site, right_site = self.sites[bond], self.sites[bond + 1]
        if left_site.shape[2] == 1 or not self.dirty[bond]:
            # a product bond, where no candidate beats the identity, or a bond
            # whose scores have not changed since it kept the identity
            self.dirty[bond] = False
            small = (
                self.compiled
                and left_site.shape[0] * left_site.shape[2] <= SMALL_BOND**2
            )
            if center_right and small:
                self.sites[bond], self.sites[bond + 1] = _move_right_small(
                    np.ascontiguousarray(left_site), np.ascontiguousarray(right_site)
                )
            elif center_right:
                move_center(self.sites, bond, bond + 1, self.linalg)
            elif (
                right_site.shape[0] * right_site.shape[2] <= SMALL_BOND**2
                and self.compiled
            ):
                self.sites[bond + 1], self.sites[bond] = _move_left_small(
                    np.ascontiguousarray(right_site), np.ascontiguousarray(left_site)
                )
            else:
                move_center(self.sites, bond + 1, bond, self.linalg)
            return False
        left_bond, right_bond = left_site.shape[0], right_site.shape[2]
        if self.compiled and max(left_bond, right_bond) < SMALL_BOND:
            candidate, moved, new_left, new_right, kept_fraction = _visit_small(
                np.ascontiguousarray(left_site, dtype=np.complex128),
                np.ascontiguousarray(right_site, dtype=np.complex128),
                center_right,
                self.cutoff,
                self.max_bond or 0,
                CANDIDATE_PERMUTATIONS,
                CANDIDATE_SIGNS,
            )
            self.sites[bond], self.sites[bond + 1] = new_left, new_right
        else:
            two_site = self.xp.tensordot(left_site, right_site, axes=(2, 0))
            candidate, moved = self._choose(two_site)
            if moved:
                two_site = _gated(two_site, candidate)
            kept_fraction = self._split(bond, two_site, center_right)
        self.kept_fraction *= kept_fraction
        if moved:
            self.gauge.append(candidate, bond)
            # the gate changed both sites: the neighbouring bonds see it
            self.dirty[max(bond - 1, 0) : min(bond + 2, self.nqubits - 1)] = True
        else:
            self.dirty[bond] = False
        return moved

    def _choose(self, two_site) -> tuple[int, bool]:
        """
        The best candidate on a two-site tensor and whether it beats the
        identity, from the Gram matrices on the smaller side.
        """
        xp = self.xp
        left_bond, _, _, right_bond = two_site.shape
        left_side = left_bond <= right_bond
        blocks4 = two_site.reshape(left_bond, 4, right_bond)
        if left_side:
            size = left_bond
            rows = xp.ascontiguousarray(blocks4.transpose(1, 0, 2)).reshape(
                4 * left_bond, right_bond
            )
            products = rows @ rows.conj().T  # theta_p theta_q^dag
        else:
            size = right_bond
            rows = xp.ascontiguousarray(blocks4.transpose(1, 2, 0)).reshape(
                4 * right_bond, left_bond
            )
            products = rows.conj() @ rows.T  # theta_p^dag theta_q
        blocks = products.reshape(4, size, 4, size).transpose(0, 2, 1, 3)
        grams = xp.zeros((len(CANDIDATES), 2, size, 2, size), dtype=products.dtype)
        for (outer_first, outer_second), pairs in _GRAM_TERMS[left_side].items():
            for first, second, sign in pairs:
                grams[:, outer_first, :, outer_second, :] += (
                    xp.asarray(sign)[:, None, None] * blocks[first, second]
                )
        spectra = self.linalg.to_numpy(
            self.linalg.eigvalsh(grams.reshape(len(CANDIDATES), 2 * size, 2 * size))
        )
        return _pick(_objectives(spectra))

    def _split(self, bond: int, two_site, center_right: bool) -> float:
        """Factorize a two-site tensor back into its sites; returns the weight fraction kept."""
        xp = self.xp
        left_bond, _, _, right_bond = two_site.shape
        matrix = two_site.reshape(2 * left_bond, 2 * right_bond)
        total = float(xp.vdot(matrix, matrix).real)
        if center_right:
            isometry, remainder = self.linalg.split_left_isometry(
                matrix, self.cutoff, self.max_bond
            )
            self.sites[bond] = isometry.reshape(left_bond, 2, -1)
            self.sites[bond + 1] = remainder.reshape(-1, 2, right_bond)
        else:
            remainder, isometry = self.linalg.split_right_isometry(
                matrix, self.cutoff, self.max_bond
            )
            self.sites[bond] = remainder.reshape(left_bond, 2, -1)
            self.sites[bond + 1] = isometry.reshape(-1, 2, right_bond)
        kept = float(xp.vdot(remainder, remainder).real)
        return kept / total if total > 0 else 1.0


def gauged_replay(
    mps_sites,
    center: int,
    rotations,
    max_bond: int | None,
    cutoff: float,
    linalg: Linalg = NUMPY,
) -> tuple[int, HadamardFreeGauge, float]:
    """
    Apply the rotations in order with the Hadamard-free gauge, in place.

    Args:
        mps_sites: site tensors ``(left_bond, 2, right_bond)`` in mixed
            canonical form around ``center``, typically a product state;
            overwritten in place.
        center: current orthogonality center.
        rotations: ``(generator, angle)`` pairs, each ``exp(-i angle/2
            generator)``, in the order applied.
        max_bond: largest bond dimension kept, or ``None`` for no cap.
        cutoff: ``"rsum2"`` truncation cutoff
            (:func:`~mpstab.engines.tensor_networks._core.linalg.base.n_kept`).
        linalg: array module and factorizations to run on.

    Returns:
        ``(center, gauge, kept_fraction)``: the new orthogonality center, the
        gates applied (:class:`~.gauge.HadamardFreeGauge`), and the fraction
        of the squared norm the truncations kept.
    """
    replay = _GaugedReplay(mps_sites, center, max_bond, cutoff, linalg)
    for generator, angle in rotations:
        replay.rotate(generator.upper(), float(angle))
    replay.sweep(0, replay.nqubits - 1, FINAL_SWEEPS)
    return replay.center, replay.gauge, replay.kept_fraction
