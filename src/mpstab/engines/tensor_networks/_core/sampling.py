"""
Computational-basis sampling of an MPS, every shot at once.

The chain rule of Ferris and Vidal: with the orthogonality center on the first
site, every site to its right is a right isometry, so the probability of each
outcome on a site, given the outcomes before it, is the squared norm of the
chain contracted up to that site. All shots advance one site at a time
together, so a shot costs ``O(n chi^2)``.

On a right isometry the two outcome probabilities of a normalized left vector
add up to one, so only the ``0`` branch is contracted for every shot, and the
``1`` branch for the shots that take it. Sites with small bonds go through a
compiled loop, where the array operations would cost more in overhead than in
arithmetic.
"""

from __future__ import annotations

import numba
import numpy as np

#: Sites with ``left_bond * right_bond`` up to this use the compiled loop.
SMALL_SITE = 256


@numba.njit(cache=True)
def _small_site(left, branch_zero, branch_one, uniforms, outcomes):
    """
    One right-isometry site for every shot: the outcome into ``outcomes`` and
    the normalized left vectors after it.
    """
    nshots, left_bond = left.shape
    right_bond = branch_zero.shape[1]
    vectors = np.empty((nshots, right_bond), dtype=np.complex128)
    for shot in range(nshots):
        probability_zero = 0.0
        for right in range(right_bond):
            value = 0j
            for middle in range(left_bond):
                value += left[shot, middle] * branch_zero[middle, right]
            vectors[shot, right] = value
            probability_zero += value.real * value.real + value.imag * value.imag
        if uniforms[shot] >= probability_zero:
            outcomes[shot] = 1
            for right in range(right_bond):
                value = 0j
                for middle in range(left_bond):
                    value += left[shot, middle] * branch_one[middle, right]
                vectors[shot, right] = value
        else:
            outcomes[shot] = 0
        squared_norm = 0.0
        for right in range(right_bond):
            squared_norm += (
                vectors[shot, right].real ** 2 + vectors[shot, right].imag ** 2
            )
        norm = np.sqrt(squared_norm)
        for right in range(right_bond):
            vectors[shot, right] /= norm
    return vectors


def sample_bitstrings(mps_sites: list, nshots: int, rng) -> np.ndarray:
    """
    ``nshots`` computational-basis measurements of an MPS.

    Args:
        mps_sites: numpy site arrays ``(left_bond, 2, right_bond)`` with the
            orthogonality center on site 0. The state need not be normalized:
            each conditional distribution is.
        nshots: number of bitstrings.
        rng: a numpy ``Generator``.

    Returns:
        A ``(nshots, n)`` ``uint8`` array of 0/1 outcomes, qubit 0 first.
    """
    bitstrings = np.empty((nshots, len(mps_sites)), dtype=np.uint8)
    # the center holds the norm: both branches
    first = np.asarray(mps_sites[0], dtype=np.complex128).reshape(2, -1)
    weights = np.sum(np.abs(first) ** 2, axis=1)
    takes_one = rng.random(nshots) * weights.sum() < weights[1]
    bitstrings[:, 0] = takes_one
    left = np.where(
        takes_one[:, None],
        first[1] / np.sqrt(weights[1] or 1.0),
        first[0] / np.sqrt(weights[0] or 1.0),
    )
    for site in range(1, len(mps_sites)):
        array = np.asarray(mps_sites[site], dtype=np.complex128)
        uniforms = rng.random(nshots)
        branch_zero = np.ascontiguousarray(array[:, 0, :])
        branch_one = np.ascontiguousarray(array[:, 1, :])
        if array.shape[0] * array.shape[2] <= SMALL_SITE:
            left = _small_site(
                np.ascontiguousarray(left),
                branch_zero,
                branch_one,
                uniforms,
                bitstrings[:, site],
            )
            continue
        vectors = left @ branch_zero
        probability_zero = np.einsum(
            "sr,sr->s", vectors.real, vectors.real
        ) + np.einsum("sr,sr->s", vectors.imag, vectors.imag)
        ones = np.flatnonzero(uniforms >= probability_zero)
        bitstrings[:, site] = 0
        bitstrings[ones, site] = 1
        if ones.size:
            vectors[ones] = left[ones] @ branch_one
        left = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)
    return bitstrings
