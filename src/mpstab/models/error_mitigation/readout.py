"""Readout mitigation by iterative Bayesian unfolding (IBU).

A noisy readout reports the true outcome ``j`` of some measured bits as ``i``
with probability ``R[i, j]``. Unfolding recovers the true distribution ``t``
from the measured one ``m`` by iterating Bayes' theorem (D'Agostini,
Nucl. Instrum. Meth. A 362, 487 (1995); Nachman et al., npj Quantum Inf. 6, 84
(2020)):

``t_j <- t_j * sum_i R[i, j] m_i / sum_k R[i, k] t_k``,

starting from the measured distribution. Every iterate is a probability
distribution, so unlike inverting ``R`` it never yields negative
probabilities, and the number of iterations regularizes: zero returns the
measured distribution, many converge to the maximum-likelihood one.

Each bit flips independently, so ``R`` is the tensor product of one ``2 x 2``
matrix per bit, ``[[1 - p0, p1], [p0, 1 - p1]]`` with ``p0`` the chance of
reading a ``0`` as ``1`` and ``p1`` of reading a ``1`` as ``0``. The unfolding
runs on the outcomes that were observed, as matrix-free readout mitigation
does (Nation et al., PRX Quantum 2, 040326 (2021)): ``R`` restricted to them,
each column renormalized. This is exact when every outcome was observed, and
otherwise assumes the true distribution lives where the counts are, which
holds when few bits flip per shot.
"""

from __future__ import annotations

import numpy as np

#: Largest number of distinct outcomes unfolded together: the restricted
#: response matrix holds the square of it.
MAX_UNFOLDED_OUTCOMES = 4096

#: Largest change of any probability at which the iterations stop early.
_CONVERGED = 1e-12


def readout_response(p0, p1) -> np.ndarray:
    """
    The ``2 x 2`` response matrices ``R[measured, true]`` of bits read out
    with flip probabilities ``p0`` (``0`` read as ``1``) and ``p1`` (``1`` read
    as ``0``), shape ``(..., 2, 2)`` for arrays of them.
    """
    p0, p1 = np.asarray(p0, dtype=float), np.asarray(p1, dtype=float)
    return np.stack([np.stack([1 - p0, p1], -1), np.stack([p0, 1 - p1], -1)], -2)


def iterative_bayesian_unfolding(
    frequencies, responses, iterations: int = 1000
) -> dict:
    """
    Unfold the readout noise of measured bitstrings.

    Args:
        frequencies: ``{bitstring: count}`` of the measured bits.
        responses: one ``2 x 2`` response matrix ``R[measured, true]`` per bit,
            in bitstring order, e.g. from :func:`readout_response`.
        iterations: most Bayes iterations, fewer once no probability changes
            by more than ``1e-12``; ``0`` returns the measured distribution.

    Returns:
        ``{bitstring: probability}`` of the true outcomes, over the measured
        bitstrings.
    """
    outcomes = list(frequencies)
    bits = np.array([[int(b) for b in outcome] for outcome in outcomes], dtype=int)
    counts = np.array([frequencies[outcome] for outcome in outcomes], dtype=float)
    responses = np.asarray(responses, dtype=float)
    if responses.shape != (bits.shape[1], 2, 2):
        raise ValueError(
            f"Expected one 2x2 response per bit, shape ({bits.shape[1]}, 2, 2), "
            f"got {responses.shape}."
        )
    truth = unfold(bits, counts / counts.sum(), responses, iterations)
    return dict(zip(outcomes, truth.tolist()))


def unfold(bits, measured, responses, iterations: int) -> np.ndarray:
    """
    :func:`iterative_bayesian_unfolding` on arrays.

    Args:
        bits: the distinct measured outcomes, shape ``(n_outcomes, n_bits)``.
        measured: their measured probabilities, summing to one.
        responses: one ``2 x 2`` response ``R[measured, true]`` per bit.
        iterations: most Bayes iterations.

    Returns:
        The unfolded probability of each outcome.
    """
    n_outcomes = len(bits)
    if n_outcomes > MAX_UNFOLDED_OUTCOMES:
        raise ValueError(
            f"{n_outcomes} distinct outcomes to unfold, more than "
            f"{MAX_UNFOLDED_OUTCOMES}; measure fewer shots per circuit or "
            "compensate the readout instead."
        )
    matrix = np.ones((n_outcomes, n_outcomes))
    for q, response in enumerate(responses):
        matrix *= response[bits[:, q][:, None], bits[:, q][None, :]]
    matrix /= matrix.sum(axis=0, keepdims=True)
    truth = np.array(measured, dtype=float)
    for _ in range(iterations):
        update = truth * (matrix.T @ (measured / (matrix @ truth)))
        converged = np.abs(update - truth).max() < _CONVERGED
        truth = update
        if converged:
            break
    return truth


__all__ = [
    "MAX_UNFOLDED_OUTCOMES",
    "iterative_bayesian_unfolding",
    "readout_response",
    "unfold",
]
