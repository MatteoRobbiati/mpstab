"""
Thermal states through the thermofield double (arXiv:2606.05947).

The thermofield double of ``H`` at inverse temperature ``beta`` purifies the
Gibbs state on twice the qubits,

.. code-block:: text

    |TFD(beta)> = sum_i e^{-beta E_i / 2} |i>|i~> / sqrt(Z(beta))
                = e^{-(beta / 2) (H x 1)} |TFD(0)> / norm,

and ``|TFD(0)>`` is a product of Bell pairs, one per system qubit and its
ancilla. Tracing out the ancillas leaves ``e^{-beta H} / Z``, so preparing the
TFD is imaginary-time evolution for ``tau = beta / 2`` from ``|TFD(0)>``: with
:class:`~mpstab.models.double_bracket_algorithms.DBQITE` at a fixed step
``s = beta / (2 k)`` (DB-TFD), or with
:class:`~mpstab.models.double_bracket_algorithms.DBQSP` and the roots of a
polynomial of ``e^{-tau x}`` (poly DB-TFD).

The system qubit ``j`` sits at site ``2 j`` and its ancilla at ``2 j + 1``, so
the Bell pairs are nearest neighbours and the MPS of ``|TFD(0)>`` has bond
dimension 2; a term of ``H`` on ``w`` consecutive system qubits spans
``2 w - 1`` sites, which the block evolutions allow up to ``w = 2``.
"""

from math import factorial

import numpy as np
import quimb.tensor as qtn

from mpstab.hamiltonians import Observable, pauli_terms


def thermofield_double(hamiltonian: Observable, nqubits: int) -> tuple:
    """
    ``(terms, state)``: ``H x 1`` on ``2 nqubits`` interleaved sites, as
    ``{pauli: coefficient}`` with the constant under the identity, and
    ``|TFD(0)>`` as a quimb MPS.

    Args:
        hamiltonian: any format :func:`~mpstab.hamiltonians.pauli_terms`
            accepts, on the ``nqubits`` system qubits.
        nqubits: number of system qubits.
    """
    constant, terms = pauli_terms(hamiltonian, nqubits)
    doubled = {}
    for pauli, coefficient in terms.items():
        doubled["".join(label + "I" for label in pauli)] = coefficient
    if constant:
        doubled["I" * (2 * nqubits)] = constant
    bell = np.zeros((2, 2), dtype=complex)  # (system, ancilla) amplitudes
    bell[0, 0] = bell[1, 1] = 1 / np.sqrt(2)
    u, s, vh = np.linalg.svd(bell)
    system = (u * np.sqrt(s)).astype(complex)  # (phys, bond)
    ancilla = (np.sqrt(s)[:, None] * vh).astype(complex)  # (bond, phys)
    arrays = []
    for j in range(nqubits):
        left = system[None]  # (1, phys, 2)
        right = ancilla[:, :, None]  # (2, phys, 1)
        arrays += [left.transpose(0, 2, 1), right.transpose(0, 2, 1)]  # (l, r, p)
    arrays[0] = arrays[0][0]  # (r, p)
    arrays[-1] = arrays[-1][:, 0]  # (l, p)
    return doubled, qtn.MatrixProductState(arrays, shape="lrp")


def imaginary_time_roots(
    tau: float, degree: int, shift: float = 0.0, slices: int = 1
) -> np.ndarray:
    """
    Roots of a polynomial of ``e^{-tau (x - shift)}`` of degree ``degree *
    slices``, for :meth:`~mpstab.models.double_bracket_algorithms.DBQSP.run`:
    the Taylor polynomial ``T(y) = sum_{i <= degree} (-tau y / slices)^i / i!``
    of one slice ``tau / slices``, raised to the power ``slices``.

    Its error is about ``slices (tau |x - shift| / slices)^(degree + 1) /
    (degree + 1)!``. Slicing keeps the degree of each factor small: the roots
    of a single Taylor polynomial of high degree are ill-conditioned, those of
    a small one are not. The overall factor is irrelevant for the normalized
    state, and ``shift``, best near the middle of the spectrum the state
    covers, keeps the polynomial accurate where it matters.

    The bound must hold over the whole spectrum, not only where the state
    starts: a truncated Taylor polynomial grows with ``|x - shift|`` where
    ``e^{-tau (x - shift)}`` decays, so with ``tau |x - shift| / slices``
    beyond about 2 it amplifies the highest energies instead of damping them.
    Take ``slices`` of at least ``tau`` times the spectral range over 2.
    """
    step = tau / slices
    coefficients = [(-step) ** i / factorial(i) for i in range(degree + 1)]
    roots = np.polynomial.polynomial.polyroots(coefficients) + shift
    return np.tile(roots, slices)
