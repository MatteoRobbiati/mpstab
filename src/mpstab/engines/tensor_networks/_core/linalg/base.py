"""
The linear-algebra interface the MPS kernels run on, and the truncation rule
every backend shares.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

#: quimb's default singular-value cutoff (``"rsum2"`` mode) when compressing.
DEFAULT_SVD_CUTOFF = 1e-10


def n_kept(s: np.ndarray, cutoff: float, max_bond: int | None) -> int:
    """
    How many singular values survive truncation.

    Mirrors quimb's ``"rsum2"`` mode: drop the smallest values for as long as
    their summed squares stay within ``cutoff`` times the total, then cap at
    ``max_bond``. At least one value is always kept.
    """
    keep = s.size
    if cutoff > 0.0 and keep > 1:
        tail = np.cumsum((s * s)[::-1])[::-1]
        keep = int(np.count_nonzero(tail > cutoff * tail[0]))
    if max_bond is not None and max_bond > 0:
        keep = min(keep, max_bond)
    return max(keep, 1)


def _numerical_rank(singular_values: np.ndarray) -> int:
    """
    How many singular values (descending) stand above roundoff: the squared
    ones above ``order * eps`` of the largest, the threshold of the NumPy
    backend's Gram-matrix truncation, with ``eps`` of the values' own
    precision. At least one.
    """
    squares = singular_values * singular_values
    if not squares.size:
        return 1
    # The precision of the values themselves: float32 for complex64 sites.
    eps = np.finfo(np.result_type(singular_values.dtype, np.float32)).eps
    noise = squares.size * eps * squares[0]
    return max(int(np.count_nonzero(squares > noise)), 1)


class Linalg(ABC):
    """
    The array module and factorizations the kernels run on.

    Subclasses provide :meth:`qr` and :meth:`svd`; the truncated splits are
    built on them with the ``"rsum2"`` rule of :func:`n_kept`, so every backend
    truncates exactly alike.
    """

    #: The array module (numpy, cupy, ...): creation, concatenation and
    #: contraction functions are taken from it.
    xp = np

    def asarray(self, array):
        """``array`` on this backend."""
        return self.xp.asarray(array)

    def to_numpy(self, array) -> np.ndarray:
        """A host (numpy) copy of a backend array."""
        return np.asarray(array)

    @abstractmethod
    def qr(self, matrix):
        """Thin QR ``matrix = q @ r``, ``q`` with orthonormal columns."""

    @abstractmethod
    def svd(self, matrix):
        """Thin SVD ``(u, s, vh)``, singular values descending."""

    def split_left_isometry(self, matrix, cutoff: float, max_bond: int | None):
        """
        Truncated ``matrix ~ iso @ rest`` with ``iso`` orthonormal columns: the
        rank-``k`` SVD truncation ``U_k (S_k V_k^H)``, ``k`` from :func:`n_kept`.
        Singular values within roundoff of zero are dropped even at
        ``cutoff=0``, as the NumPy backend's Gram-matrix truncation does, so
        both paths keep the same bonds.
        """
        u, s, vh = self.svd(matrix)
        values = self.to_numpy(s)
        k = min(n_kept(values, cutoff, max_bond), _numerical_rank(values))
        return u[:, :k], s[:k, None] * vh[:k]

    def split_right_isometry(self, matrix, cutoff: float, max_bond: int | None):
        """Truncated ``matrix ~ rest @ iso`` with ``iso`` orthonormal rows."""
        iso, rest = self.split_left_isometry(matrix.conj().T, cutoff, max_bond)
        return rest.conj().T, iso.conj().T
