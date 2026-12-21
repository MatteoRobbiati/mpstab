"""
The linear-algebra interface the MPS kernels run on, and the truncation rule
every backend shares.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

#: quimb's default singular-value cutoff (``"rsum2"`` mode) when compressing.
DEFAULT_SVD_CUTOFF = 1e-10


def n_kept(singular_values: np.ndarray, cutoff: float, max_bond: int | None) -> int:
    """Count how many singular values survive truncation.

    Mirrors quimb's ``"rsum2"`` mode: drop the smallest values for as long as
    their summed squares stay within ``cutoff`` times the total, then cap at
    ``max_bond``. The discarded squared weight is the squared Frobenius error
    of the truncation, so ``cutoff`` bounds the relative error. At least one
    value is always kept.

    Args:
        singular_values: singular values in descending order, as a numpy array.
        cutoff: relative squared-weight threshold; ``0`` disables it.
        max_bond: largest number of values kept, or ``None`` (or ``0``) for no
            cap.

    Returns:
        The number of leading singular values to keep, at least 1.
    """
    n_keep = singular_values.size
    if cutoff > 0.0 and n_keep > 1:
        # tail_weights[i]: sum of squares of the values from index i to the end.
        tail_weights = np.cumsum((singular_values * singular_values)[::-1])[::-1]
        n_keep = int(np.count_nonzero(tail_weights > cutoff * tail_weights[0]))
    if max_bond is not None and max_bond > 0:
        n_keep = min(n_keep, max_bond)
    return max(n_keep, 1)


def _numerical_rank(singular_values: np.ndarray) -> int:
    """Count the singular values that stand above roundoff.

    A value counts when its square exceeds ``order * eps`` times the largest
    square, the threshold of the NumPy backend's Gram-matrix truncation, with
    ``eps`` of the values' own precision. Using the same threshold keeps the
    bonds of every backend identical.

    Args:
        singular_values: singular values in descending order, as a numpy array.

    Returns:
        The numerical rank, at least 1.
    """
    squares = singular_values * singular_values
    if not squares.size:
        return 1
    # The precision of the values themselves: float32 for complex64 sites.
    machine_epsilon = np.finfo(np.result_type(singular_values.dtype, np.float32)).eps
    noise_floor = squares.size * machine_epsilon * squares[0]
    return max(int(np.count_nonzero(squares > noise_floor)), 1)


class Linalg(ABC):
    """
    The array module and factorizations the kernels run on.

    Subclasses provide :meth:`qr` and :meth:`svd`; the truncated splits are
    built on them with the ``"rsum2"`` rule of :func:`n_kept`, so every backend
    truncates exactly alike. A backend may override the splits with a faster
    route to the same result.
    """

    #: The array module (numpy, cupy, ...): creation, concatenation and
    #: contraction functions are taken from it.
    xp = np

    def asarray(self, array):
        """Convert ``array`` to an array of this backend.

        Args:
            array: any array-like, typically a numpy array.

        Returns:
            The array on this backend's array module.
        """
        return self.xp.asarray(array)

    def to_numpy(self, array) -> np.ndarray:
        """Copy a backend array to the host.

        Args:
            array: array of this backend.

        Returns:
            The array as a numpy array.
        """
        return np.asarray(array)

    @abstractmethod
    def qr(self, matrix):
        """Compute the thin QR decomposition ``matrix = matrix_q @ matrix_r``.

        Args:
            matrix: 2d array of shape ``(rows, columns)``.

        Returns:
            ``(matrix_q, matrix_r)``: ``matrix_q`` of shape ``(rows, k)`` with
            orthonormal columns and ``matrix_r`` of shape ``(k, columns)``,
            ``k = min(rows, columns)``.
        """

    @abstractmethod
    def svd(self, matrix):
        """Compute the thin SVD ``matrix = matrix_u @ diag(s) @ matrix_vh``.

        Args:
            matrix: 2d array of shape ``(rows, columns)``.

        Returns:
            ``(matrix_u, singular_values, matrix_vh)``, singular values in
            descending order.
        """

    def eigvalsh(self, hermitian):
        """Eigenvalues of Hermitian matrices, ascending.

        Args:
            hermitian: array of shape ``(..., n, n)``, Hermitian in its last
                two axes; a stack is decomposed matrix by matrix.

        Returns:
            Real array of shape ``(..., n)``.
        """
        return self.xp.linalg.eigvalsh(hermitian)

    def split_left_isometry(self, matrix, cutoff: float, max_bond: int | None):
        """Truncated factorization ``matrix ~ isometry @ remainder``.

        ``isometry`` has orthonormal columns: it is the rank-``k`` SVD
        truncation ``U_k (S_k V_k^H)``, ``k`` from :func:`n_kept`, the best
        rank-``k`` approximation in the Frobenius norm. Singular values within
        roundoff of zero are dropped even at ``cutoff=0``, as the NumPy
        backend's Gram-matrix truncation does, so both paths keep the same
        bonds.

        Args:
            matrix: 2d array to split.
            cutoff: ``"rsum2"`` truncation cutoff.
            max_bond: largest kept rank, or ``None`` for no cap.

        Returns:
            ``(isometry, remainder)`` of shapes ``(rows, k)`` and
            ``(k, columns)``.
        """
        matrix_u, singular_values, matrix_vh = self.svd(matrix)
        host_values = self.to_numpy(singular_values)
        rank = min(n_kept(host_values, cutoff, max_bond), _numerical_rank(host_values))
        return matrix_u[:, :rank], singular_values[:rank, None] * matrix_vh[:rank]

    def split_right_isometry(self, matrix, cutoff: float, max_bond: int | None):
        """Truncated factorization ``matrix ~ remainder @ isometry``.

        ``isometry`` has orthonormal rows. It is computed as the left split of
        ``matrix^H``, conjugate-transposed back.

        Args:
            matrix: 2d array to split.
            cutoff: ``"rsum2"`` truncation cutoff.
            max_bond: largest kept rank, or ``None`` for no cap.

        Returns:
            ``(remainder, isometry)`` of shapes ``(rows, k)`` and
            ``(k, columns)``.
        """
        isometry, remainder = self.split_left_isometry(
            matrix.conj().T, cutoff, max_bond
        )
        return remainder.conj().T, isometry.conj().T
