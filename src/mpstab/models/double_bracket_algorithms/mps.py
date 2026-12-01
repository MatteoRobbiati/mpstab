"""A matrix product state as plain arrays, for the double-bracket kernels."""

from typing import Sequence

import numpy as np
import quimb.tensor as qtn
import scipy.linalg as sla


def svd(matrix: np.ndarray):
    """Thin SVD, falling back to LAPACK's ``gesvd`` when ``gesdd`` does not converge."""
    try:
        return np.linalg.svd(matrix, full_matrices=False)
    except np.linalg.LinAlgError:
        return sla.svd(matrix, full_matrices=False, lapack_driver="gesvd")


def n_kept(singular_values: np.ndarray, chi: int | None, cutoff: float) -> int:
    """
    Number of singular values kept: those above ``cutoff`` times the largest,
    at most ``chi``, at least one.
    """
    keep = len(singular_values)
    if cutoff:
        keep = max(1, int(np.sum(singular_values > cutoff * singular_values[0])))
    if chi is not None:
        keep = min(keep, chi)
    return keep


class ArrayMPS:
    """
    An MPS as a list of ``(left, physical, right)`` arrays with a tracked
    orthogonality center.

    Every truncation goes through a true SVD (no Gram-matrix shortcut), so
    singular values are resolved down to machine precision, and the discarded
    weight is accumulated in :attr:`discarded`.

    Args:
        arrays: the site tensors, ``(left, 2, right)`` each.
        center: the orthogonality center if the arrays are already in mixed
            canonical form around it; ``None`` canonicalizes them, and ``-1``
            leaves them as given (only for contractions such as overlaps).
    """

    def __init__(self, arrays: Sequence[np.ndarray], center: int | None = None):
        self.arrays = [np.asarray(a, dtype=complex) for a in arrays]
        self.discarded = 0.0
        if center is None:
            self.center = 0
            self.move_center(len(self.arrays) - 1)
        else:
            self.center = center

    @classmethod
    def product(cls, bits: Sequence[int]) -> "ArrayMPS":
        """The computational-basis product state ``|bits>``."""
        arrays = []
        for b in bits:
            a = np.zeros((1, 2, 1), dtype=complex)
            a[0, int(b), 0] = 1.0
            arrays.append(a)
        return cls(arrays, center=0)

    @classmethod
    def from_quimb(
        cls, mps: qtn.MatrixProductState, canonical: bool = True
    ) -> "ArrayMPS":
        """Read a quimb MPS; ``canonical=False`` skips the canonicalization."""
        size = mps.L
        arrays = []
        for i in range(size):
            tensor = mps[i]
            left = [ix for ix in tensor.inds if i > 0 and ix in mps[i - 1].inds]
            right = [ix for ix in tensor.inds if i < size - 1 and ix in mps[i + 1].inds]
            data = tensor.transpose(*left, mps.site_ind(i), *right).data
            if i == 0:
                data = data[None]
            if i == size - 1:
                data = data[..., None]
            arrays.append(np.asarray(data))
        return cls(arrays) if canonical else cls(arrays, center=-1)

    def to_quimb(self) -> qtn.MatrixProductState:
        """The same state as a quimb MPS."""
        first = self.arrays[0][0].T
        middle = [a.transpose(0, 2, 1) for a in self.arrays[1:-1]]
        last = self.arrays[-1][:, :, 0]
        return qtn.MatrixProductState([first, *middle, last], shape="lrp")

    @property
    def nqubits(self) -> int:
        return len(self.arrays)

    @property
    def max_bond(self) -> int:
        return max(a.shape[2] for a in self.arrays)

    def norm2(self) -> float:
        """Squared norm, read off the orthogonality center."""
        return float(np.linalg.norm(self.arrays[self.center]) ** 2)

    def move_center(self, target: int):
        """Shift the orthogonality center to ``target`` with QR steps."""
        A = self.arrays
        while self.center < target:
            i = self.center
            left, phys, right = A[i].shape
            q, r = np.linalg.qr(A[i].reshape(left * phys, right))
            A[i] = q.reshape(left, phys, -1)
            A[i + 1] = np.tensordot(r, A[i + 1], axes=(1, 0))
            self.center += 1
        while self.center > target:
            i = self.center
            left, phys, right = A[i].shape
            q, r = np.linalg.qr(A[i].reshape(left, phys * right).T)
            A[i] = q.T.reshape(-1, phys, right)
            A[i - 1] = np.tensordot(A[i - 1], r.T, axes=(2, 0))
            self.center -= 1

    def record(self, singular_values: np.ndarray, keep: int):
        """Add the weight of the dropped singular values to :attr:`discarded`."""
        if keep < len(singular_values):
            weights = singular_values * singular_values
            self.discarded += float(weights[keep:].sum() / weights.sum())


def overlap(bra: Sequence[np.ndarray], ket: Sequence[np.ndarray], conjugated=False):
    """
    ``<bra|ket>`` of two lists of site arrays.

    Args:
        bra: site arrays of the bra.
        ket: site arrays of the ket.
        conjugated: ``bra`` already holds the complex-conjugated arrays.
    """
    env = np.ones((1, 1), dtype=complex)
    for a, b in zip(bra, ket):
        a = a if conjugated else a.conj()
        env = np.tensordot(env, a, axes=(0, 0))
        env = np.tensordot(env, b, axes=((0, 1), (0, 1)))
    return complex(env[0, 0])
