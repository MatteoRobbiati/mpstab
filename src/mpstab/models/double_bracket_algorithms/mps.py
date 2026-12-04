"""A matrix product state as plain arrays, for the double-bracket kernels."""

from typing import Sequence

import numpy as np
import quimb.tensor as qtn

from mpstab.engines.tensor_networks._core.linalg import Linalg, NumpyLinalg


class ExactSVDLinalg(NumpyLinalg):
    """
    NumPy factorizations whose truncations go through a true SVD.

    :class:`~mpstab.engines.tensor_networks._core.linalg.NumpyLinalg` reads
    singular values off a Gram matrix, which cannot resolve them below about
    ``sqrt(eps)`` of the largest; over thousands of Trotter gates that leaves
    an error floor near ``1e-6``. This backend keeps NumPy's QR and uses the
    base class's SVD splits, resolved to machine precision.
    """

    split_left_isometry = Linalg.split_left_isometry
    split_right_isometry = Linalg.split_right_isometry


#: The default backend of the double-bracket emulators.
EXACT_SVD = ExactSVDLinalg()


class ArrayMPS:
    """
    An MPS as a list of ``(left, physical, right)`` arrays with a tracked
    orthogonality center.

    Factorizations run on a pluggable
    :class:`~mpstab.engines.tensor_networks._core.linalg.Linalg` backend (true
    SVD on the CPU by default, :data:`EXACT_SVD`), and the weight discarded by
    every truncation is accumulated in :attr:`discarded`.

    Args:
        arrays: the site tensors, ``(left, 2, right)`` each.
        center: the orthogonality center if the arrays are already in mixed
            canonical form around it; ``None`` canonicalizes them, and ``-1``
            leaves them as given (only for contractions such as overlaps).
        linalg: the factorization backend.
    """

    def __init__(
        self,
        arrays: Sequence[np.ndarray],
        center: int | None = None,
        linalg: Linalg = EXACT_SVD,
    ):
        self.linalg = linalg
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
        cls,
        mps: qtn.MatrixProductState,
        canonical: bool = True,
        linalg: Linalg = EXACT_SVD,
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
        center = None if canonical else -1
        return cls(arrays, center=center, linalg=linalg)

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
            q, r = self.linalg.qr(A[i].reshape(left * phys, right))
            A[i] = q.reshape(left, phys, -1)
            A[i + 1] = np.tensordot(r, A[i + 1], axes=(1, 0))
            self.center += 1
        while self.center > target:
            i = self.center
            left, phys, right = A[i].shape
            q, r = self.linalg.qr(A[i].reshape(left, phys * right).T)
            A[i] = q.T.reshape(-1, phys, right)
            A[i - 1] = np.tensordot(A[i - 1], r.T, axes=(2, 0))
            self.center -= 1

    def split(self, matrix: np.ndarray, chi: int | None, cutoff: float, left=True):
        """
        Truncated split ``matrix ~ isometry @ rest`` (``left``) or
        ``rest @ isometry``, through :attr:`linalg`, adding the discarded
        weight to :attr:`discarded`.

        Returns:
            ``(isometry, rest)`` for a left split, ``(rest, isometry)``
            otherwise.
        """
        total = float(np.vdot(matrix, matrix).real)
        if left:
            iso, rest = self.linalg.split_left_isometry(matrix, cutoff, chi)
            pair = (iso, rest)
        else:
            rest, iso = self.linalg.split_right_isometry(matrix, cutoff, chi)
            pair = (rest, iso)
        if total > 0:
            kept = float(np.vdot(rest, rest).real)
            self.discarded += max(0.0, 1.0 - kept / total)
        return pair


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
