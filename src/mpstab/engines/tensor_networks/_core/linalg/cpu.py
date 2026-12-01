"""
The CPU backend: NumPy arrays and raw LAPACK factorizations.

QR is Cholesky QR on BLAS, with Householder QR as the fallback; truncated
splits take their singular values from the eigendecomposition of the Gram
matrix, with the SVD as the fallback. Both are faster than the plain LAPACK
factorizations on the small matrices of MPS sweeps.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg

from mpstab.engines.tensor_networks._core.linalg.base import Linalg, n_kept

#: Largest ``|Q^H Q - I|`` entry a Cholesky QR may leave before it is rejected.
_ORTHOGONALITY_TOL = 1e-12

# Raw complex LAPACK routines: scipy.linalg's wrappers validate and copy their
# inputs, which costs more than the factorization itself on the small matrices
# of a low bond dimension.
_POTRF, _TRTRS, _HEEVD, _HEEVR, _HEEVR_LWORK = scipy.linalg.lapack.get_lapack_funcs(
    ("potrf", "trtrs", "heevd", "heevr", "heevr_lwork"), dtype=np.complex128
)

#: Optimal ``heevr`` workspace sizes per matrix order: its default is the
#: minimum, which runs unblocked and is markedly slower on large matrices.
_HEEVR_WORKSPACE: dict = {}

#: Matrix order above which ``heevr`` (MRRR) beats ``heevd`` (divide and
#: conquer); below it ``heevd`` is as fast or faster.
_HEEVR_MIN_ORDER = 128

#: Largest ``|V^H V - I|`` entry accepted from ``heevr`` eigenvectors.
_EIGENVECTOR_TOL = 1e-10


def _svd(matrix: np.ndarray):
    """Thin SVD, falling back to the slower but sturdier ``gesvd`` driver."""
    try:
        return np.linalg.svd(matrix, full_matrices=False)
    except np.linalg.LinAlgError:
        return scipy.linalg.svd(
            matrix, full_matrices=False, lapack_driver="gesvd", check_finite=False
        )


def _cholesky_qr(matrix: np.ndarray):
    """
    Thin QR of a tall matrix by Cholesky QR, repeated once if the first pass
    left ``Q`` short of orthonormal (CholQR2), or ``None`` when the matrix is
    too ill-conditioned for it (Cholesky fails or ``Q`` stays non-orthonormal).

    Its cost is a few matrix products, which BLAS runs far faster than the
    Householder QR of LAPACK on the small, tall matrices MPS sweeps produce.
    """
    rows, cols = matrix.shape
    if rows < cols:
        return None
    identity = np.eye(cols)
    q, r = np.asarray(matrix, dtype=np.complex128), None
    gram = q.conj().T @ q
    for _ in range(2):
        step, info = _POTRF(gram, lower=0, clean=1)
        if info != 0:
            return None
        # Q = M R^-1, from R^T Q^T = M^T.
        solution, info = _TRTRS(step, q.T, lower=0, trans=1)
        if info != 0:
            return None
        q = solution.T
        r = step if r is None else step @ r
        gram = q.conj().T @ q
        if np.abs(gram - identity).max() < _ORTHOGONALITY_TOL:
            return q, r
    return None


def _qr(matrix: np.ndarray):
    """Thin QR: Cholesky QR when the matrix allows it, Householder otherwise."""
    result = _cholesky_qr(matrix)
    return np.linalg.qr(matrix) if result is None else result


def _heevd(hermitian: np.ndarray):
    """Eigendecomposition by LAPACK's divide-and-conquer driver (``heevd``)."""
    values, vectors, info = _HEEVD(hermitian, compute_v=1, lower=0)
    if info != 0:
        raise np.linalg.LinAlgError(f"heevd failed with info={info}")
    return values, vectors


def _eigh(hermitian: np.ndarray, heevr=None):
    """
    Eigendecomposition of a Hermitian matrix, ascending, with orthonormal
    eigenvectors.

    Small matrices go to the divide-and-conquer driver (``heevd``), larger
    ones to the MRRR driver (``heevr``), the faster of the two above
    :data:`_HEEVR_MIN_ORDER`. MRRR can return eigenvectors that are far from
    orthogonal on (nearly) degenerate eigenvalues, which the Gram matrices of
    Clifford+T operators have exactly, and how far depends on the LAPACK
    build. Its eigenvectors are therefore checked, and recomputed by
    ``heevd`` when they are not orthonormal.

    Args:
        hermitian: the matrix.
        heevr: the MRRR routine, with LAPACK's ``heevr`` signature; ``None``
            for scipy's. Given only to check the fallback on a routine that
            misbehaves.
    """
    hermitian = np.asarray(hermitian, dtype=np.complex128)
    order = hermitian.shape[0]
    if order <= _HEEVR_MIN_ORDER:
        return _heevd(hermitian)
    workspace = _HEEVR_WORKSPACE.get(order)
    if workspace is None:
        lwork, lrwork, liwork, _ = _HEEVR_LWORK(order)
        workspace = _HEEVR_WORKSPACE[order] = dict(
            lwork=int(lwork.real), lrwork=int(lrwork), liwork=int(liwork)
        )
    heevr = _HEEVR if heevr is None else heevr
    values, vectors, _, _, info = heevr(hermitian, compute_v=1, lower=0, **workspace)
    if info != 0 or (
        np.abs(vectors.conj().T @ vectors - np.eye(order)).max() > _EIGENVECTOR_TOL
    ):
        return _heevd(hermitian)
    return values, vectors


def _gram_rank(values: np.ndarray, cutoff: float, max_bond: int | None) -> int:
    """
    :func:`n_kept` for the descending eigenvalues of a Gram matrix, the
    squared singular values. Eigenvalues within roundoff of zero, below
    ``order * eps`` of the largest, are dropped even at ``cutoff=0``: the Gram
    matrix cannot tell them from an exact zero, and keeping them would only
    inflate the bond with noise directions.
    """
    values = np.clip(values, 0.0, None)
    noise = values.size * np.finfo(float).eps * (values[0] if values.size else 0.0)
    rank = max(int(np.count_nonzero(values > noise)), 1)
    return min(n_kept(np.sqrt(values), cutoff, max_bond), rank)


def _split_left_isometry(matrix: np.ndarray, cutoff: float, max_bond: int | None):
    """
    Truncated ``matrix ~ iso @ rest`` with ``iso`` orthonormal columns: the
    rank-``k`` SVD truncation ``U_k (S_k V_k^H)``, up to a gauge on the bond.

    The singular values come from the eigendecomposition of the Gram matrix
    on the smaller side: about a fifth cheaper than LAPACK's SVD on the
    square bond-doubled matrices of a rotation window, more on oblong ones.
    Squaring the matrix only blurs singular values below ``sqrt(eps)`` of the
    largest, the ones the ``"rsum2"`` cutoff drops anyway. When the Gram matrix sits on
    the side of ``rest``, ``iso`` is re-orthonormalized by Cholesky QR, and
    anything too ill-conditioned for that goes through a plain SVD.
    """
    rows, cols = matrix.shape
    try:
        if rows <= cols:
            # M M^H = U S^2 U^H, so U_k is the isometry outright.
            values, vectors = _eigh(matrix @ matrix.conj().T)
            k = _gram_rank(values[::-1], cutoff, max_bond)
            iso = vectors[:, ::-1][:, :k]
            return iso, iso.conj().T @ matrix
        # M^H M = V S^2 V^H; M V_k = U_k S_k still needs orthonormalizing.
        values, vectors = _eigh(matrix.conj().T @ matrix)
        k = _gram_rank(values[::-1], cutoff, max_bond)
        kept = vectors[:, ::-1][:, :k]
        factors = _cholesky_qr(matrix @ kept)
        if factors is not None:
            iso, r = factors
            return iso, r @ kept.conj().T
    except np.linalg.LinAlgError:
        pass
    u, s, vh = _svd(matrix)
    k = n_kept(s, cutoff, max_bond)
    return u[:, :k], s[:k, None] * vh[:k]


def _split_right_isometry(matrix: np.ndarray, cutoff: float, max_bond: int | None):
    """Truncated ``matrix ~ rest @ iso`` with ``iso`` orthonormal rows."""
    iso, rest = _split_left_isometry(matrix.conj().T, cutoff, max_bond)
    return rest.conj().T, iso.conj().T


class NumpyLinalg(Linalg):
    """
    CPU factorizations: Cholesky QR and Gram-matrix truncation on BLAS, with
    Householder QR and the SVD as fallbacks (:func:`_qr`,
    :func:`_split_left_isometry`).
    """

    xp = np

    def qr(self, matrix):
        return _qr(matrix)

    def svd(self, matrix):
        return _svd(matrix)

    def split_left_isometry(self, matrix, cutoff, max_bond):
        return _split_left_isometry(matrix, cutoff, max_bond)

    def split_right_isometry(self, matrix, cutoff, max_bond):
        return _split_right_isometry(matrix, cutoff, max_bond)


#: The default backend, every kernel's ``linalg`` unless given another.
NUMPY = NumpyLinalg()
