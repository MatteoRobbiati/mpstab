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
    """Compute the thin SVD, falling back to the sturdier ``gesvd`` driver.

    NumPy's default driver (``gesdd``, divide and conquer) is fast but can fail
    to converge on rare inputs; ``gesvd`` is slower and practically always
    converges.

    Args:
        matrix: 2d numpy array.

    Returns:
        ``(matrix_u, singular_values, matrix_vh)``, singular values descending.
    """
    try:
        return np.linalg.svd(matrix, full_matrices=False)
    except np.linalg.LinAlgError:
        return scipy.linalg.svd(
            matrix, full_matrices=False, lapack_driver="gesvd", check_finite=False
        )


def _cholesky_qr(matrix: np.ndarray):
    """Compute the thin QR of a tall matrix by Cholesky QR.

    With ``M^H M = R^H R`` (Cholesky, ``R`` upper triangular), ``Q = M R^-1``
    has orthonormal columns in exact arithmetic. In floating point ``Q`` loses
    orthogonality as the condition number grows, so the step is repeated once
    on ``Q`` itself (CholQR2) when the first pass falls short, and the two
    triangular factors are multiplied together.

    Its cost is a few matrix products, which BLAS runs far faster than the
    Householder QR of LAPACK on the small, tall matrices MPS sweeps produce.

    Args:
        matrix: 2d numpy array of shape ``(rows, columns)``.

    Returns:
        ``(matrix_q, matrix_r)``, or ``None`` when the matrix is wide or too
        ill-conditioned for it (Cholesky fails or ``Q`` stays non-orthonormal).
    """
    n_rows, n_columns = matrix.shape
    if n_rows < n_columns:
        return None
    identity = np.eye(n_columns)
    matrix_q, matrix_r = np.asarray(matrix, dtype=np.complex128), None
    gram = matrix_q.conj().T @ matrix_q
    for _ in range(2):
        cholesky_factor, lapack_info = _POTRF(gram, lower=0, clean=1)
        if lapack_info != 0:
            return None
        # Q = M R^-1, from R^T Q^T = M^T.
        solution, lapack_info = _TRTRS(cholesky_factor, matrix_q.T, lower=0, trans=1)
        if lapack_info != 0:
            return None
        matrix_q = solution.T
        matrix_r = cholesky_factor if matrix_r is None else cholesky_factor @ matrix_r
        gram = matrix_q.conj().T @ matrix_q
        if np.abs(gram - identity).max() < _ORTHOGONALITY_TOL:
            return matrix_q, matrix_r
    return None


def _qr(matrix: np.ndarray):
    """Compute the thin QR: Cholesky QR when possible, Householder otherwise.

    Args:
        matrix: 2d numpy array.

    Returns:
        ``(matrix_q, matrix_r)`` with ``matrix_q`` orthonormal columns.
    """
    result = _cholesky_qr(matrix)
    return np.linalg.qr(matrix) if result is None else result


def _heevd(hermitian: np.ndarray):
    """Diagonalize a Hermitian matrix with LAPACK's ``heevd`` driver.

    ``heevd`` is the divide-and-conquer driver: robust, and the fastest on
    small matrices.

    Args:
        hermitian: complex128 Hermitian matrix; only its upper triangle is read.

    Returns:
        ``(eigenvalues, eigenvectors)``, eigenvalues ascending, eigenvectors
        as columns.

    Raises:
        numpy.linalg.LinAlgError: if LAPACK reports a failure.
    """
    eigenvalues, eigenvectors, lapack_info = _HEEVD(hermitian, compute_v=1, lower=0)
    if lapack_info != 0:
        raise np.linalg.LinAlgError(f"heevd failed with info={lapack_info}")
    return eigenvalues, eigenvectors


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

    Returns:
        ``(eigenvalues, eigenvectors)``, eigenvalues ascending, eigenvectors
        as orthonormal columns.
    """
    hermitian = np.asarray(hermitian, dtype=np.complex128)
    order = hermitian.shape[0]
    if order <= _HEEVR_MIN_ORDER:
        return _heevd(hermitian)
    workspace = _HEEVR_WORKSPACE.get(order)
    if workspace is None:
        # Query LAPACK once per order for its optimal workspace sizes.
        complex_workspace, real_workspace, integer_workspace, _ = _HEEVR_LWORK(order)
        workspace = _HEEVR_WORKSPACE[order] = dict(
            lwork=int(complex_workspace.real),
            lrwork=int(real_workspace),
            liwork=int(integer_workspace),
        )
    heevr = _HEEVR if heevr is None else heevr
    eigenvalues, eigenvectors, _, _, lapack_info = heevr(
        hermitian, compute_v=1, lower=0, **workspace
    )
    if lapack_info != 0 or (
        np.abs(eigenvectors.conj().T @ eigenvectors - np.eye(order)).max()
        > _EIGENVECTOR_TOL
    ):
        return _heevd(hermitian)
    return eigenvalues, eigenvectors


def _gram_rank(eigenvalues: np.ndarray, cutoff: float, max_bond: int | None) -> int:
    """Apply :func:`n_kept` to the eigenvalues of a Gram matrix.

    The eigenvalues of ``M M^H`` (or ``M^H M``) are the squared singular
    values of ``M``. Eigenvalues within roundoff of zero, below
    ``order * eps`` of the largest, are dropped even at ``cutoff=0``: the Gram
    matrix cannot tell them from an exact zero, and keeping them would only
    inflate the bond with noise directions. Slightly negative eigenvalues from
    roundoff are clipped to zero first.

    Args:
        eigenvalues: Gram-matrix eigenvalues in descending order.
        cutoff: ``"rsum2"`` truncation cutoff.
        max_bond: largest kept rank, or ``None`` for no cap.

    Returns:
        The number of leading eigenvectors to keep, at least 1.
    """
    eigenvalues = np.clip(eigenvalues, 0.0, None)
    noise_floor = (
        eigenvalues.size
        * np.finfo(float).eps
        * (eigenvalues[0] if eigenvalues.size else 0.0)
    )
    rank = max(int(np.count_nonzero(eigenvalues > noise_floor)), 1)
    return min(n_kept(np.sqrt(eigenvalues), cutoff, max_bond), rank)


def _split_left_isometry(matrix: np.ndarray, cutoff: float, max_bond: int | None):
    """Truncated factorization ``matrix ~ isometry @ remainder``.

    ``isometry`` has orthonormal columns: the result is the rank-``k`` SVD
    truncation ``U_k (S_k V_k^H)``, up to a gauge (a unitary) on the bond.

    The singular values come from the eigendecomposition of the Gram matrix
    on the smaller side: about a fifth cheaper than LAPACK's SVD on the
    square bond-doubled matrices of a rotation window, more on oblong ones.
    Squaring the matrix only blurs singular values below ``sqrt(eps)`` of the
    largest, the ones the ``"rsum2"`` cutoff drops anyway. When the Gram
    matrix sits on the side of ``remainder``, ``isometry`` is re-orthonormalized
    by Cholesky QR, and anything too ill-conditioned for that goes through a
    plain SVD.

    Args:
        matrix: 2d numpy array of shape ``(rows, columns)``.
        cutoff: ``"rsum2"`` truncation cutoff.
        max_bond: largest kept rank, or ``None`` for no cap.

    Returns:
        ``(isometry, remainder)`` of shapes ``(rows, k)`` and ``(k, columns)``.
    """
    n_rows, n_columns = matrix.shape
    try:
        if n_rows <= n_columns:
            # M M^H = U S^2 U^H, so U_k is the isometry outright.
            eigenvalues, eigenvectors = _eigh(matrix @ matrix.conj().T)
            rank = _gram_rank(eigenvalues[::-1], cutoff, max_bond)
            isometry = eigenvectors[:, ::-1][:, :rank]
            return isometry, isometry.conj().T @ matrix
        # M^H M = V S^2 V^H; M V_k = U_k S_k still needs orthonormalizing.
        eigenvalues, eigenvectors = _eigh(matrix.conj().T @ matrix)
        rank = _gram_rank(eigenvalues[::-1], cutoff, max_bond)
        kept_right_vectors = eigenvectors[:, ::-1][:, :rank]
        factors = _cholesky_qr(matrix @ kept_right_vectors)
        if factors is not None:
            isometry, matrix_r = factors
            return isometry, matrix_r @ kept_right_vectors.conj().T
    except np.linalg.LinAlgError:
        pass
    matrix_u, singular_values, matrix_vh = _svd(matrix)
    rank = n_kept(singular_values, cutoff, max_bond)
    return matrix_u[:, :rank], singular_values[:rank, None] * matrix_vh[:rank]


def _split_right_isometry(matrix: np.ndarray, cutoff: float, max_bond: int | None):
    """Truncated factorization ``matrix ~ remainder @ isometry``.

    ``isometry`` has orthonormal rows; it is the left split of ``matrix^H``,
    conjugate-transposed back.

    Args:
        matrix: 2d numpy array of shape ``(rows, columns)``.
        cutoff: ``"rsum2"`` truncation cutoff.
        max_bond: largest kept rank, or ``None`` for no cap.

    Returns:
        ``(remainder, isometry)`` of shapes ``(rows, k)`` and ``(k, columns)``.
    """
    isometry, remainder = _split_left_isometry(matrix.conj().T, cutoff, max_bond)
    return remainder.conj().T, isometry.conj().T


class NumpyLinalg(Linalg):
    """
    CPU factorizations: Cholesky QR and Gram-matrix truncation on BLAS, with
    Householder QR and the SVD as fallbacks (:func:`_qr`,
    :func:`_split_left_isometry`).
    """

    xp = np

    def qr(self, matrix):
        """Thin QR by :func:`_qr`."""
        return _qr(matrix)

    def svd(self, matrix):
        """Thin SVD by :func:`_svd`."""
        return _svd(matrix)

    def split_left_isometry(self, matrix, cutoff, max_bond):
        """Truncated left split by :func:`_split_left_isometry`."""
        return _split_left_isometry(matrix, cutoff, max_bond)

    def split_right_isometry(self, matrix, cutoff, max_bond):
        """Truncated right split by :func:`_split_right_isometry`."""
        return _split_right_isometry(matrix, cutoff, max_bond)


#: The default backend, every kernel's ``linalg`` unless given another.
NUMPY = NumpyLinalg()
