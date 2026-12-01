"""
An SVD and a QR for jax whose gradients stay finite on rank-deficient matrices.

jax's own SVD derivative divides by ``s_i**2 - s_j**2`` and by ``s``, so repeated
zero singular values give ``inf`` and then ``nan``. An MPS that starts as a
product state and is evolved one rotation at a time produces exactly such
matrices at its first compressions, and whether the zeros are exact or a few ulps
off depends on the platform: ``jax.grad`` through ``HSMPO`` returned ``nan`` for
the first-layer parameters on one CI runner and was fine on others.

The rule below is jax's (``jax._src.lax.linalg._svd_jvp_rule``) with every
division made safe: where the denominator is zero the term is dropped. Those terms
only rotate within a degenerate (or null) singular subspace, where the singular
vectors are arbitrary and no output of a truncated decomposition depends on them.
"""

import autoray
import jax
import jax.numpy as jnp


def _safe_inverse(values):
    """Elementwise ``1 / values``, with ``0`` where ``values`` is zero.

    The inner ``where`` replaces zeros by 1 before dividing, so not even the
    discarded branch produces ``inf`` (which would still poison gradients).
    """
    nonzero = values != 0
    return jnp.where(nonzero, 1.0 / jnp.where(nonzero, values, 1.0), 0.0)


def _hermitian(matrix):
    """Conjugate transpose over the last two axes (batch axes are kept)."""
    return jnp.swapaxes(matrix.conj(), -1, -2)


@jax.custom_jvp
def _reduced_svd(matrix):
    """Thin SVD ``(matrix_u, singular_values, matrix_vh)`` with a safe JVP rule."""
    return jnp.linalg.svd(matrix, full_matrices=False)


@_reduced_svd.defjvp
def _reduced_svd_jvp(primals, tangents):
    """Forward-mode derivative of :func:`_reduced_svd`, finite everywhere.

    With ``A = U S V^H`` and a tangent ``dA``, the projected tangent
    ``U^H dA V`` gives the change of the singular values on its diagonal and,
    off the diagonal, the rotations of ``U`` and ``V`` divided by the gaps
    ``s_j^2 - s_i^2``. For non-square matrices, the part of ``dA`` outside the
    span of ``U`` (tall) or ``V`` (wide) adds a term divided by ``s``. Every
    division goes through :func:`_safe_inverse`, so degenerate or zero singular
    values drop their (arbitrary) contribution instead of producing ``nan``.

    Args:
        primals: ``(matrix,)``, the input of :func:`_reduced_svd`.
        tangents: ``(matrix_tangent,)``, its tangent.

    Returns:
        ``(outputs, output_tangents)``: the SVD
        ``(matrix_u, singular_values, matrix_vh)`` and the tangents of each.
    """
    (matrix,) = primals
    (matrix_tangent,) = tangents
    matrix_u, singular_values, matrix_vh = _reduced_svd(matrix)
    matrix_u_dagger, matrix_v = _hermitian(matrix_u), _hermitian(matrix_vh)

    # s_j along the last axis, broadcast over rows: element (i, j) is s_j.
    singular_values_row = singular_values[..., None, :]
    singular_values_column = jnp.swapaxes(singular_values_row, -1, -2)
    projected_tangent = matrix_u_dagger @ matrix_tangent @ matrix_v
    singular_values_tangent = jnp.real(
        jnp.diagonal(projected_tangent, axis1=-2, axis2=-1)
    )

    # inverse_gaps[i, j] = 1 / (s_j^2 - s_i^2), 0 on (near-)degenerate pairs.
    inverse_gaps = _safe_inverse(
        (singular_values_row + singular_values_column)
        * (singular_values_row - singular_values_column)
    )
    inverse_singular_values = _safe_inverse(singular_values)
    inverse_singular_values_diagonal = inverse_singular_values[..., None, :] * jnp.eye(
        singular_values.shape[-1], dtype=singular_values.dtype
    )

    # Element (i, j) of the projected tangent times s_j, and times s_i.
    tangent_scaled_by_column = (
        singular_values_row.astype(matrix.dtype) * projected_tangent
    )
    tangent_scaled_by_row = (
        singular_values_column.astype(matrix.dtype) * projected_tangent
    )
    # The anti-Hermitian diagonal of the projected tangent: a phase rotation of
    # each singular vector pair, which complex inputs need.
    diagonal_phase_term = (
        0.5
        * (projected_tangent - _hermitian(projected_tangent))
        * inverse_singular_values_diagonal.astype(matrix.dtype)
    )
    matrix_u_tangent = matrix_u @ (
        inverse_gaps.astype(matrix.dtype)
        * (tangent_scaled_by_column + _hermitian(tangent_scaled_by_column))
        + diagonal_phase_term
    )
    matrix_v_tangent = matrix_v @ (
        inverse_gaps.astype(matrix.dtype)
        * (tangent_scaled_by_row + _hermitian(tangent_scaled_by_row))
    )

    n_rows, n_columns = matrix.shape[-2:]
    inverse_singular_values_row = inverse_singular_values[..., None, :].astype(
        matrix.dtype
    )
    if n_rows > n_columns:
        # Tall matrix: the part of dA V outside the column space of U.
        tangent_times_v = matrix_tangent @ matrix_v
        matrix_u_tangent = (
            matrix_u_tangent
            + (tangent_times_v - matrix_u @ (matrix_u_dagger @ tangent_times_v))
            * inverse_singular_values_row
        )
    if n_columns > n_rows:
        # Wide matrix: the part of dA^H U outside the row space of V^H.
        tangent_dagger_times_u = _hermitian(matrix_tangent) @ matrix_u
        matrix_v_tangent = (
            matrix_v_tangent
            + (tangent_dagger_times_u - matrix_v @ (matrix_vh @ tangent_dagger_times_u))
            * inverse_singular_values_row
        )

    return (matrix_u, singular_values, matrix_vh), (
        matrix_u_tangent,
        singular_values_tangent,
        _hermitian(matrix_v_tangent),
    )


def safe_svd(a, full_matrices=False, compute_uv=True, **kwargs):
    """Drop-in for ``jnp.linalg.svd`` whose derivative never produces ``nan``.

    Reduced decompositions with singular vectors go through
    :func:`_reduced_svd`, whose derivative tolerates repeated or zero singular
    values; every other request is delegated to ``jnp.linalg.svd`` unchanged.
    The signature mirrors ``jnp.linalg.svd`` so that autoray can call it in its
    place.

    Args:
        a: matrix (or batch of matrices) to decompose.
        full_matrices: whether to return the full, square singular vectors.
        compute_uv: whether to return the singular vectors at all.
        **kwargs: further options of ``jnp.linalg.svd``.

    Returns:
        What ``jnp.linalg.svd`` returns for the same arguments.
    """
    if full_matrices or not compute_uv or kwargs:
        return jnp.linalg.svd(
            a, full_matrices=full_matrices, compute_uv=compute_uv, **kwargs
        )
    return _reduced_svd(a)


def safe_qr(a, mode="reduced", **kwargs):
    """
    Drop-in for ``jnp.linalg.qr`` whose derivative is finite on rank-deficient input.

    jax differentiates a QR by solving against ``R``, which has a zero on its
    diagonal when the input has a zero or dependent column; the solve then returns
    ``nan`` (``invalid value (nan) encountered in triangular_solve``). Such
    columns come from compressing an MPS that is still partly a product state.
    There is no smooth derivative there (the ``Q`` column of a zero column is an
    arbitrary direction), so no rule can fix it: instead a degenerate input is
    nudged by a fixed, generic matrix of relative size ``sqrt(eps)``, after which
    ``R`` is invertible and jax's own rule applies. The nudge is the balance point
    between the value error (``~ sqrt(eps)``) and the derivative's rounding error
    (``~ eps / sqrt(eps)``): about 3e-4 in float32 but 1e-8 in float64, which is why
    differentiating through this wants ``jax.enable_x64``. Inputs that are not
    degenerate, which is almost all of them, are untouched.

    A wide matrix ``A = [A1 | A2]``, ``A1`` square, is factorized as
    ``A1 = Q R1`` and ``R = [R1 | Q^H A2]``: jax has no derivative rule for the
    QR of a wide matrix, which quimb's compressions ask for, while this one
    only needs the square QR's. ``Q`` is square and unitary, so ``Q R = A``
    exactly.

    Only reduced decompositions of 2d matrices are handled here; anything else
    is delegated to jax. The signature mirrors ``jnp.linalg.qr`` so that
    autoray can call it in its place.

    Args:
        a: matrix to decompose.
        mode: ``jnp.linalg.qr`` mode; only ``"reduced"`` is handled here.
        **kwargs: further options of ``jnp.linalg.qr``.

    Returns:
        ``(matrix_q, matrix_r)`` with ``matrix_q @ matrix_r = a`` (up to the
        nudge described above), or what ``jnp.linalg.qr`` returns for the
        requests delegated to it.
    """
    if mode != "reduced" or kwargs or a.ndim != 2:
        return jnp.linalg.qr(a, mode=mode, **kwargs)
    n_rows, n_columns = a.shape
    if n_rows < n_columns:
        # Wide: QR of the leading square block, the rest projected on Q.
        matrix_q, matrix_r_square = safe_qr(a[:, :n_rows])
        return matrix_q, jnp.concatenate(
            [matrix_r_square, _hermitian(matrix_q) @ a[:, n_rows:]], axis=1
        )

    float_info = jnp.finfo(a.dtype)
    nudge = jnp.sqrt(float_info.eps)
    # A gradient-free QR, only to inspect the diagonal of R.
    _, matrix_r = jnp.linalg.qr(jax.lax.stop_gradient(a), mode="reduced")
    diagonal = jnp.abs(jnp.diagonal(matrix_r))
    scale = jnp.maximum(jnp.max(diagonal), float_info.tiny)
    # Only (numerically) exact zeros: a small but finite diagonal entry is handled
    # correctly by jax's own rule, and nudging it would only add error.
    degenerate = jnp.any(diagonal <= float_info.eps**2 * scale)

    # A fixed, smooth but structureless matrix: generic enough to make any
    # degenerate input full rank, and the same on every call.
    row_indices = jnp.arange(a.shape[0])[:, None]
    column_indices = jnp.arange(a.shape[1])[None, :]
    generic = jnp.cos(
        1.0
        + 2.3 * row_indices
        + 0.7 * column_indices**2
        + 0.11 * row_indices * column_indices
    )
    nudged = a + jnp.where(degenerate, nudge * scale, 0.0).astype(
        a.dtype
    ) * generic.astype(a.dtype)
    return jnp.linalg.qr(nudged, mode="reduced")


def install():
    """Make ``autoray`` (and so quimb) use the safe SVD and QR on the jax backend.

    After this call, every ``linalg.svd`` and ``linalg.qr`` that autoray
    dispatches to jax runs :func:`safe_svd` and :func:`safe_qr` instead.
    """
    autoray.register_function("jax", "linalg.svd", safe_svd)
    autoray.register_function("jax", "linalg.qr", safe_qr)
