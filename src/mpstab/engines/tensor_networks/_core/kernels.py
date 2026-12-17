"""Backend-agnostic MPS kernels for the operations HSMPO spends its time in.

Every routine works on a list ``mps_sites`` of site tensors, each shaped
``(left_bond, physical, right_bond)``, kept in *mixed canonical form* around an
orthogonality center ``center``: sites left of the center are left-isometries
(contracting one with its conjugate over ``(left_bond, physical)`` gives the
identity), sites right of it right-isometries. That gauge is what makes both
kernels local:

- :func:`pauli_rotation` applies ``exp(-i angle/2 P)`` touching only the sites
  between the first and last non-identity letter of ``P`` (plus the sites the
  center has to travel over to get there), instead of re-sweeping the chain;
- :func:`pauli_expectation` contracts ``<psi|P|psi>`` over the same window, since
  the canonical sites outside it contract to identities.

Truncation follows quimb's default ``"rsum2"`` rule, so the states match what
``MatrixProductState.gate_with_mpo`` produces.

The kernels only shuffle and contract arrays; the factorizations and the array
module come from a :class:`Linalg`. :data:`NUMPY` is the CPU one, built on raw
LAPACK calls; a GPU engine passes its own (CuPy arrays, cuTensorNet
factorizations), and every kernel runs unchanged on its arrays.
"""

from __future__ import annotations

import os

import numpy as np

from mpstab.engines.tensor_networks._core.linalg import NUMPY, Linalg
from mpstab.pauli import PAULI_MATRICES


def bounds(pauli: str) -> tuple[int, int] | None:
    """Locate the support of a Pauli string.

    Args:
        pauli: Pauli string such as ``"IXZI"``, one letter per site.

    Returns:
        The indices ``(first, last)`` of the first and last non-identity
        letters, or ``None`` when the string is the identity everywhere.
    """
    stripped = pauli.lstrip("I")
    if not stripped:
        return None
    return len(pauli) - len(stripped), len(pauli.rstrip("I")) - 1


def apply_pauli(tensor, label: str, array_module=np):
    """Apply a one-qubit Pauli to the physical index of a site tensor.

    The Paulis are applied without a matrix product: ``X`` swaps the two
    physical slices, ``Z`` flips the sign of the ``|1>`` slice and ``Y`` does
    both with the phases ``-i`` and ``+i``.

    Args:
        tensor: site tensor of shape ``(left_bond, 2, right_bond)``.
        label: one of ``"I"``, ``"X"``, ``"Y"``, ``"Z"``.
        array_module: array module (numpy, cupy, ...) the tensor lives on.

    Returns:
        The tensor ``P[physical_out, physical_in] tensor[:, physical_in, :]``,
        same shape as ``tensor``. ``"I"`` returns ``tensor`` itself and ``"X"``
        a view; ``"Y"`` and ``"Z"`` a new complex array.

    Raises:
        ValueError: if ``label`` is not a Pauli letter.
    """
    if label == "I":
        return tensor
    if label == "X":
        return tensor[:, ::-1, :]
    output = array_module.empty(
        tensor.shape, dtype=np.result_type(tensor.dtype, np.complex64)
    )
    if label == "Z":
        output[:, 0, :] = tensor[:, 0, :]
        output[:, 1, :] = -tensor[:, 1, :]
    elif label == "Y":
        output[:, 0, :] = -1j * tensor[:, 1, :]
        output[:, 1, :] = 1j * tensor[:, 0, :]
    else:
        raise ValueError(f"Invalid Pauli label {label!r}.")
    return output


def move_center(mps_sites, center: int, target: int, linalg: Linalg = NUMPY) -> int:
    """Move the orthogonality center to ``target`` with QR steps, in place.

    Moving right, the center site is reshaped to a ``(left_bond * physical,
    right_bond)`` matrix and factorized as ``Q R``: ``Q`` becomes the new
    left-isometry and ``R`` is absorbed into the next site. Moving left is the
    mirror image, done with the QR of the transposed matrix so that the site
    left behind is a right-isometry. The represented state does not change.

    Args:
        mps_sites: site tensors ``(left_bond, physical, right_bond)``, in mixed
            canonical form around ``center``; overwritten site by site.
        center: current orthogonality center.
        target: site the center has to reach.
        linalg: array module and factorizations to run on.

    Returns:
        The new orthogonality center, ``target``.
    """
    array_module = linalg.xp
    while center < target:
        left_bond, physical_dim, right_bond = mps_sites[center].shape
        matrix_q, matrix_r = linalg.qr(
            mps_sites[center].reshape(left_bond * physical_dim, right_bond)
        )
        mps_sites[center] = matrix_q.reshape(left_bond, physical_dim, -1)
        mps_sites[center + 1] = array_module.tensordot(
            matrix_r, mps_sites[center + 1], axes=(1, 0)
        )
        center += 1
    while center > target:
        left_bond, physical_dim, right_bond = mps_sites[center].shape
        # M = R^T Q^T from the QR of M^T, so Q^T has orthonormal rows.
        matrix_q, matrix_r = linalg.qr(
            mps_sites[center].reshape(left_bond, physical_dim * right_bond).T
        )
        mps_sites[center] = matrix_q.T.reshape(-1, physical_dim, right_bond)
        mps_sites[center - 1] = array_module.tensordot(
            mps_sites[center - 1], matrix_r.T, axes=(2, 0)
        )
        center -= 1
    return center


def pauli_rotation(
    mps_sites,
    center: int,
    generator: str,
    angle: float,
    max_bond: int | None,
    cutoff: float,
    linalg: Linalg = NUMPY,
) -> int:
    """Apply ``exp(-i angle/2 generator)`` to the MPS in place.

    The rotation is ``cos(angle/2) I - i sin(angle/2) P``, a bond-2 MPO that is
    the identity outside the generator's support ``[window_start, window_end]``.
    On that window it is applied directly as a block-diagonal stack of the two
    branches (``I`` and ``P``), after which the window alone is
    re-canonicalized with QR and truncated. A one-site generator is a 2x2
    unitary and needs no truncation at all.

    Args:
        mps_sites: site tensors ``(left_bond, 2, right_bond)`` in mixed
            canonical form around ``center``; overwritten in place.
        center: current orthogonality center.
        generator: Pauli string ``P``, one letter per site.
        angle: rotation angle.
        max_bond: largest bond dimension kept, or ``None`` for no cap.
        cutoff: ``"rsum2"`` truncation cutoff (see
            :func:`~mpstab.engines.tensor_networks._core.linalg.base.n_kept`).
        linalg: array module and factorizations to run on.

    Returns:
        The new orthogonality center.
    """
    return _windowed_rotation(
        mps_sites,
        center,
        bounds(generator),
        lambda site, tensor: apply_pauli(tensor, generator[site], linalg.xp),
        angle,
        max_bond,
        cutoff,
        linalg,
    )


#: ``P (x) I`` and ``I (x) P^T`` on the vectorized index ``2 * out + in`` of an
#: operator site: left and right multiplication by ``P``.
_LEFT_PAULI = {
    label: np.kron(matrix, np.eye(2)) for label, matrix in PAULI_MATRICES.items()
}
_RIGHT_PAULI = {
    label: np.kron(np.eye(2), matrix.T) for label, matrix in PAULI_MATRICES.items()
}


def operator_conjugation(
    mps_sites,
    center: int,
    generator: str,
    angle: float,
    max_bond: int | None,
    cutoff: float,
    linalg: Linalg = NUMPY,
    kept_squared_norm_fractions=None,
) -> int:
    """Replace the MPO ``O`` by ``R^dag O R``, ``R = exp(-i angle/2 generator)``.

    The MPO is stored as an MPS whose site tensors are ``(left_bond, 4,
    right_bond)``, the physical index being ``2 * out + in``, in mixed
    canonical form for the Frobenius inner product. With ``c = cos(angle/2)``
    and ``s = sin(angle/2)``,

    ``R^dag O R = c^2 O + s^2 P O P + i c s P O - i c s O P``,

    and on the vectorized index left multiplication by ``P`` is ``P (x) I``
    and right multiplication ``I (x) P^T``, both products of one-site
    matrices. The four terms are therefore four branches of a bond-4 MPO on
    the generator's window, written into it as block tensors like the two
    branches of :func:`pauli_rotation`, and the window is truncated once.

    Only the conjugated operator is truncated. Applying ``R`` and ``R^dag``
    one after the other, each truncated, would cap the intermediate ``O R``,
    whose rank can be twice that of ``R^dag O R`` (when ``P`` commutes with
    ``O``, ``R^dag O R = O``), and truncate an operator that fits.

    Memory: before the truncation the window's inner bonds reach four times
    the operator's bond (twice for a one-sided rotation), so each window site
    holds up to 16 times the elements of a site at the cap. This is transient,
    but grows with the window: a generator spanning the whole chain at a large
    cap needs a large peak.

    Args:
        mps_sites: operator site tensors ``(left_bond, 4, right_bond)`` in
            mixed canonical form around ``center``; overwritten in place.
        center: current orthogonality center.
        generator: Pauli string ``P``, one letter per site.
        angle: rotation angle.
        max_bond: largest bond dimension kept, or ``None`` for no cap.
        cutoff: ``"rsum2"`` truncation cutoff.
        linalg: array module and factorizations to run on.
        kept_squared_norm_fractions: a list to append the squared norm the
            truncation keeps to, as a fraction of the squared norm before it;
            ``None`` to skip.

    Returns:
        The new orthogonality center.
    """
    window = bounds(generator)
    if window is None:  # a global phase, which conjugation cancels
        return center
    array_module = linalg.xp
    # In the operator's own precision, so complex64 sites stay complex64.
    dtype = np.result_type(mps_sites[window[0]].dtype, np.complex64)
    letters = set(generator) - {"I"}
    left = {
        label: linalg.asarray(_LEFT_PAULI[label].astype(dtype)) for label in letters
    }
    right = {
        label: linalg.asarray(_RIGHT_PAULI[label].astype(dtype)) for label in letters
    }

    def multiply(matrices, site, tensor):
        if generator[site] == "I":
            return tensor
        return array_module.einsum("pq,lqr->lpr", matrices[generator[site]], tensor)

    def branches(site):
        """The site tensor of the four terms: O, P O P, P O and O P."""
        tensor = mps_sites[site]
        p_o = multiply(left, site, tensor)
        o_p = multiply(right, site, tensor)
        return tensor, multiply(right, site, p_o), p_o, o_p

    # Python floats: a numpy float64 scalar would promote complex64 sites.
    cos_half_angle = float(np.cos(angle / 2))
    sin_half_angle = float(np.sin(angle / 2))
    weights = (
        cos_half_angle**2,
        sin_half_angle**2,
        1j * cos_half_angle * sin_half_angle,
        -1j * cos_half_angle * sin_half_angle,
    )

    window_start, window_end = window
    if window_start == window_end:
        # A physical-index map that keeps every isometry an isometry (it is
        # the unitary superoperator R^dag . R on one site).
        mps_sites[window_start] = sum(
            weight * term for weight, term in zip(weights, branches(window_start))
        )
        return center

    # Enter the window from whichever end the center is closer to.
    from_left = abs(center - window_start) <= abs(center - window_end)
    center = move_center(
        mps_sites, center, window_start if from_left else window_end, linalg
    )

    for site in range(window_start, window_end + 1):
        terms = branches(site)
        if site == window_start:
            # Open the four branches: (left_bond, 4, 4 * right_bond).
            mps_sites[site] = array_module.concatenate(terms, axis=2)
        elif site == window_end:
            # Close them with their weights: (4 * left_bond, 4, right_bond).
            mps_sites[site] = array_module.concatenate(
                [weight * term for weight, term in zip(weights, terms)], axis=0
            )
        else:
            # Carry the branches independently: block-diagonal in the bonds.
            left_bond, physical_dim, right_bond = terms[0].shape
            block = array_module.zeros(
                (4 * left_bond, physical_dim, 4 * right_bond), dtype=terms[0].dtype
            )
            for branch, term in enumerate(terms):
                block[
                    branch * left_bond : (branch + 1) * left_bond,
                    :,
                    branch * right_bond : (branch + 1) * right_bond,
                ] = term
            mps_sites[site] = block

    return _truncate_window(
        mps_sites,
        window,
        from_left,
        max_bond,
        cutoff,
        linalg,
        kept_squared_norm_fractions,
    )


def operator_channel(
    mps_sites,
    center: int,
    terms,
    max_bond: int | None,
    cutoff: float,
    linalg: Linalg = NUMPY,
    kept_squared_norm_fractions=None,
) -> int:
    """Replace the MPO ``O`` by ``sum_k w_k L_k O R_k``, for Pauli strings.

    This is the Heisenberg picture of a noise channel: a Pauli channel is
    ``q O + sum_P p_P P O P``, a general one ``sum_{A, B} chi[A, B] B O A``.
    As in :func:`operator_conjugation`, left and right multiplication are
    one-site matrices on the vectorized index ``2 * out + in``, so each term
    is a bond-1 MPO on the window spanned by all the strings, and the ``K``
    terms are written into it as ``K`` branches, block-diagonal in the bonds,
    then truncated once. A window of one site is a ``4 x 4`` map on that
    site's physical index and needs no truncation.

    Args:
        mps_sites: operator site tensors ``(left_bond, 4, right_bond)`` in
            mixed canonical form around ``center``; overwritten in place.
        center: current orthogonality center.
        terms: ``(weight, L, R)`` triples, ``L`` and ``R`` Pauli strings.
        max_bond: largest bond dimension kept, or ``None`` for no cap.
        cutoff: ``"rsum2"`` truncation cutoff.
        linalg: array module and factorizations to run on.
        kept_squared_norm_fractions: a list to append the squared norm the
            truncation keeps to, as a fraction of the squared norm before it;
            ``None`` to skip.

    Returns:
        The new orthogonality center.

    Example:
        A bit flip with probability ``0.1`` shrinks ``Z`` to ``0.8 Z``::

            import numpy as np
            from mpstab.engines.tensor_networks._core import kernels

            z = [np.diag([1, -1]).astype(complex).reshape(1, 4, 1)]
            terms = [(0.9, "I", "I"), (0.1, "X", "X")]
            kernels.operator_channel(z, 0, terms, None, 0.0)
            print(z[0].reshape(2, 2).real)
    """
    array_module = linalg.xp
    weights = [complex(weight) for weight, _, _ in terms]
    windows = [w for _, a, b in terms for w in (bounds(a), bounds(b)) if w]
    if not windows:  # every term is a multiple of the identity map
        mps_sites[center] = mps_sites[center] * sum(weights)
        return center
    window_start = min(start for start, _ in windows)
    window_end = max(end for _, end in windows)
    dtype = np.result_type(mps_sites[window_start].dtype, np.complex64)
    letters = {p for _, a, b in terms for p in a + b} - {"I"}
    left = {p: linalg.asarray(_LEFT_PAULI[p].astype(dtype)) for p in letters}
    right = {p: linalg.asarray(_RIGHT_PAULI[p].astype(dtype)) for p in letters}

    def branch(site, left_string, right_string):
        tensor = mps_sites[site]
        for matrices, label in ((left, left_string[site]), (right, right_string[site])):
            if label != "I":
                tensor = array_module.einsum("pq,lqr->lpr", matrices[label], tensor)
        return tensor

    if window_start == window_end:
        # A physical-index map that is not unitary: apply it at the center.
        center = move_center(mps_sites, center, window_start, linalg)
        mps_sites[window_start] = sum(
            weight * branch(window_start, a, b)
            for weight, (_, a, b) in zip(weights, terms)
        )
        return center

    from_left = abs(center - window_start) <= abs(center - window_end)
    center = move_center(
        mps_sites, center, window_start if from_left else window_end, linalg
    )
    n_terms = len(terms)
    for site in range(window_start, window_end + 1):
        branches = [branch(site, a, b) for _, a, b in terms]
        if site == window_start:
            mps_sites[site] = array_module.concatenate(branches, axis=2)
        elif site == window_end:
            mps_sites[site] = array_module.concatenate(
                [weight * term for weight, term in zip(weights, branches)], axis=0
            )
        else:
            left_bond, physical_dim, right_bond = branches[0].shape
            block = array_module.zeros(
                (n_terms * left_bond, physical_dim, n_terms * right_bond),
                dtype=branches[0].dtype,
            )
            for k, term in enumerate(branches):
                block[
                    k * left_bond : (k + 1) * left_bond,
                    :,
                    k * right_bond : (k + 1) * right_bond,
                ] = term
            mps_sites[site] = block
    return _truncate_window(
        mps_sites,
        (window_start, window_end),
        from_left,
        max_bond,
        cutoff,
        linalg,
        kept_squared_norm_fractions,
    )


def _windowed_rotation(
    mps_sites, center, window, flip, angle, max_bond, cutoff, linalg: Linalg = NUMPY
) -> int:
    """Apply ``cos(angle/2) - i sin(angle/2) F`` in place on a window of sites.

    ``F`` is a product of local involutions (``F^2 = 1``, e.g. Paulis), one per
    site of the window. As an MPO, ``cos I - i sin F`` has bond dimension 2:
    one branch carries ``I`` on every site, the other ``F``. The two branches
    are written into the window as block tensors: the first site concatenates
    ``[tensor, flipped]`` along the right bond, the last site stacks
    ``[cos * tensor, -i sin * flipped]`` along the left bond, and every site in
    between is block-diagonal, which doubles the inner bonds. The center is
    first brought to the nearer window end, the window is then swept with QR
    to the other end and truncated by SVD on the way back, so only the window
    is ever touched.

    Args:
        mps_sites: site tensors ``(left_bond, physical, right_bond)`` in mixed
            canonical form around ``center``; overwritten in place.
        center: current orthogonality center.
        window: ``(window_start, window_end)``, the first and last sites ``F``
            acts on, or ``None`` when ``F`` is the identity.
        flip: callable ``flip(site, tensor)`` returning ``tensor`` with the
            involution of ``site`` applied to its physical index.
        angle: rotation angle.
        max_bond: largest bond dimension kept, or ``None`` for no cap.
        cutoff: ``"rsum2"`` truncation cutoff.
        linalg: array module and factorizations to run on.

    Returns:
        The new orthogonality center.
    """
    array_module = linalg.xp
    # Python floats: a numpy float64 scalar would promote complex64 sites.
    cos_half_angle = float(np.cos(angle / 2))
    sin_half_angle = float(np.sin(angle / 2))

    if window is None:  # a global phase
        mps_sites[center] = mps_sites[center] * (cos_half_angle - 1j * sin_half_angle)
        return center

    window_start, window_end = window
    if window_start == window_end:
        # A physical-index unitary keeps every isometry an isometry.
        tensor = mps_sites[window_start]
        mps_sites[window_start] = cos_half_angle * tensor - 1j * sin_half_angle * flip(
            window_start, tensor
        )
        return center

    # Enter the window from whichever end the center is closer to.
    from_left = abs(center - window_start) <= abs(center - window_end)
    center = move_center(
        mps_sites, center, window_start if from_left else window_end, linalg
    )

    for site in range(window_start, window_end + 1):
        tensor = mps_sites[site]
        flipped = flip(site, tensor)
        if site == window_start:
            # Open the two branches: (left_bond, physical, 2 * right_bond).
            mps_sites[site] = array_module.concatenate([tensor, flipped], axis=2)
        elif site == window_end:
            # Close them with their weights: (2 * left_bond, physical, right_bond).
            mps_sites[site] = array_module.concatenate(
                [cos_half_angle * tensor, (-1j * sin_half_angle) * flipped], axis=0
            )
        else:
            # Carry both branches independently: block-diagonal in the bonds.
            left_bond, physical_dim, right_bond = tensor.shape
            dtype = np.result_type(tensor.dtype, flipped.dtype)
            block = array_module.zeros(
                (2 * left_bond, physical_dim, 2 * right_bond), dtype=dtype
            )
            block[:left_bond, :, :right_bond] = tensor
            block[left_bond:, :, right_bond:] = flipped
            mps_sites[site] = block

    return _truncate_window(mps_sites, window, from_left, max_bond, cutoff, linalg)


def _truncate_window(
    mps_sites,
    window,
    from_left,
    max_bond,
    cutoff,
    linalg: Linalg = NUMPY,
    kept_squared_norm_fractions=None,
) -> int:
    """Re-canonicalize a window whose bonds grew, then truncate it.

    The orthogonality center is at the window end the sites were entered from
    (``window_start`` if ``from_left``). The window is swept with QR to the
    other end and truncated by SVD on the way back, so only the window is ever
    touched.

    Args:
        mps_sites: site tensors ``(left_bond, physical, right_bond)``; the
            window's are overwritten in place.
        window: ``(window_start, window_end)``, at least two sites.
        from_left: whether the center is at ``window_start`` (else at
            ``window_end``).
        max_bond: largest bond dimension kept, or ``None`` for no cap.
        cutoff: ``"rsum2"`` truncation cutoff.
        linalg: array module and factorizations to run on.
        kept_squared_norm_fractions: a list to append the squared norm the
            truncation keeps to, as a fraction of the squared norm before it;
            ``None`` to skip.

    Returns:
        The new orthogonality center.
    """
    array_module = linalg.xp
    window_start, window_end = window

    def record(before_site, after_site):
        if kept_squared_norm_fractions is not None:
            before = float(array_module.vdot(before_site, before_site).real)
            after = squared_norm(mps_sites, after_site, linalg)
            kept_squared_norm_fractions.append(after / before if before > 0 else 1.0)

    if from_left:
        # QR the window into left-isometries, then truncate sweeping back.
        move_center(mps_sites, window_start, window_end, linalg)
        before = mps_sites[window_end]
        for site in range(window_end, window_start, -1):
            left_bond, physical_dim, right_bond = mps_sites[site].shape
            remainder, isometry = linalg.split_right_isometry(
                mps_sites[site].reshape(left_bond, physical_dim * right_bond),
                cutoff,
                max_bond,
            )
            mps_sites[site] = isometry.reshape(-1, physical_dim, right_bond)
            mps_sites[site - 1] = array_module.tensordot(
                mps_sites[site - 1], remainder, axes=(2, 0)
            )
        record(before, window_start)
        return window_start

    # Mirror image: QR into right-isometries, then truncate sweeping right.
    move_center(mps_sites, window_end, window_start, linalg)
    before = mps_sites[window_start]
    for site in range(window_start, window_end):
        left_bond, physical_dim, right_bond = mps_sites[site].shape
        isometry, remainder = linalg.split_left_isometry(
            mps_sites[site].reshape(left_bond * physical_dim, right_bond),
            cutoff,
            max_bond,
        )
        mps_sites[site] = isometry.reshape(left_bond, physical_dim, -1)
        mps_sites[site + 1] = array_module.tensordot(
            remainder, mps_sites[site + 1], axes=(1, 0)
        )
    record(before, window_end)
    return window_end


def _rotation_matrix(letters: str, angle: float) -> np.ndarray:
    """Build the dense matrix of ``exp(-i angle/2 P)`` on the sites of ``letters``.

    ``P`` is the tensor product of the letters, the first letter being the most
    significant qubit. Since ``P^2 = 1``, the exponential is
    ``cos(angle/2) 1 - i sin(angle/2) P``.

    Args:
        letters: the Pauli string ``P``, one letter (``I``, ``X``, ``Y``, ``Z``)
            per site, usually one or two sites.
        angle: rotation angle.

    Returns:
        The ``2**len(letters)``-dimensional square matrix of the rotation.
    """
    pauli_product = np.ones((1, 1), dtype=complex)
    for letter in letters:
        pauli_product = np.kron(pauli_product, PAULI_MATRICES[letter])
    identity = np.eye(len(pauli_product), dtype=complex)
    return np.cos(angle / 2) * identity - 1j * np.sin(angle / 2) * pauli_product


def fuse_local_rotations(rotations) -> list:
    """Group the local rotations of a chain into dense one- and two-site gates.

    A Pauli rotation whose non-identity letters lie on one site, or on two
    neighbouring sites, is a small dense gate. Consecutive such rotations on the
    same one or two sites can be multiplied together into a single gate, which
    is then applied (and, with truncation, compressed) once instead of once per
    rotation.

    A rotation joins the last operation touching its sites when that operation
    is a gate and the two together still fit on one pair of neighbouring sites.
    No operation in between touches those sites, so moving the rotation there is
    exact. Only non-identity letters count as touching a site. Without
    truncation the fused chain prepares exactly the same state as the original.

    Args:
        rotations: ``(generator, angle)`` pairs in the order they are applied,
            ``generator`` a Pauli string with one letter per site.

    Returns:
        The operations to apply in order, each one of

        - ``("rot", generator, angle)``: a rotation left as it is;
        - ``("gate", site, matrix)``: a dense gate, a ``2x2`` matrix on
          ``site`` or a ``4x4`` matrix on ``site, site + 1`` (``site`` the most
          significant qubit).
    """
    operations = []
    # site -> index in ``operations`` of the last operation acting on it
    last_operation_on_site = {}
    for generator, angle in rotations:
        window = bounds(generator)
        touched_sites = (
            []
            if window is None
            else [
                site
                for site in range(window[0], window[1] + 1)
                if generator[site] != "I"
            ]
        )
        if window is None or window[1] - window[0] > 1:
            # A global phase or a rotation spanning more than two sites: keep it.
            for site in touched_sites:
                last_operation_on_site[site] = len(operations)
            operations.append(("rot", generator, angle))
            continue
        window_start, window_end = window
        target_index = max(
            (last_operation_on_site.get(site, -1) for site in touched_sites),
            default=-1,
        )
        if target_index >= 0 and operations[target_index][0] == "gate":
            _, gate_start, gate_matrix = operations[target_index]
            gate_width = int(np.log2(len(gate_matrix)))
            merged_start = min(gate_start, window_start)
            merged_end = max(gate_start + gate_width - 1, window_end)
            if merged_end - merged_start <= 1:
                # Both fit on one pair of neighbouring sites: multiply them.
                operations[target_index] = (
                    "gate",
                    merged_start,
                    _compose(
                        gate_matrix,
                        gate_start,
                        gate_width,
                        generator[window_start : window_end + 1],
                        window_start,
                        angle,
                        merged_start,
                        merged_end,
                    ),
                )
                # A later operation may already act on the gate's other site:
                # it stays the last one there.
                for site in range(merged_start, merged_end + 1):
                    last_operation_on_site[site] = max(
                        last_operation_on_site.get(site, -1), target_index
                    )
                continue
        gate_matrix = _rotation_matrix(generator[window_start : window_end + 1], angle)
        for site in range(window_start, window_end + 1):
            last_operation_on_site[site] = len(operations)
        operations.append(("gate", window_start, gate_matrix))
    return operations


def _compose(
    gate_matrix,
    gate_start,
    gate_width,
    letters,
    rotation_start,
    angle,
    merged_start,
    merged_end,
) -> np.ndarray:
    """Multiply a rotation onto an earlier gate, both on the sites of one pair.

    The product is ``R @ gate_matrix``: the gate acts first, the rotation after.
    When either factor covers only one of the sites ``merged_start..merged_end``,
    it is first widened with an identity on the other site.

    Args:
        gate_matrix: the earlier gate, on ``gate_width`` sites from
            ``gate_start``.
        gate_start: first site of the earlier gate.
        gate_width: number of sites of the earlier gate (1 or 2).
        letters: the Pauli letters of the rotation ``R``, from ``rotation_start``.
        rotation_start: first site of the rotation.
        angle: rotation angle.
        merged_start: first site of the merged gate.
        merged_end: last site of the merged gate.

    Returns:
        The matrix of the merged gate on ``merged_start..merged_end``.
    """
    if merged_end - merged_start + 1 > gate_width:  # widen the earlier gate
        gate_matrix = (
            np.kron(gate_matrix, np.eye(2))
            if gate_start == merged_start
            else np.kron(np.eye(2), gate_matrix)
        )
    rotation = _rotation_matrix(letters, angle)
    if len(letters) < merged_end - merged_start + 1:
        rotation = (
            np.kron(rotation, np.eye(2))
            if rotation_start == merged_start
            else np.kron(np.eye(2), rotation)
        )
    return rotation @ gate_matrix


def bond_bound(ops: list, nqubits: int) -> tuple[int, int]:
    """Bound the bond dimensions a fused chain can reach from a product state.

    The bound is computed cut by cut, in ``log2`` (bits) of the bond dimension:

    - a rotation is an operator of bond dimension 2 across its span, so it at
      most doubles every cut inside the span (one bit);
    - a two-site gate multiplies its cut by at most its operator Schmidt rank
      (2 for a single rotation or a CNOT-S-CNOT block, up to 4);
    - a one-site gate changes no cut;
    - a cut with ``k`` sites on its smaller side never exceeds ``2**k``.

    Args:
        ops: operations from :func:`fuse_local_rotations`.
        nqubits: number of sites of the chain.

    Returns:
        ``(max, sum)`` over the cuts of the ``log2`` bond-dimension bound.
    """
    if nqubits < 2:
        return 0, 0
    # An operation spanning sites a..b adds bits to every cut inside it: record
    # +bits at a and -bits at b, and the cumulative sum gives the bits per cut.
    bit_differences = np.zeros(nqubits, dtype=int)
    for kind, first, second in ops:
        if kind == "rot":
            generator = first
            window = bounds(generator)
            if window is not None and window[1] > window[0]:
                bit_differences[window[0]] += 1
                bit_differences[window[1]] -= 1
        elif len(second) == 4:
            site, gate_matrix = first, second
            # Operator Schmidt rank across the cut: reorder the 4x4 matrix as
            # (out_left, in_left) x (out_right, in_right) and count its singular
            # values above roundoff.
            operator_singular_values = np.linalg.svd(
                gate_matrix.reshape(2, 2, 2, 2).transpose(0, 2, 1, 3).reshape(4, 4),
                compute_uv=False,
            )
            schmidt_rank = np.count_nonzero(
                operator_singular_values > 1e-12 * operator_singular_values[0]
            )
            bits = int(np.ceil(np.log2(schmidt_rank)))
            bit_differences[site] += bits
            bit_differences[site + 1] -= bits
    bits_per_cut = np.cumsum(bit_differences)[: nqubits - 1]
    smaller_side = np.minimum(np.arange(1, nqubits), np.arange(nqubits - 1, 0, -1))
    log_bounds = np.minimum(bits_per_cut, smaller_side)
    return int(log_bounds.max()), int(log_bounds.sum())


def apply_gate(
    mps_sites, center: int, site: int, matrix, max_bond, cutoff, linalg: Linalg = NUMPY
) -> int:
    """Apply a dense one- or two-site gate to the MPS in place.

    A ``2x2`` gate on ``site`` acts on the physical index only, so every
    isometry stays an isometry and nothing needs truncating. A ``4x4`` gate on
    ``site, site + 1`` is applied the TEBD way: the orthogonality center is
    moved to ``site``, the two site tensors are contracted into one
    ``(left_bond, 2, 2, right_bond)`` block, the gate acts on its two physical
    indices, and the block is split back into two sites with the truncation
    rule of :func:`~mpstab.engines.tensor_networks._core.linalg.base.n_kept`.

    Args:
        mps_sites: site tensors ``(left_bond, 2, right_bond)`` in mixed
            canonical form around ``center``; replaced in place.
        center: current orthogonality center.
        site: the (first) site the gate acts on.
        matrix: the gate, ``2x2`` or ``4x4`` (``site`` the most significant
            qubit).
        max_bond: largest bond dimension kept, or ``None`` for no cap.
        cutoff: relative singular-value cutoff (``"rsum2"`` rule).
        linalg: array module and factorizations to run on.

    Returns:
        The new orthogonality center.
    """
    array_module = linalg.xp
    # In the state's own precision: a complex128 gate would promote complex64.
    dtype = np.result_type(mps_sites[site].dtype, np.complex64)
    gate = linalg.asarray(np.asarray(matrix, dtype=dtype))
    if len(matrix) == 2:
        mps_sites[site] = array_module.einsum("pq,lqr->lpr", gate, mps_sites[site])
        return center
    center = move_center(mps_sites, center, site, linalg)
    left_bond, right_bond = mps_sites[site].shape[0], mps_sites[site + 1].shape[2]
    # (left_bond, physical_a, physical_b, right_bond)
    two_site_block = array_module.tensordot(
        mps_sites[site], mps_sites[site + 1], axes=(2, 0)
    )
    # The gate's input indices (2, 3) meet the block's physical indices (1, 2):
    # result (out_a, out_b, left_bond, right_bond).
    two_site_block = array_module.tensordot(
        gate.reshape(2, 2, 2, 2), two_site_block, axes=([2, 3], [1, 2])
    )
    block_matrix = two_site_block.transpose(2, 0, 1, 3).reshape(
        left_bond * 2, 2 * right_bond
    )
    isometry, remainder = linalg.split_left_isometry(block_matrix, cutoff, max_bond)
    mps_sites[site] = isometry.reshape(left_bond, 2, -1)
    mps_sites[site + 1] = remainder.reshape(-1, 2, right_bond)
    return site + 1


def pauli_expectation(
    mps_sites, center: int, pauli: str, linalg: Linalg = NUMPY
) -> complex:
    """Compute the unnormalized expectation value ``<psi|P|psi>``.

    In mixed canonical form, every isometry contracts with its conjugate to
    the identity, so only the sites from the support's ends to the
    orthogonality center have to be contracted. The environment is swept left
    to right over that range, carrying a ``(bra_bond, ket_bond)`` matrix.

    Args:
        mps_sites: site tensors ``(left_bond, 2, right_bond)`` in mixed
            canonical form around ``center``.
        center: orthogonality center.
        pauli: Pauli string ``P``, one letter per site.
        linalg: array module and factorizations to run on.

    Returns:
        ``<psi|P|psi>``, not divided by ``<psi|psi>``.
    """
    array_module = linalg.xp
    window = bounds(pauli)
    if window is None:
        return complex(array_module.vdot(mps_sites[center], mps_sites[center]))

    contraction_start = min(window[0], center)
    contraction_end = max(window[1], center)
    environment = None
    for site in range(contraction_start, contraction_end + 1):
        ket_site = apply_pauli(mps_sites[site], pauli[site], array_module)
        if environment is not None:
            ket_site = array_module.tensordot(environment, ket_site, axes=(1, 0))
        environment = array_module.tensordot(
            mps_sites[site].conj(), ket_site, axes=([0, 1], [0, 1])
        )
    return complex(array_module.trace(environment))


#: Bytes of left environments :func:`pauli_expectations_from` keeps for reuse.
ENVIRONMENT_BUDGET = 256 * 2**20


def pauli_expectations_from(
    mps_sites,
    center: int,
    paulis: list,
    linalg: Linalg = NUMPY,
    budget: int = ENVIRONMENT_BUDGET,
) -> np.ndarray:
    """Compute ``<psi|P|psi>`` for many Pauli strings, sharing common prefixes.

    Every string must have its support start at the orthogonality center or
    later; each value is the one :func:`pauli_expectation` gives.

    The left environment after a site depends only on the letters up to that
    site. So the strings are visited in lexicographic order, and each one
    reuses the environments of the longest prefix it shares with the string
    before it: ``XZ``, ``XZZ``, ``XZZZ`` cost their total length once, not each.
    At most ``budget`` bytes of environments are kept; past that, a string
    recomputes from the deepest environment still kept.

    Args:
        mps_sites: site tensors ``(left_bond, 2, right_bond)`` in mixed
            canonical form around ``center``.
        center: orthogonality center.
        paulis: Pauli strings, one letter per site.
        linalg: array module and factorizations to run on.
        budget: largest number of bytes of environments kept for reuse.

    Returns:
        The unnormalized expectation values, in the order of ``paulis``.
    """
    array_module = linalg.xp
    values = np.empty(len(paulis), dtype=complex)
    # environment_stack[m]: left environment after site ``center + m``
    environment_stack, kept_bytes = [], 0
    previous_pauli = None
    for string_index in sorted(range(len(paulis)), key=paulis.__getitem__):
        pauli = paulis[string_index]
        window = bounds(pauli)
        if window is None:
            values[string_index] = complex(
                array_module.vdot(mps_sites[center], mps_sites[center])
            )
            continue
        contraction_end = max(window[1], center)
        n_shared = 0
        if previous_pauli is not None:
            n_shared = len(
                os.path.commonprefix([previous_pauli[center:], pauli[center:]])
            )
        # Drop the environments past the shared prefix (or past this string).
        while len(environment_stack) > min(n_shared, contraction_end - center + 1):
            kept_bytes -= environment_stack.pop().nbytes
        environment = environment_stack[-1] if environment_stack else None
        for site in range(center + len(environment_stack), contraction_end + 1):
            ket_site = apply_pauli(mps_sites[site], pauli[site], array_module)
            if environment is not None:
                ket_site = array_module.tensordot(environment, ket_site, axes=(1, 0))
            environment = array_module.tensordot(
                mps_sites[site].conj(), ket_site, axes=([0, 1], [0, 1])
            )
            if (
                len(environment_stack) == site - center
                and kept_bytes + environment.nbytes <= budget
            ):
                environment_stack.append(environment)
                kept_bytes += environment.nbytes
        values[string_index] = complex(array_module.trace(environment))
        previous_pauli = pauli
    return values


def squared_norm(mps_sites, center: int, linalg: Linalg = NUMPY) -> float:
    """Compute ``<psi|psi>``, which in mixed canonical form is the center's norm.

    Args:
        mps_sites: site tensors in mixed canonical form around ``center``.
        center: orthogonality center.
        linalg: array module and factorizations to run on.

    Returns:
        The squared norm of the state.
    """
    return float(linalg.xp.vdot(mps_sites[center], mps_sites[center]).real)


def pauli_transitions(bra, ket, paulis, linalg: Linalg = NUMPY) -> np.ndarray:
    """Compute the unnormalized ``<bra|P|ket>`` for many Pauli strings.

    The two states have different gauges, so nothing outside a string's
    support contracts away. Instead, the identity environments from both ends
    are built once for all the strings, each by a sweep that is correct in any
    gauge and only as far as the strings need, and each string then contracts
    only its own support between them.

    Args:
        bra: site tensors ``(left_bond, 2, right_bond)`` of the bra state.
        ket: site tensors of the ket state, as many as the bra's.
        paulis: Pauli strings, one letter per site.
        linalg: array module and factorizations to run on.

    Returns:
        Complex numpy array with ``<bra|P|ket>`` for each string of ``paulis``.

    Raises:
        ValueError: if the two states have different numbers of sites.
    """
    array_module = linalg.xp
    if len(bra) != len(ket):
        raise ValueError(f"The bra has {len(bra)} sites, the ket {len(ket)}.")
    n_sites = len(ket)
    windows = [bounds(pauli) or (0, 0) for pauli in paulis]
    trivial_environment = array_module.ones((1, 1), dtype=ket[0].dtype)
    # left_environments[site]: sites before ``site``, as (bra_bond, ket_bond).
    left_environments = [trivial_environment]
    for site in range(max((start for start, _ in windows), default=0)):
        left_environments.append(
            _transfer_right(left_environments[-1], bra[site], ket[site], array_module)
        )
    # right_environments[site]: sites from ``site`` on, as (bra_bond, ket_bond).
    right_environments = {n_sites: trivial_environment}
    smallest_window_end = min((end for _, end in windows), default=n_sites - 1)
    for site in range(n_sites - 1, smallest_window_end, -1):
        # (ket_left_bond, physical, bra_right_bond)
        ket_with_right = array_module.tensordot(
            ket[site], right_environments[site + 1], axes=(2, 1)
        )
        right_environments[site] = array_module.tensordot(
            bra[site].conj(), ket_with_right, axes=([1, 2], [1, 2])
        )

    values = np.empty(len(paulis), dtype=complex)
    for string_index, (pauli, (window_start, window_end)) in enumerate(
        zip(paulis, windows)
    ):
        environment = left_environments[window_start]
        for site in range(window_start, window_end + 1):
            environment = _transfer_right(
                environment,
                bra[site],
                apply_pauli(ket[site], pauli[site], array_module),
                array_module,
            )
        values[string_index] = complex(
            array_module.sum(environment * right_environments[window_end + 1])
        )
    return values


def _transfer_right(environment, bra_site, ket_site, array_module=np):
    """Extend a left environment of ``<bra|ket>`` over one more site.

    Args:
        environment: left environment of shape ``(bra_bond, ket_bond)``.
        bra_site: bra site tensor ``(left_bond, physical, right_bond)``; it is
            conjugated here.
        ket_site: ket site tensor ``(left_bond, physical, right_bond)``.
        array_module: array module the tensors live on.

    Returns:
        The environment including this site, ``(bra_right_bond,
        ket_right_bond)``.
    """
    # (bra_left_bond, physical, ket_right_bond)
    ket_site = array_module.tensordot(environment, ket_site, axes=(1, 0))
    return array_module.tensordot(bra_site.conj(), ket_site, axes=([0, 1], [0, 1]))


def operator_expectation(mps_sites, operator_sites, linalg: Linalg = NUMPY) -> complex:
    """Compute the unnormalized ``<psi|O|psi>`` for an MPO ``O``.

    A full left-to-right sweep carries a three-leg environment ``(bra_bond,
    operator_bond, ket_bond)``. At each site the ket tensor, the operator
    tensor and the conjugated bra tensor are absorbed into it one at a time,
    which keeps every intermediate small.

    Args:
        mps_sites: state site tensors ``(left_bond, 2, right_bond)``.
        operator_sites: MPO site tensors ``(left_bond, 4, right_bond)``, the
            middle index being ``2 * out + in``.
        linalg: array module and factorizations to run on.

    Returns:
        ``<psi|O|psi>``, not divided by ``<psi|psi>``.

    Raises:
        ValueError: if the operator and the state have different numbers of
            sites.
    """
    array_module = linalg.xp
    if len(mps_sites) != len(operator_sites):
        raise ValueError(
            f"The operator acts on {len(operator_sites)} sites, "
            f"the state has {len(mps_sites)}."
        )
    # (bra_bond, operator_bond, ket_bond)
    environment = array_module.ones((1, 1, 1), dtype=mps_sites[0].dtype)
    for state_site, operator_site in zip(mps_sites, operator_sites):
        environment = _operator_transfer_right(
            environment, state_site, operator_site, state_site, array_module
        )
    return complex(environment[0, 0, 0])


def _operator_transfer_right(
    environment, bra_site, operator_site, ket_site, array_module=np
):
    """Extend a left environment of ``<bra|O|ket>`` over one more site.

    Args:
        environment: left environment ``(bra_bond, operator_bond, ket_bond)``.
        bra_site: bra site tensor ``(left_bond, 2, right_bond)``; it is
            conjugated here.
        operator_site: MPO site tensor ``(left_bond, 4, right_bond)``, the
            middle index ``2 * out + in``.
        ket_site: ket site tensor ``(left_bond, 2, right_bond)``.
        array_module: array module the tensors live on.

    Returns:
        The environment including this site, ``(bra_right_bond,
        operator_right_bond, ket_right_bond)``.
    """
    # (operator_left, out, in, operator_right)
    operator_site = operator_site.reshape(
        operator_site.shape[0], 2, 2, operator_site.shape[-1]
    )
    # (bra_left, operator_left, in, ket_right)
    partial = array_module.tensordot(environment, ket_site, axes=(2, 0))
    # (bra_left, ket_right, out, operator_right)
    partial = array_module.tensordot(partial, operator_site, axes=([1, 2], [0, 2]))
    # (bra_right, ket_right, operator_right)
    partial = array_module.tensordot(bra_site.conj(), partial, axes=([0, 1], [0, 2]))
    return partial.transpose(0, 2, 1)


def _operator_transfer_left(
    environment, bra_site, operator_site, ket_site, array_module=np
):
    """Extend a right environment of ``<bra|O|ket>`` over one more site.

    The mirror image of :func:`_operator_transfer_right`: ``environment`` is
    ``(bra_bond, operator_bond, ket_bond)`` on the site's right bonds, and the
    result is on its left bonds.
    """
    operator_site = operator_site.reshape(
        operator_site.shape[0], 2, 2, operator_site.shape[-1]
    )
    # (ket_left, in, bra_right, operator_right)
    partial = array_module.tensordot(ket_site, environment, axes=(2, 2))
    # (ket_left, bra_right, operator_left, out)
    partial = array_module.tensordot(partial, operator_site, axes=([1, 3], [2, 3]))
    # (bra_left, ket_left, operator_left)
    partial = array_module.tensordot(bra_site.conj(), partial, axes=([1, 2], [3, 1]))
    return partial.transpose(0, 2, 1)


def operator_sandwiches(
    mps_sites, operator_sites, pairs, linalg: Linalg = NUMPY
) -> np.ndarray:
    """Compute the unnormalized ``<psi|B O A|psi>`` for many Pauli pairs.

    ``A`` acts on the ket and ``B`` on the bra, so with ``A = B = P`` this is
    the expectation value of ``O`` in ``P|psi>``. As in
    :func:`pauli_transitions`, the left and right environments of
    ``<psi|O|psi>`` are built once, each only as far as the pairs need, and
    each pair contracts only the sites from the first to the last
    non-identity letter of ``A`` and ``B`` between them. Neither the state
    nor the operator has to be in any particular gauge.

    Args:
        mps_sites: state site tensors ``(left_bond, 2, right_bond)``.
        operator_sites: MPO site tensors ``(left_bond, 4, right_bond)``, the
            middle index ``2 * out + in``.
        pairs: ``(A, B)`` Pauli strings, one letter per site.
        linalg: array module and factorizations to run on.

    Returns:
        Complex numpy array with ``<psi|B O A|psi>`` for each pair.

    Example:
        With ``O = Z`` on one qubit in ``|0>``, a bit flip on both sides
        flips the sign::

            import numpy as np
            from mpstab.engines.tensor_networks._core import kernels

            state = [np.array([1, 0], dtype=complex).reshape(1, 2, 1)]
            z = [np.diag([1, -1]).astype(complex).reshape(1, 4, 1)]
            print(kernels.operator_sandwiches(state, z, [("I", "I"), ("X", "X")]))
    """
    array_module = linalg.xp
    n_sites = len(mps_sites)
    if len(operator_sites) != n_sites:
        raise ValueError(
            f"The operator acts on {len(operator_sites)} sites, "
            f"the state has {n_sites}."
        )
    windows = []
    for ket_pauli, bra_pauli in pairs:
        ends = [w for w in (bounds(ket_pauli), bounds(bra_pauli)) if w is not None]
        windows.append(
            (min(w[0] for w in ends), max(w[1] for w in ends)) if ends else (0, 0)
        )
    trivial = array_module.ones((1, 1, 1), dtype=mps_sites[0].dtype)
    left = [trivial]
    for site in range(max((start for start, _ in windows), default=0)):
        left.append(
            _operator_transfer_right(
                left[-1],
                mps_sites[site],
                operator_sites[site],
                mps_sites[site],
                array_module,
            )
        )
    right = {n_sites: trivial}
    for site in range(n_sites - 1, min((end for _, end in windows), default=0), -1):
        right[site] = _operator_transfer_left(
            right[site + 1],
            mps_sites[site],
            operator_sites[site],
            mps_sites[site],
            array_module,
        )

    values = np.empty(len(pairs), dtype=complex)
    for index, ((ket_pauli, bra_pauli), (start, end)) in enumerate(zip(pairs, windows)):
        environment = left[start]
        for site in range(start, end + 1):
            environment = _operator_transfer_right(
                environment,
                apply_pauli(mps_sites[site], bra_pauli[site], array_module),
                operator_sites[site],
                apply_pauli(mps_sites[site], ket_pauli[site], array_module),
                array_module,
            )
        values[index] = complex(array_module.sum(environment * right[end + 1]))
    return values


def pauli_sum_operator(
    paulis,
    weights,
    max_bond: int | None,
    cutoff: float,
    linalg: Linalg = NUMPY,
) -> tuple[list, int]:
    """Build ``sum_t w_t P_t`` as compressed MPO site arrays.

    The terms are stacked into one MPO of bond dimension ``len(paulis)``,
    diagonal in the bonds, which is then brought to canonical form and
    truncated in one sweep, as the kernels of this module store operators.

    Args:
        paulis: Pauli strings ``P_t``, all of the same length; the identity
            string is allowed.
        weights: the matching coefficients ``w_t``.
        max_bond: largest bond dimension kept, or ``None`` for no cap.
        cutoff: ``"rsum2"`` truncation cutoff.
        linalg: array module and factorizations to run on.

    Returns:
        ``(operator_sites, center)``: ``(left_bond, 4, right_bond)`` site
        arrays, the middle index ``2 * out + in``, in mixed canonical form for
        the Frobenius inner product around ``center``.
    """
    paulis, weights = list(paulis), np.asarray(weights, dtype=complex)
    n_sites, n_terms = len(paulis[0]), len(paulis)
    letters = np.array(
        [[PAULI_MATRICES[p].reshape(4) for p in pauli] for pauli in paulis],
        dtype=complex,
    )  # (term, site, 4)
    if n_sites == 1:
        return [linalg.asarray((weights @ letters[:, 0]).reshape(1, 4, 1))], 0
    operator_sites = []
    for site in range(n_sites):
        if site == 0:
            tensor = letters[:, site].T[None, :, :]  # (1, 4, term)
        elif site == n_sites - 1:
            tensor = (weights[:, None] * letters[:, site])[:, :, None]
        else:
            tensor = np.zeros((n_terms, 4, n_terms), dtype=complex)
            tensor[np.arange(n_terms), :, np.arange(n_terms)] = letters[:, site]
        operator_sites.append(linalg.asarray(tensor))
    center = move_center(operator_sites, n_sites - 1, 0, linalg)
    center = _truncate_window(
        operator_sites, (0, n_sites - 1), True, max_bond, cutoff, linalg
    )
    return operator_sites, center


def density_sites(mps_sites, linalg: Linalg = NUMPY) -> list:
    """Build ``|psi><psi|`` as MPO site arrays from the MPS of ``|psi>``.

    Each site is ``psi[l, out, r] psi*[l', in, r']`` with the two bonds fused,
    so a mixed-canonical MPS gives an operator in mixed canonical form for
    the Frobenius inner product, around the same center.

    Args:
        mps_sites: state site tensors ``(left_bond, 2, right_bond)``.
        linalg: array module and factorizations to run on.

    Returns:
        One ``(left_bond**2, 4, right_bond**2)`` array per site, the middle
        index ``2 * out + in``.
    """
    sites = []
    for site in mps_sites:
        left_bond, _, right_bond = site.shape
        sites.append(
            linalg.xp.einsum("aob,cid->acoibd", site, site.conj()).reshape(
                left_bond**2, 4, right_bond**2
            )
        )
    return sites


def operator_trace_product(a_sites, b_sites, linalg: Linalg = NUMPY) -> complex:
    """Compute ``Tr(A B)`` for two MPOs, in any gauge.

    Args:
        a_sites: site tensors ``(left_bond, 4, right_bond)`` of ``A``, the
            middle index ``2 * out + in``.
        b_sites: site tensors of ``B``, as many as ``A``'s.
        linalg: array module and factorizations to run on.

    Returns:
        ``Tr(A B) = sum A[o, i] B[i, o]``.

    Example:
        ``Tr(Z Z) = 2`` on one qubit::

            import numpy as np
            from mpstab.engines.tensor_networks._core import kernels

            z = [np.diag([1, -1]).astype(complex).reshape(1, 4, 1)]
            print(kernels.operator_trace_product(z, z))
    """
    array_module = linalg.xp
    environment = array_module.ones((1, 1), dtype=a_sites[0].dtype)
    for a_site, b_site in zip(a_sites, b_sites):
        environment = _trace_transfer_right(environment, a_site, b_site, array_module)
    return complex(environment[0, 0])


def pauli_pair_traces(
    a_sites, b_sites, pauli_pairs, linalg: Linalg = NUMPY
) -> list[complex]:
    """Compute ``Tr(X A Y B)`` for each pair ``(X, Y)`` of Pauli strings.

    The environments of ``Tr(A B)`` are built once from each end of the
    chain. A pair then changes only the sites where ``X`` or ``Y`` is not the
    identity, so its trace contracts just the window from the first to the
    last of them, between the left environment before the window and the
    right environment after it.

    Args:
        a_sites: site tensors ``(left_bond, 4, right_bond)`` of ``A``, the
            middle index ``2 * out + in``.
        b_sites: site tensors of ``B``, as many as ``A``'s.
        pauli_pairs: ``(X, Y)`` pairs of Pauli strings, one letter per site.
        linalg: array module and factorizations to run on.

    Returns:
        One ``Tr(X A Y B)`` per pair, in order.
    """
    array_module = linalg.xp
    n_sites = len(a_sites)
    dtype = np.result_type(a_sites[0].dtype, b_sites[0].dtype)
    # left_environments[site]: the sites before ``site``;
    # right_environments[site]: the sites from ``site`` on.
    left_environments = [array_module.ones((1, 1), dtype=dtype)]
    for a_site, b_site in zip(a_sites, b_sites):
        left_environments.append(
            _trace_transfer_right(left_environments[-1], a_site, b_site, array_module)
        )
    right_environments = [array_module.ones((1, 1), dtype=dtype)]
    for a_site, b_site in zip(reversed(a_sites), reversed(b_sites)):
        right_environments.append(
            _trace_transfer_left(right_environments[-1], a_site, b_site, array_module)
        )
    right_environments.reverse()

    letters = {letter for pair in pauli_pairs for pauli in pair for letter in pauli}
    letters -= {"I"}
    complex_dtype = np.result_type(dtype, np.complex64)
    left_matrices = {
        letter: linalg.asarray(_LEFT_PAULI[letter].astype(complex_dtype))
        for letter in letters
    }
    right_matrices = {
        letter: linalg.asarray(_RIGHT_PAULI[letter].astype(complex_dtype))
        for letter in letters
    }
    values = []
    for left_pauli, right_pauli in pauli_pairs:
        windows = [w for w in (bounds(left_pauli), bounds(right_pauli)) if w]
        if not windows:  # Tr(A B) itself
            values.append(complex(left_environments[n_sites][0, 0]))
            continue
        window_start = min(start for start, _ in windows)
        window_end = max(end for _, end in windows)
        environment = left_environments[window_start]
        for site in range(window_start, window_end + 1):
            a_site = a_sites[site]
            if left_pauli[site] != "I":
                matrix = left_matrices[left_pauli[site]]
                a_site = array_module.einsum("pq,lqr->lpr", matrix, a_site)
            if right_pauli[site] != "I":
                matrix = right_matrices[right_pauli[site]]
                a_site = array_module.einsum("pq,lqr->lpr", matrix, a_site)
            environment = _trace_transfer_right(
                environment, a_site, b_sites[site], array_module
            )
        right_environment = right_environments[window_end + 1]
        values.append(complex(array_module.sum(environment * right_environment)))
    return values


def _trace_transfer_right(environment, a_site, b_site, array_module=np):
    """Extend a left environment of ``Tr(A B)`` over one more site.

    Args:
        environment: ``(a_bond, b_bond)``, the sites before this one contracted.
        a_site: ``A``'s site tensor ``(left_bond, 4, right_bond)``.
        b_site: ``B``'s site tensor at the same site.
        array_module: the array module of the tensors.

    Returns:
        The environment ``(a_right_bond, b_right_bond)`` including this site.
    """
    a_site = a_site.reshape(a_site.shape[0], 2, 2, a_site.shape[-1])
    b_site = b_site.reshape(b_site.shape[0], 2, 2, b_site.shape[-1])
    # (b_left, out, in, a_right)
    partial = array_module.tensordot(environment, a_site, axes=(0, 0))
    # A's out meets B's in, A's in meets B's out: (a_right, b_right)
    return array_module.tensordot(partial, b_site, axes=([0, 1, 2], [0, 2, 1]))


def _trace_transfer_left(environment, a_site, b_site, array_module=np):
    """Extend a right environment of ``Tr(A B)`` over one more site.

    Args:
        environment: ``(a_bond, b_bond)``, the sites after this one contracted.
        a_site: ``A``'s site tensor ``(left_bond, 4, right_bond)``.
        b_site: ``B``'s site tensor at the same site.
        array_module: the array module of the tensors.

    Returns:
        The environment ``(a_left_bond, b_left_bond)`` including this site.
    """
    a_site = a_site.reshape(a_site.shape[0], 2, 2, a_site.shape[-1])
    b_site = b_site.reshape(b_site.shape[0], 2, 2, b_site.shape[-1])
    # (a_left, out, in, b_right)
    partial = array_module.tensordot(a_site, environment, axes=(3, 0))
    # A's out meets B's in, A's in meets B's out: (a_left, b_left)
    return array_module.tensordot(partial, b_site, axes=([1, 2, 3], [2, 1, 3]))


def multiply_pauli(sites, pauli: str, left: bool, linalg: Linalg = NUMPY) -> list:
    """Return ``P O`` (``left``) or ``O P`` as new MPO site arrays.

    A Pauli string is a product of one-site matrices, so this only changes
    the physical index of the sites where ``P`` is not the identity: no bond
    grows and no truncation is needed. ``sites`` is left untouched.

    Args:
        sites: operator site tensors ``(left_bond, 4, right_bond)``.
        pauli: Pauli string ``P``, one letter per site.
        left: multiply on the left if ``True``, on the right otherwise.
        linalg: array module and factorizations to run on.

    Returns:
        The site arrays of the product, sharing the untouched ones.
    """
    matrices = _LEFT_PAULI if left else _RIGHT_PAULI
    result = list(sites)
    for site, label in enumerate(pauli):
        if label != "I":
            dtype = np.result_type(sites[site].dtype, np.complex64)
            matrix = linalg.asarray(matrices[label].astype(dtype))
            result[site] = linalg.xp.einsum("pq,lqr->lpr", matrix, sites[site])
    return result
