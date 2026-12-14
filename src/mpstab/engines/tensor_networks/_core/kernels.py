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
    It is applied to that window by :func:`_zip_window`, which keeps every bond
    within ``max_bond``. A one-site generator is a 2x2 unitary and needs no
    truncation at all.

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
    the generator's window, applied by :func:`_zip_window` like the two
    branches of :func:`pauli_rotation`, which truncates once.

    Only the conjugated operator is truncated. Applying ``R`` and ``R^dag``
    one after the other, each truncated, would cap the intermediate ``O R``,
    whose rank can be twice that of ``R^dag O R`` (when ``P`` commutes with
    ``O``, ``R^dag O R = O``), and truncate an operator that fits.

    Args:
        mps_sites: operator site tensors ``(left_bond, 4, right_bond)`` in
            mixed canonical form around ``center``; overwritten in place.
        center: current orthogonality center.
        generator: Pauli string ``P``, one letter per site.
        angle: rotation angle.
        max_bond: largest bond dimension kept, or ``None`` for no cap.
        cutoff: ``"rsum2"`` truncation cutoff.
        linalg: array module and factorizations to run on.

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

    def branches(site, tensor):
        """The site tensor of the four terms: O, P O P, P O and O P."""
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
        terms = branches(window_start, mps_sites[window_start])
        mps_sites[window_start] = sum(
            weight * term for weight, term in zip(weights, terms)
        )
        return center
    return _zip_window(
        mps_sites, center, window, branches, weights, max_bond, cutoff, linalg
    )


def _windowed_rotation(
    mps_sites, center, window, flip, angle, max_bond, cutoff, linalg: Linalg = NUMPY
) -> int:
    """Apply ``cos(angle/2) - i sin(angle/2) F`` in place on a window of sites.

    ``F`` is a product of local involutions (``F^2 = 1``, e.g. Paulis), one per
    site of the window. As an MPO, ``cos I - i sin F`` has bond dimension 2:
    one branch carries ``I`` on every site, the other ``F``; :func:`_zip_window`
    applies the two.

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

    def branches(site, tensor):
        return tensor, flip(site, tensor)

    return _zip_window(
        mps_sites,
        center,
        window,
        branches,
        (cos_half_angle, -1j * sin_half_angle),
        max_bond,
        cutoff,
        linalg,
    )


def _zip_window(
    mps_sites,
    center,
    window,
    branches,
    weights,
    max_bond,
    cutoff,
    linalg: Linalg = NUMPY,
) -> int:
    """Apply a sum of local-unitary branches to a window, every bond within the cap.

    The operator is ``sum_b weights[b] F_b``, each ``F_b`` a product of one-site
    unitaries (``branches(site, tensor)`` returns ``F_b`` applied to the
    physical index of ``tensor``, for every ``b``): an MPO of bond
    ``len(weights)`` that is the identity outside the window. The window is
    swept once, ending at the end nearer the center. At each bond the swept part is
    an orthonormal basis of at most ``max_bond`` states and the part ahead is
    still exact; it is written in the basis ``F_b |right_a>`` of the branches
    ahead, whose Gram matrix ``G`` is known from one backward pass of transfer
    matrices (the ``|right_a>`` are orthonormal and the ``F_b`` unitary, so
    only the cross-branch overlaps need computing). The bond is truncated by
    the SVD of ``T sqrt(G)``, ``T`` the coefficients at that bond, which is the
    optimal truncation given the part already swept, as in a sweep of SVDs
    over the exact sum. Only ``T`` is projected on the kept singular vectors,
    so no bond, stored or carried, ever exceeds ``max_bond``. Besides the
    sites, the sweep holds the cross-branch overlaps of the window (one
    bond-by-bond matrix per pair of branches and per bond, each freed once
    the sweep has passed it) and, at one bond at a time, ``T`` and the Gram
    matrix, ``branches * max_bond`` wide, as a two-site gate holds its
    two-site tensor.

    Args:
        mps_sites: site tensors ``(left_bond, physical, right_bond)`` in mixed
            canonical form around ``center``; overwritten in place.
        center: current orthogonality center.
        window: ``(window_start, window_end)``, at least two sites.
        branches: callable ``branches(site, tensor)`` returning the tensors
            ``F_b tensor`` for every branch, each the shape of ``tensor``.
        weights: the coefficient of each branch.
        max_bond: largest bond dimension kept, or ``None`` for no cap.
        cutoff: ``"rsum2"`` truncation cutoff, on the singular values of the
            exact state at each bond.
        linalg: array module and factorizations to run on.

    Returns:
        The new orthogonality center, the window end nearer ``center``.
    """
    array_module = linalg.xp
    window_start, window_end = window
    # The sweep ends at the window end nearer the center, where the center is
    # left: it starts from the other end, so the center first crosses the window.
    to_left = abs(center - window_start) <= abs(center - window_end)
    move_center(mps_sites, center, window_end if to_left else window_start, linalg)
    # Swept right to left, a site is seen as its mirror image.
    if to_left:
        order = list(range(window_end, window_start - 1, -1))

        def oriented(tensor):
            return tensor.transpose(2, 1, 0)

    else:
        order = list(range(window_start, window_end + 1))

        def oriented(tensor):
            return tensor

    def terms_at(site):
        return [oriented(term) for term in branches(site, mps_sites[site])]

    n_branches = len(weights)
    pairs = [(a, b) for a in range(n_branches) for b in range(a + 1, n_branches)]

    # overlaps[k][(a, b)]: <right_a F_a | F_b right_b> over the sites after
    # order[k], the right_ being the (exact) sites ahead of the sweep.
    overlaps = [None] * len(order)
    ahead = None
    for k in range(len(order) - 1, 0, -1):
        terms = terms_at(order[k])
        current = {}
        for a, b in pairs:
            bra = terms[a].conj()
            if ahead is not None:
                bra = array_module.tensordot(bra, ahead[(a, b)], axes=(2, 0))
            current[(a, b)] = bra.reshape(bra.shape[0], -1) @ (
                terms[b].reshape(terms[b].shape[0], -1).T
            )
        overlaps[k - 1] = current
        ahead = current

    carry = None  # (kept_bond, branch, bond of the exact sites ahead)
    for k, site in enumerate(order[:-1]):
        terms = terms_at(site)
        if carry is None:
            coefficients = array_module.stack(terms, axis=2)
        else:
            coefficients = array_module.stack(
                [
                    array_module.tensordot(carry[:, b, :], terms[b], axes=(1, 0))
                    for b in range(n_branches)
                ],
                axis=2,
            )
        left_bond, physical_dim, _, right_bond = coefficients.shape
        matrix = coefficients.reshape(left_bond * physical_dim, n_branches * right_bond)

        # Gram matrix of the branches ahead, weights included.
        identity = array_module.eye(right_bond, dtype=matrix.dtype)
        blocks = [[None] * n_branches for _ in range(n_branches)]
        for b in range(n_branches):
            blocks[b][b] = (abs(weights[b]) ** 2) * identity
        for a, b in pairs:
            # Python complex: a numpy complex128 scalar would promote complex64.
            block = (complex(weights[a]).conjugate() * weights[b]) * overlaps[k][(a, b)]
            blocks[a][b] = block
            blocks[b][a] = block.conj().T
        # The left reduced density matrix is matrix conj(gram) matrix^H.
        gram = array_module.block(blocks).conj()
        gram_u, gram_s, _ = linalg.svd(gram)
        gram_root = (
            gram_u * array_module.sqrt(array_module.clip(gram_s, 0, None))[None, :]
        )

        isometry, _ = linalg.split_left_isometry(matrix @ gram_root, cutoff, max_bond)
        mps_sites[site] = oriented(isometry.reshape(left_bond, physical_dim, -1))
        carry = (isometry.conj().T @ matrix).reshape(-1, n_branches, right_bond)
        overlaps[k] = None

    last = order[-1]
    terms = terms_at(last)
    mps_sites[last] = oriented(
        sum(
            weights[b] * array_module.tensordot(carry[:, b, :], terms[b], axes=(1, 0))
            for b in range(n_branches)
        )
    )
    return last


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
        # (operator_left, out, in, operator_right)
        operator_site = operator_site.reshape(
            operator_site.shape[0], 2, 2, operator_site.shape[-1]
        )
        # (bra_left, operator_left, in, ket_right)
        partial = array_module.tensordot(environment, state_site, axes=(2, 0))
        # (bra_left, ket_right, out, operator_right)
        partial = array_module.tensordot(partial, operator_site, axes=([1, 2], [0, 2]))
        # (bra_right, ket_right, operator_right)
        partial = array_module.tensordot(
            state_site.conj(), partial, axes=([0, 1], [0, 2])
        )
        environment = partial.transpose(0, 2, 1)
    return complex(environment[0, 0, 0])
