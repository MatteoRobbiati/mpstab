"""
Linear algebra over GF(2), the field of the bits ``{0, 1}`` with addition mod 2.

Clifford circuits act on Pauli strings and on computational-basis outcomes
through matrices over GF(2): the measurement frame of a Clifford and the
Hadamard-free gauge of a sampled MPS both relabel bitstrings as ``x = A z + b``
(mod 2). Matrices are 0/1 numpy arrays.
"""

import numpy as np


def gf2_matmul(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """
    ``left @ right`` (mod 2) for 0/1 matrices.

    The product runs through a single-precision BLAS product, far faster than
    an integer one, and is exact: every entry is a count of at most ``2^24``
    ones, which single precision holds exactly.

    Args:
        left: a 0/1 array ``(rows, inner)``.
        right: a 0/1 array ``(inner, columns)``, with ``inner < 2^24``.

    Returns:
        The ``(rows, columns)`` ``uint8`` product mod 2.
    """
    product = np.asarray(left, dtype=np.float32) @ np.asarray(right, dtype=np.float32)
    return (np.rint(product).astype(np.int64) & 1).astype(np.uint8)


def row_reduce(matrix: np.ndarray, column_order) -> tuple:
    """
    Reduced row echelon form over GF(2), taking pivots in ``column_order``.

    Args:
        matrix: a 0/1 array, one row per vector.
        column_order: the columns to try as pivots, in order.

    Returns:
        ``(reduced, pivot_columns)``: the reduced matrix, whose first
        ``len(pivot_columns)`` rows carry the pivots in order, each pivot
        column holding a single 1.
    """
    reduced = (np.asarray(matrix) % 2).astype(np.uint8)
    pivot_columns = []
    row = 0
    for column in column_order:
        if row == reduced.shape[0]:
            break
        candidates = np.flatnonzero(reduced[row:, column])
        if candidates.size == 0:
            continue
        pivot_row = row + candidates[0]
        reduced[[row, pivot_row]] = reduced[[pivot_row, row]]
        others = np.flatnonzero(reduced[:, column])
        others = others[others != row]
        reduced[others] ^= reduced[row]
        pivot_columns.append(column)
        row += 1
    return reduced, pivot_columns
