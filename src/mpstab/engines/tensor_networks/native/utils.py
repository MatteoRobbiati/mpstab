"""Numerical helpers for the pure-Python tensor network."""

import networkx as nx
import numpy as np

#: Singular values below this are treated as zero when cutting a bond.
SVD_CUT = 1e-10


def multi_trace(tensor, directions_in: list[int], directions_out: list[int]):
    """
    Trace out each ``(directions_in[i], directions_out[i])`` pair of axes.

    This is how a tensor contracts with itself: an edge whose two ends sit on
    the same node joins two axes of one tensor, and contracting it means summing
    over the diagonal of those two axes, which is exactly a trace.

    ``np.trace`` handles one pair at a time and removes both traced axes, so
    every axis index after them moves down. After each trace, the indices still
    to be traced are shifted down by the number of removed axes before them, so
    that they keep pointing at the same physical axes.

    Args:
        tensor: the array to trace.
        directions_in: first axis of each pair to trace.
        directions_out: second axis of each pair, aligned with
            ``directions_in``.

    Returns:
        The array with all listed axis pairs traced out; its remaining axes
        keep their original relative order.
    """
    while directions_in:
        axis_in, axis_out = directions_in[0], directions_out[0]
        tensor = np.trace(tensor, axis1=axis_in, axis2=axis_out)
        # Each removed axis that came before ``axis`` lowers its index by one.
        directions_in = [
            axis - (axis > axis_in) - (axis > axis_out) for axis in directions_in[1:]
        ]
        directions_out = [
            axis - (axis > axis_in) - (axis > axis_out) for axis in directions_out[1:]
        ]
    return tensor


def _complex_conjugate(tensornet):
    """
    Conjugate every tensor in place, renaming each node ``name -> name_dg``.

    Used to turn a copy of a ket network into its bra: the ``_dg`` suffix
    ("dagger") keeps the two copies' node names distinct once they are merged
    into one graph.

    Args:
        tensornet: the NetworkX graph whose node tensors are conjugated.
    """
    for node in list(tensornet.nodes):
        tensornet.nodes[node]["tensor"] = np.conj(tensornet.nodes[node]["tensor"])
        nx.relabel_nodes(tensornet, {node: f"{node}_dg"}, copy=False)


def _bond_dimension_cut(matrix_u, singular_values, matrix_vh, max_bond_dimension):
    """
    Truncate an SVD to ``max_bond_dimension`` singular values, renormalising them.

    An SVD ``M = U S V^dagger`` with singular values sorted in decreasing order
    can be approximated by keeping only the largest ones: dropping the rest is
    the best low-rank approximation of ``M``. In an MPS this is how a bond is
    compressed. The kept singular values are rescaled to unit 2-norm, because
    in the canonical form they are the Schmidt coefficients of a normalised
    state.

    Values below :data:`SVD_CUT` are dropped regardless, since they are
    numerical zeros; ``max_bond_dimension=None`` keeps the full numerical rank.

    Args:
        matrix_u: left singular vectors, shape ``(rows, k)``.
        singular_values: the ``k`` singular values, in decreasing order.
        matrix_vh: right singular vectors (conjugate-transposed), shape
            ``(k, columns)``.
        max_bond_dimension: maximum number of singular values to keep, or
            ``None`` for no cap.

    Returns:
        The truncated ``(matrix_u, singular_values, matrix_vh)``, with
        ``bond_dimension`` columns, values and rows respectively.
    """
    rank = np.count_nonzero(singular_values > SVD_CUT)
    bond_dimension = (
        rank if max_bond_dimension is None else min(max_bond_dimension, rank)
    )
    retained = singular_values[:bond_dimension]
    return (
        matrix_u[:, :bond_dimension],
        retained / np.sqrt(np.sum(retained**2)),
        matrix_vh[:bond_dimension, :],
    )
