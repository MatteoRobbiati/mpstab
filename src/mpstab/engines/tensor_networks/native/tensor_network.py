"""
A tensor network stored as a graph, with contraction and SVD splitting.

This is the general layer of the pure-Python engine: it knows nothing about
qubits or circuits. :class:`TensorNetwork` holds numpy arrays on the nodes of a
directed multigraph and records, on every edge, which axis of each endpoint the
edge joins. Two operations change the network:

* :meth:`TensorNetwork.contract` merges two nodes by summing over the axes their
  shared edges join (``np.tensordot``), or traces a node with itself;
* :meth:`TensorNetwork.svd_decomposition` does the opposite, splitting one node
  into three (``U``, the diagonal of singular values, and ``V^dagger``).

Both keep every other edge in the network pointing at the right axis, which is
most of the bookkeeping below.
"""

from dataclasses import dataclass
from typing import Optional, Union

import networkx as nx
import numpy as np
import scipy

from mpstab.engines.tensor_networks.native.utils import (
    _bond_dimension_cut,
    _complex_conjugate,
    multi_trace,
)
from mpstab.pauli import PAULI_MATRICES


@dataclass
class TensorNetwork:
    """
    A tensor network as a graph, supporting contraction and SVD splitting.

    Tensors are numpy arrays held on the nodes of a NetworkX ``MultiDiGraph``;
    each edge records which axis of each endpoint it joins, so an edge is a
    contraction waiting to happen.
    """

    def __post_init__(self):
        """Start from an empty graph, stored in the ``tensornet`` attribute.

        Each node of ``tensornet`` carries three attributes: ``tensor`` (the
        array), ``shape`` (its shape) and ``free_directions`` (one boolean per
        axis, ``True`` while no edge uses that axis). Each edge carries
        ``directions``: the pair ``(axis on the source node, axis on the target
        node)`` that the edge joins.
        """
        self.tensornet = nx.MultiDiGraph()

    @property
    def n_tensors(self):
        """Number of tensors (nodes) currently in the network."""
        return len(self.tensornet.nodes)

    def add_tensor(self, id: str, tensor: np.ndarray):
        """
        Add a tensor as a new, unconnected node.

        Args:
            id: node name.
            tensor: the array stored on the node; all of its axes start free.
        """
        self.tensornet.add_node(
            id,
            tensor=tensor,
            shape=tensor.shape,
            free_directions=[True] * len(tensor.shape),
        )

    def add_measurement(self, id: str, alpha: float = 1.0, beta: float = 0.0):
        """
        Add the one-qubit vector ``alpha |0> + beta |1>`` as a node.

        The circuit simulator uses these as placeholder ("dummy") nodes hanging
        off each physical axis, marking where the next gate or measurement
        attaches.

        Args:
            id: node name.
            alpha: amplitude of ``|0>``.
            beta: amplitude of ``|1>``.
        """
        self.add_tensor(id=id, tensor=np.array([alpha, beta]))

    def add_pauli_pair(self, id: str, p0: str, p1: str):
        """
        Add a rank-3 tensor stacking the Pauli matrices ``p0`` and ``p1``.

        The result has shape ``(2, 2, 2)``: axis 0 selects the matrix (``0`` for
        ``p0``, ``1`` for ``p1``) and axes 1, 2 are that matrix's row and column.

        Args:
            id: node name.
            p0: label of the first Pauli matrix (``"I"``, ``"X"``, ``"Y"``,
                ``"Z"``).
            p1: label of the second Pauli matrix.
        """
        self.add_tensor(
            id=id, tensor=np.array([PAULI_MATRICES[p0], PAULI_MATRICES[p1]])
        )

    def add_copy_tensor(self, id: str, n: int):
        """
        Add the rank-3 copy tensor of dimension ``n``.

        Its entries are ``1`` when all three indices are equal and ``0``
        otherwise, so contracting it forces three bonds to carry the same value:
        it "copies" an index onto two others.

        Args:
            id: node name.
            n: dimension of each of the three axes.
        """
        tensor = np.zeros(shape=(n, n, n))
        np.fill_diagonal(tensor, 1)
        self.add_tensor(id=id, tensor=tensor)

    def complex_conjugate(self):
        """
        Conjugate every tensor in place, renaming each node ``name -> name_dg``.
        Edges are left unchanged. Used to build the bra layer from a copy of the
        ket when computing expectation values.
        """
        return _complex_conjugate(self.tensornet)

    def add_edge(
        self,
        node_in: str,
        node_out: str,
        edge_id: str,
        directions: tuple[int, int],
        **edge_metadata,
    ):
        """
        Add an edge between two tensors, marking a contraction to perform later.

        Edges are *directed*: the same ``(node_in, node_out)`` order must be used
        when the edge is contracted.

        Args:
            node_in: first tensor to connect.
            node_out: second tensor to connect.
            edge_id: name of the edge.
            directions: ``(axis of node_in, axis of node_out)`` joined by the
                edge.
            **edge_metadata: extra attributes stored on the edge.

        Raises:
            ValueError: if the joined axes have different dimensions, or either
                axis is already taken by another edge.
        """

        axis_in, axis_out = directions
        if (
            self.tensornet.nodes[node_in]["shape"][axis_in]
            != self.tensornet.nodes[node_out]["shape"][axis_out]
        ):
            raise ValueError(
                f"Incompatible connected tensor directions {directions}: "
                f"dim(T_{node_in}[{axis_in}]) != dim(T_{node_out}[{axis_out}]) "
                f"({self.tensornet.nodes[node_in]['shape'][axis_in]} != "
                f"{self.tensornet.nodes[node_out]['shape'][axis_out]})"
            )

        if not (
            self.tensornet.nodes[node_in]["free_directions"][axis_in]
            and self.tensornet.nodes[node_out]["free_directions"][axis_out]
        ):
            raise ValueError("Node directions already in use.")

        self.tensornet.add_edge(
            node_in,
            node_out,
            key=edge_id,
            directions=directions,
            **edge_metadata,
        )

        self.tensornet.nodes[node_in]["free_directions"][axis_in] = False
        self.tensornet.nodes[node_out]["free_directions"][axis_out] = False

    def remove_edge(self, node_in, node_out, edge_id):
        """
        Remove an edge, freeing the axes it occupied on both endpoints.

        Args:
            node_in: source node of the edge.
            node_out: target node of the edge.
            edge_id: name of the edge.
        """
        axis_in, axis_out = self.tensornet.edges[node_in, node_out, edge_id][
            "directions"
        ]

        self.tensornet.remove_edge(node_in, node_out, edge_id)

        self.tensornet.nodes[node_in]["free_directions"][axis_in] = True
        self.tensornet.nodes[node_out]["free_directions"][axis_out] = True

    def contract(
        self,
        node_in: str,
        node_out: str,
        edge_ids: Union[str, list[str]],
        new_node_id: str,
    ):
        """
        Contract ``node_in`` and ``node_out`` over ``edge_ids`` into one node.

        A self-loop (``node_in == node_out``) becomes a partial trace instead of
        a tensordot. Surviving edges are re-pointed at the merged node.

        The merged tensor's axes follow ``np.tensordot``: first the uncontracted
        axes of ``node_in``, in order, then those of ``node_out``.

        Args:
            node_in: source node of the edges to contract.
            node_out: target node of the edges to contract.
            edge_ids: name, or list of names, of the edges to contract; all
                must go from ``node_in`` to ``node_out``.
            new_node_id: name of the merged node. It may reuse ``node_in`` or
                ``node_out``, since the merge is built under a temporary name.
        """
        if type(edge_ids) is str:
            edge_ids = [edge_ids]

        # The axes each edge occupies on its input and its output node.
        directions_in, directions_out = [], []
        for edge_id in edge_ids:
            directions = self.tensornet.edges[node_in, node_out, edge_id]["directions"]
            directions_in.append(directions[0])
            directions_out.append(directions[1])

        for edge_id in edge_ids:
            self.remove_edge(node_in=node_in, node_out=node_out, edge_id=edge_id)

        # The merged node is first called ``0``, a name no string-named node can
        # clash with, and renamed at the end; so ``new_node_id`` can be one of
        # the two nodes being consumed.
        if node_in == node_out:
            self._partial_trace(
                node=node_in,
                new_node_id=0,
                directions_in=directions_in,
                directions_out=directions_out,
            )
        else:
            self._contract_separate_nodes(
                node_in=node_in,
                node_out=node_out,
                new_node_id=0,
                directions_in=directions_in,
                directions_out=directions_out,
            )

        nx.relabel_nodes(self.tensornet, {0: new_node_id}, copy=False)

    def svd_decomposition(
        self,
        node: str,
        left_node_id: str,
        left_node_edges: Union[str, list[str]],
        right_node_id: str,
        right_node_edges: Union[str, list[str]],
        middle_node_id: str = "Lambda",
        middle_edge_left: str = "chi",
        middle_edge_right: str = "chi",
        max_bond_dimension: Optional[int] = None,
    ):
        """
        Split a tensor by SVD, ``T = U L V*``, into three connected nodes.

        Each edge of ``node`` is handed to either the ``U`` or the ``V*`` child,
        and the two are joined through the diagonal ``L``. Edges elsewhere in the
        network are re-pointed so the network stays valid. Every axis of ``node``
        must already be assigned to an edge.

        How it works: the axes of ``node`` are permuted so that the left child's
        axes come first, then flattened into a matrix with
        ``rows = product of the left axes`` and ``columns = product of the right
        axes``. The SVD of that matrix, truncated by
        :func:`~mpstab.engines.tensor_networks.native.utils._bond_dimension_cut`,
        gives ``U`` (reshaped back to ``(*left axes, bond)``), the diagonal
        matrix of singular values ``L`` (shape ``(bond, bond)``) and ``V*``
        (reshaped back to ``(bond, *right axes)``). The edges are wired as
        ``U[last axis] -> L[0]`` and ``V*[0] -> L[1]``.

        Args:
            node: the tensor to split.
            left_node_id: name for the left unitary ``U``.
            left_node_edges: edges to hand to ``U``.
            right_node_id: name for the right unitary ``V*``.
            right_node_edges: edges to hand to ``V*``.
            middle_node_id: name for the diagonal ``L``.
            middle_edge_left: name for the ``U``-``L`` edge.
            middle_edge_right: name for the ``L``-``V*`` edge.
            max_bond_dimension: keep at most this many singular values. ``None``
                keeps the full numerical rank, discarding only zeros.

        Raises:
            ValueError: if an edge of ``node`` is assigned to neither child, or
                if more edges are assigned than ``node`` has axes.
        """

        if type(left_node_edges) is str:
            left_node_edges = [left_node_edges]

        if type(right_node_edges) is str:
            right_node_edges = [right_node_edges]

        tensor = self.tensornet.nodes[node]["tensor"]

        # Permute the axes so that the left child's come first, then flatten the
        # tensor into a (left axes) x (right axes) matrix.
        transposition_vector = self._svd_transposition_vector(
            node, left_node_edges, right_node_edges
        )
        tensor = np.ascontiguousarray(np.transpose(tensor, transposition_vector))
        n_left_axes = len(left_node_edges)
        matrix_shape = (
            np.prod(tensor.shape[:n_left_axes]),
            np.prod(tensor.shape[n_left_axes:]),
        )
        # Shapes to restore after the SVD; ``-1`` is the new bond, whose size
        # is only known once the singular values have been truncated.
        left_tensor_shape = *tensor.shape[:n_left_axes], -1
        right_tensor_shape = -1, *tensor.shape[n_left_axes:]
        matrix = np.reshape(tensor, matrix_shape)

        # SVD, then drop the smallest singular values (bond truncation).
        matrix_u, singular_values, matrix_vh = scipy.linalg.svd(
            matrix, full_matrices=False, lapack_driver="gesvd"
        )
        left_tensor, middle_tensor, right_tensor = _bond_dimension_cut(
            matrix_u, singular_values, matrix_vh, max_bond_dimension
        )

        # Fold the matrices back into tensors with the original physical axes.
        left_tensor = np.reshape(left_tensor, left_tensor_shape)
        right_tensor = np.reshape(right_tensor, right_tensor_shape)
        middle_tensor = np.diag(middle_tensor)

        # Park the original node under the temporary name ``0`` while the
        # children are added, so a child may reuse the original node's name.
        nx.relabel_nodes(self.tensornet, {node: 0}, copy=False)

        # Create the new tensors and connect them
        self.add_tensor(id=left_node_id, tensor=left_tensor)
        self.add_tensor(id=right_node_id, tensor=right_tensor)
        self.add_tensor(id=middle_node_id, tensor=middle_tensor)

        self.add_edge(
            node_in=left_node_id,
            node_out=middle_node_id,
            edge_id=middle_edge_left,
            directions=(len(left_node_edges), 0),
        )
        self.add_edge(
            node_in=right_node_id,
            node_out=middle_node_id,
            edge_id=middle_edge_right,
            directions=(0, 1),
        )

        # Hand the original node's edges to the children. The left child keeps
        # the first ``n_left_axes`` permuted axes in place; the right child's
        # axis 0 is the new bond, so its old axes are shifted.
        self._reconnect_edges(
            node=0,
            new_node_id=left_node_id,
            survived_directions=transposition_vector,
            allowed_edges=left_node_edges,
        )
        self._reconnect_edges(
            node=0,
            new_node_id=right_node_id,
            survived_directions=transposition_vector,
            shift=1 - len(left_node_edges),
            allowed_edges=right_node_edges,
        )

        self.tensornet.remove_node(0)

    def _svd_transposition_vector(
        self,
        node: str,
        left_node_edges: Union[str, list[str]],
        right_node_edges: Union[str, list[str]],
    ):
        """
        The axis permutation putting the left child's edges before the right's.

        Args:
            node: the tensor about to be split.
            left_node_edges: edges going to the left child, in the order its
                axes should have.
            right_node_edges: edges going to the right child, in order.

        Returns:
            A list whose position ``i`` holds the axis of ``node``, before the
            split, carrying the ``i``-th edge in that order.

        Raises:
            ValueError: if an edge belongs to neither child, or if more edges are
                assigned than ``node`` has axes.
        """
        transposition_vector = [-1] * (len(left_node_edges) + len(right_node_edges))

        def _record_axis(transposition_vector, edge_id, axis):
            """Store ``axis`` at the slot ``edge_id`` takes in the new order."""
            if edge_id in left_node_edges:
                transposition_vector[left_node_edges.index(edge_id)] = axis
                return

            if edge_id in right_node_edges:
                transposition_vector[
                    len(left_node_edges) + right_node_edges.index(edge_id)
                ] = axis
                return

            raise ValueError(
                f"Edge {edge_id!r} is assigned to neither SVD child; every edge "
                "must go to the left or the right one."
            )

        # On an outgoing edge ``node`` is the source, so its axis is the first
        # entry of ``directions``; on an incoming edge it is the second.
        for *_, edge_id, metadata in list(
            self.tensornet.out_edges(nbunch=node, keys=True, data=True)
        ):
            _record_axis(transposition_vector, edge_id, metadata["directions"][0])

        for *_, edge_id, metadata in list(
            self.tensornet.in_edges(nbunch=node, keys=True, data=True)
        ):
            _record_axis(transposition_vector, edge_id, metadata["directions"][1])

        if any(axis < 0 for axis in transposition_vector):
            raise ValueError(
                f"More edges were assigned to the SVD children than tensor {node} "
                "has axes."
            )

        return transposition_vector

    def _contract_separate_nodes(
        self,
        node_in: str,
        node_out: str,
        new_node_id: str,
        directions_in: list,
        directions_out: list,
    ):
        """
        Contract two distinct nodes with ``np.tensordot``, then remove them.

        Args:
            node_in: first node; its free axes come first in the result.
            node_out: second node; its free axes follow.
            new_node_id: name of the merged node.
            directions_in: contracted axes of ``node_in``.
            directions_out: contracted axes of ``node_out``, aligned with
                ``directions_in``.
        """
        # Axes not consumed by the contraction, which the merged node inherits.
        surviving_axes_in = [
            axis
            for axis in range(len(self.tensornet.nodes[node_in]["shape"]))
            if axis not in directions_in
        ]
        surviving_axes_out = [
            axis
            for axis in range(len(self.tensornet.nodes[node_out]["shape"]))
            if axis not in directions_out
        ]

        # Construct the contracted tensor (the future new node in the graph)
        new_tensor = np.tensordot(
            a=self.tensornet.nodes[node_in]["tensor"],
            b=self.tensornet.nodes[node_out]["tensor"],
            axes=(directions_in, directions_out),
        )

        # Add new node, containing contracted tensors
        self.add_tensor(id=new_node_id, tensor=new_tensor)

        # Transfer the edge connections from the old to the new node and delete it
        self._reconnect_edges(
            node=node_in,
            new_node_id=new_node_id,
            survived_directions=surviving_axes_in,
        )
        # np.tensordot puts the surviving axes of ``node_out`` after those of
        # ``node_in``, hence the shift.
        self._reconnect_edges(
            node=node_out,
            new_node_id=new_node_id,
            survived_directions=surviving_axes_out,
            shift=len(surviving_axes_in),
        )

        self.tensornet.remove_node(node_in)
        self.tensornet.remove_node(node_out)

    def _partial_trace(
        self, node: str, new_node_id: str, directions_in: list, directions_out: list
    ):
        """
        Contract a node's self-loops with :func:`multi_trace`, then remove it.

        Args:
            node: the node to trace.
            new_node_id: name of the traced node.
            directions_in: first axis of each traced pair.
            directions_out: second axis of each traced pair.
        """
        surviving_axes = [
            axis
            for axis in range(len(self.tensornet.nodes[node]["shape"]))
            if axis not in (directions_in + directions_out)
        ]

        new_tensor = multi_trace(
            tensor=self.tensornet.nodes[node]["tensor"],
            directions_in=directions_in,
            directions_out=directions_out,
        )

        # Add new node, containing contracted tensors
        self.add_tensor(id=new_node_id, tensor=new_tensor)

        # Transfer the edge connections from the old to the new node and delete it
        self._reconnect_edges(
            node=node,
            new_node_id=new_node_id,
            survived_directions=surviving_axes,
        )

        self.tensornet.remove_node(node)

    def _reconnect_edges(
        self,
        node: str,
        new_node_id: str,
        survived_directions: list,
        shift: int = 0,
        allowed_edges: Optional[list[str]] = None,
    ):
        """
        Move ``node``'s edges onto ``new_node_id``, remapping the axis they point at.

        ``survived_directions`` lists the old axes the new node kept, in its own
        axis order, and ``shift`` offsets that order when the new node is a merge
        of two tensors. ``allowed_edges``, when given, restricts which edges move.

        Example: if the new node kept old axes ``[0, 2]`` and ``shift=1``, an
        edge on old axis 2 lands on new axis ``[0, 2].index(2) + 1 = 2``.

        Args:
            node: the node whose edges are moved.
            new_node_id: the node receiving them.
            survived_directions: the old axes of ``node`` that the new node
                kept, listed in the new node's axis order.
            shift: offset added to every remapped axis.
            allowed_edges: names of the edges to move; ``None`` moves all.
        """
        for source, target, edge_id, metadata in list(
            self.tensornet.out_edges(nbunch=node, keys=True, data=True)
        ):

            if allowed_edges is not None and edge_id not in allowed_edges:
                continue

            directions = (
                # remapped onto the new node
                survived_directions.index(metadata["directions"][0]) + shift,
                # unchanged on the far endpoint
                metadata["directions"][1],
            )

            self.remove_edge(node_in=source, node_out=target, edge_id=edge_id)
            self.add_edge(
                node_in=new_node_id,
                node_out=target,
                edge_id=edge_id,
                directions=directions,
            )

        for source, target, edge_id, metadata in list(
            self.tensornet.in_edges(nbunch=node, keys=True, data=True)
        ):

            if allowed_edges is not None and edge_id not in allowed_edges:
                continue

            directions = (
                # unchanged on the far endpoint
                metadata["directions"][0],
                # remapped onto the new node
                survived_directions.index(metadata["directions"][1]) + shift,
            )

            self.remove_edge(node_in=source, node_out=target, edge_id=edge_id)
            self.add_edge(
                node_in=source,
                node_out=new_node_id,
                edge_id=edge_id,
                directions=directions,
            )
