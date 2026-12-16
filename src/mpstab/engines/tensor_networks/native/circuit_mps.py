"""
An MPS circuit simulator built on the pure-Python tensor network.

Node and edge names
-------------------
:class:`CircuitMPS` is a :class:`TensorNetwork` whose nodes follow a fixed naming
scheme, which the methods below rely on to find the tensors they need:

* ``T{q}``: the site tensor of qubit ``q`` (Vidal's ``Gamma``). It has one
  physical axis of size 2 and one bond axis per neighbour.
* ``L{q}``: the diagonal matrix of Schmidt coefficients (Vidal's ``Lambda``) on
  the bond between qubits ``q`` and ``q + 1``.
* ``D{q}``: a "dummy" vector hanging off the physical axis of ``T{q}``. It
  marks where that axis currently ends, so the next gate can be spliced in
  between the site tensor and the dummy.

Bond edges are named after the bond and the side of ``L{q}`` they touch:
``chi{q}_l`` joins ``T{q}`` to ``L{q}`` and ``chi{q}_r`` joins ``T{q+1}`` to
``L{q}``. Physical edges are ``physical{q}``; ``v_link`` ("vertical") is the edge
between a site tensor and the operator site above it, and ``F`` is the running
result while a network is contracted down to a number.

The axis order of each tensor is not fixed: contractions permute axes, and the
edges record which axis is which. That is why every operation goes through
edge names rather than axis numbers.
"""

from copy import deepcopy
from typing import Optional

import networkx as nx
import numpy as np

from mpstab.engines.tensor_networks.native.operators import MPO
from mpstab.engines.tensor_networks.native.operators.gates import (
    CNOT,
    CZ,
    SWAP,
    CNOT_inv,
    H,
    PauliExp,
    S,
    T,
    X,
    Y,
    Z,
)
from mpstab.engines.tensor_networks.native.operators.utils import basis
from mpstab.engines.tensor_networks.native.tensor_network import TensorNetwork


class CircuitMPS(TensorNetwork):
    """
    A quantum circuit simulated as a matrix product state.

    The state is kept in Vidal canonical form -- site tensors ``T{q}`` separated
    by Schmidt-coefficient tensors ``L{q}`` -- and evolved by applying MPOs and
    re-splitting by SVD, which preserves that form. Gates are applied through
    :meth:`apply`, observables read out through :meth:`expval`.

    In Vidal form the state reads
    ``|psi> = sum T0 L0 T1 L1 ... L{n-2} T{n-1} |s0 s1 ... s{n-1}>``,
    with every ``L{q}`` holding the Schmidt coefficients of the cut after qubit
    ``q``. Keeping the coefficients explicit makes the entanglement entropy a
    direct read-out (:meth:`bipartite_entanglement_entropy`) and lets a gate be
    applied locally, without sweeping the whole chain.

    Attributes:
        n_qubits: number of qubits (sites) in the chain.
        max_bond_dimension: maximum number of Schmidt coefficients kept on any
            bond, or ``None`` for no cap.
    """

    def __init__(
        self,
        n: int,
        initial_state: Optional[str | np.ndarray] = None,
        max_bond_dimension: Optional[int] = None,
    ):
        """
        Build the MPS of a product state.

        A product state has no entanglement, so every bond has dimension 1 and
        every Schmidt matrix ``L{q}`` is the ``1 x 1`` matrix ``[[1]]``.

        Args:
            n: number of qubits, at least 2.
            initial_state: per-site amplitudes, or a string of ``0``/``1``/``+``/
                ``-`` characters. Defaults to all zeros.
            max_bond_dimension: truncation cap applied at every SVD, or ``None``
                for no cap.

        Raises:
            ValueError: on fewer than 2 qubits, or an initial state of the wrong
                length.
        """
        self.n_qubits = n
        self.max_bond_dimension = max_bond_dimension

        if initial_state is None:
            initial_state = n * "0"
        if type(initial_state) is str:
            initial_state = [basis(bit) for bit in initial_state]
        if n < 2:
            raise ValueError(f"CircuitMPS needs at least 2 qubits, got {n}.")
        if n != len(initial_state):
            raise ValueError(
                f"Initial state covers {len(initial_state)} qubits but the circuit "
                f"has {n}."
            )

        super().__init__()

        # One site tensor T{q} plus a measurement stub D{q} per qubit, with
        # Schmidt tensors L{q} on the bonds between them. Site tensors start
        # with axes (physical, right bond, left bond); the first one has no
        # left bond.
        self.add_tensor("T0", tensor=np.reshape(initial_state[0], (2, 1)))
        self.add_measurement("D0")
        self.add_edge("T0", "D0", "physical0", (0, 0))

        for qubit, qubit_amplitudes in enumerate(initial_state[1:], 1):
            self.add_tensor(f"T{qubit}", tensor=np.reshape(qubit_amplitudes, (2, 1, 1)))
            self.add_tensor(f"L{qubit-1}", tensor=np.reshape(np.array([1]), (1, 1)))
            self.add_measurement(f"D{qubit}")

            self.add_edge(f"T{qubit}", f"D{qubit}", f"physical{qubit}", (0, 0))
            self.add_edge(f"T{qubit}", f"L{qubit-1}", f"chi{qubit-1}_r", (2, 0))
            self.add_edge(f"T{qubit-1}", f"L{qubit-1}", f"chi{qubit-1}_l", (1, 1))

        # Close the last site's dangling right bond (size 1) by contracting it
        # with the vector [1], so the last site is left with (physical, left).
        self.add_tensor("tmp", tensor=np.array([1]))
        self.add_edge(f"T{n-1}", "tmp", "link", (1, 0))
        self.contract(f"T{n-1}", "tmp", "link", f"T{n-1}")

    def bipartite_entanglement_entropy(self, cut: int):
        """
        Von Neumann entanglement entropy across the bond after the first ``cut``
        sites, read straight off the Schmidt coefficients the canonical form keeps.

        With Schmidt coefficients ``lambda_k`` on that bond, the reduced density
        matrix of either half has eigenvalues ``p_k = lambda_k**2``, so the
        entropy is ``S = -sum_k p_k log(p_k)``.

        Args:
            cut: number of qubits in the left partition, from 1 to
                ``n_qubits - 1``.

        Returns:
            The entropy, in nats.

        Raises:
            ValueError: if ``cut`` leaves one partition empty.
        """
        if not 1 <= cut <= self.n_qubits - 1:
            raise ValueError(
                f"Cut {cut} leaves an empty partition; it must be between 1 and "
                f"{self.n_qubits - 1}."
            )
        spectrum = np.diagonal(self.tensornet.nodes[f"L{cut-1}"]["tensor"]) ** 2
        return np.sum(-spectrum * np.log(spectrum))

    def amplitude(self, basis_element: str):
        """
        The amplitude of a given basis element.

        Works on a copy of the state: each site tensor is first contracted with
        the requested one-qubit basis vector on its physical axis, which leaves a
        chain of matrices. The chain is then multiplied out from left to right
        into the running result ``F``: ``T0 L0 T1 L1 ... T{n-1}``.

        Args:
            basis_element: one of ``0``, ``1``, ``+`` or ``-`` per qubit.

        Returns:
            The complex amplitude ``<basis_element|psi>``.

        Raises:
            ValueError: if ``basis_element`` has the wrong length.
        """
        if len(basis_element) != self.n_qubits:
            raise ValueError(
                f"Basis element covers {len(basis_element)} qubits but the state "
                f"has {self.n_qubits}."
            )

        mps = deepcopy(self)
        # Project every physical axis onto the requested basis vector.
        for qubit, state in enumerate(basis_element):
            mps.add_tensor("measurement", tensor=basis(state))
            mps._link_to_dummy(f"D{qubit}", "measurement", 0)
            mps.contract(f"T{qubit}", "measurement", "v_link", f"T{qubit}")

        # Multiply the remaining chain of matrices from left to right.
        mps.contract("T0", "L0", "chi0_l", "F")
        for site, next_site in zip(range(mps.n_qubits), range(1, mps.n_qubits - 1)):
            mps.contract(f"T{next_site}", "F", f"chi{site}_r", "F")
            mps.contract("F", f"L{next_site}", f"chi{next_site}_l", "F")

        mps.contract(f"T{self.n_qubits-1}", "F", f"chi{self.n_qubits-2}_r", "F")
        return mps.tensornet.nodes["F"]["tensor"].item()

    def cnot(self, control, target):
        """
        Apply a CNOT gate.

        Args:
            control: control qubit.
            target: target qubit, adjacent to ``control``.
        """
        gate = CNOT if control < target else CNOT_inv
        return self.apply(gate, sorted([control, target]))

    def cz(self, control, target):
        """
        Apply a CZ gate.

        Args:
            control: first qubit.
            target: second qubit, adjacent to ``control``.
        """
        return self.apply(CZ, sorted([control, target]))

    def swap(self, control, target):
        """
        Apply a SWAP gate.

        Args:
            control: first qubit.
            target: second qubit, adjacent to ``control``.
        """
        return self.apply(SWAP, sorted([control, target]))

    def h(self, qubit):
        """Apply a Hadamard gate to ``qubit``."""
        self.apply(H, [qubit])

    def x(self, qubit):
        """Apply an X gate to ``qubit``."""
        self.apply(X, [qubit])

    def y(self, qubit):
        """Apply a Y gate to ``qubit``."""
        self.apply(Y, [qubit])

    def z(self, qubit):
        """Apply a Z gate to ``qubit``."""
        self.apply(Z, [qubit])

    def s(self, qubit):
        """Apply an S gate to ``qubit``."""
        self.apply(S, [qubit])

    def t(self, qubit):
        """Apply a T gate to ``qubit``."""
        self.apply(T, [qubit])

    def pauli_rot(self, pauli_generator, theta, qubits=None):
        """
        Apply ``exp(-i theta/2 P)`` for the Pauli string ``pauli_generator``.

        Args:
            pauli_generator: the Pauli string ``P``, as a string or a
                :class:`~mpstab.engines.stabilizers.native.pauli_string.Pauli`.
            theta: the rotation angle.
            qubits: the adjacent, ascending qubits ``P`` acts on. Defaults to
                every qubit.
        """
        self.apply(PauliExp(pauli_generator, theta), qubits)

    def expval(self, observable: MPO, sites: Optional[list[int]] = None):
        """
        Expectation value of an MPO observable.

        Sites outside the observable's support are traced out before contracting
        the bra, the observable and the ket layer by layer.

        The network contracted is the "sandwich" ``<psi| O |psi>``::

            bra:  T0_dg - L0_dg - T1_dg - ...
                    |              |
            obs:   O0  ---------  O1   - ...
                    |              |
            ket:   T0  -  L0   -  T1   - ...

        Because the state is in canonical form, the sites left and right of the
        observable contract to the identity, so only the observable's sites
        (plus the Schmidt matrices at the two boundaries) are kept. The bra and
        ket are then joined directly across the open boundary bonds, and the
        three layers are contracted column by column into ``F``.

        Args:
            observable: the observable.
            sites: the qubits it acts on, which must be adjacent and ascending.
                Defaults to every qubit.

        Returns:
            The real part of ``<psi| O |psi>``.
        """
        sites = self._check_sites(sites)

        # "Ket" MPS
        network = deepcopy(self)

        # Cut the sites outside the observable's support. The Schmidt matrix on
        # each boundary bond is absorbed into the boundary site tensor; the bond
        # towards the discarded sites is left open.
        if sites[0] > 0:
            network.remove_edge(
                f"T{sites[0]-1}", f"L{sites[0]-1}", f"chi{sites[0]-1}_l"
            )
            network.contract(
                f"T{sites[0]}", f"L{sites[0]-1}", f"chi{sites[0]-1}_r", f"T{sites[0]}"
            )

        if sites[-1] < self.n_qubits - 1:
            network.remove_edge(f"T{sites[-1]+1}", f"L{sites[-1]}", f"chi{sites[-1]}_r")
            network.contract(
                f"T{sites[-1]}", f"L{sites[-1]}", f"chi{sites[-1]}_l", f"T{sites[-1]}"
            )

        # Absorb the Schmidt matrices between the observable's sites into the
        # site to their right.
        for site in sites[1:]:
            network.contract(f"T{site}", f"L{site-1}", f"chi{site-1}_r", f"T{site}")

        # "Bra" MPS: the conjugated copy, with every node renamed to ``*_dg``.
        bra_network = deepcopy(network)
        bra_network.complex_conjugate()

        # Put ket, observable and bra into one graph.
        network.tensornet = nx.union(network.tensornet, observable.tensornet)
        network.tensornet = nx.union(network.tensornet, bra_network.tensornet)

        # Connect each physical axis of the ket and of the bra to the observable,
        # replacing the dummy that marked its end.
        for operator_site, site in enumerate(sites):
            network._link_to_dummy(
                f"D{site}",
                observable.prefix + f"{operator_site}",
                observable.physical_directions[operator_site][0],
            )
            network._link_to_dummy(
                f"D{site}_dg",
                observable.prefix + f"{operator_site}",
                observable.physical_directions[operator_site][1],
            )

        # Join ket and bra across the open boundary bonds: summing over them is
        # the trace over the discarded sites.
        if sites[0] > 0:
            free_axis = network.tensornet.nodes[f"T{sites[0]}"][
                "free_directions"
            ].index(True)
            network.add_edge(
                f"T{sites[0]}", f"T{sites[0]}_dg", f"left_link", (free_axis, free_axis)
            )

        if sites[-1] < self.n_qubits - 1:
            free_axis = network.tensornet.nodes[f"T{sites[-1]}"][
                "free_directions"
            ].index(True)
            network.add_edge(
                f"T{sites[-1]}",
                f"T{sites[-1]}_dg",
                f"right_link",
                (free_axis, free_axis),
            )

        # Contract the first column (ket, observable, bra) into F.
        network.contract(f"T{sites[0]}", observable.prefix + f"0", "v_link", "F")
        network.contract(f"T{sites[0]}_dg", "F", "v_link", "F")

        if sites[0] > 0:
            network.contract(f"F", "F", "left_link", "F")

        # Absorb the remaining columns one at a time: ket site with its
        # observable site first, then into F, then the bra site.
        for operator_site, site in enumerate(sites[1:], start=1):
            network.contract(
                f"T{site}", observable.prefix + f"{operator_site}", "v_link", "tmp"
            )
            network.contract("F", f"tmp", [f"chi{site-1}_l", observable.link], "F")
            network.contract("F", f"T{site}_dg", f"chi{site-1}_l", "F")
            network.contract("F", "F", "v_link", "F")

        if sites[-1] < self.n_qubits - 1:
            network.contract(f"F", "F", "right_link", "F")

        value = network.tensornet.nodes["F"]["tensor"].item()
        return np.real(value)

    def _check_sites(self, sites: Optional[list[int]]) -> list[int]:
        """
        Default ``sites`` to the whole register, and require them contiguous.

        Args:
            sites: qubit indices, or ``None`` for every qubit.

        Returns:
            The list of sites.

        Raises:
            ValueError: if two consecutive entries are not ``k`` and ``k + 1``.
        """
        if sites is None:
            return list(range(self.n_qubits))
        for site, next_site in zip(sites, sites[1:]):
            if next_site - site != 1:
                raise ValueError(
                    "An MPO's qubits must be adjacent and ascending; got the jump "
                    f"{site} -> {next_site}."
                )
        return sites

    def apply(self, mpo: MPO, sites: Optional[list[int]] = None):
        """
        Apply an MPO to the state, keeping the canonical form.

        Contracts the MPO in pairwise, re-splitting by SVD at every bond and
        reinserting the Schmidt coefficients that the contraction absorbed.

        A one-site MPO is a plain matrix on the physical axis and needs no SVD.
        For a multi-site MPO, the sweep moves left to right over each pair of
        neighbouring sites ``(site, next_site)``:

        1. merge ``T{site}``, ``T{next_site}``, the operator site on
           ``next_site`` and the Schmidt matrices around them into one tensor;
        2. split it again by SVD, which yields new ``T{site}``, ``L{site}``
           and ``T{next_site}`` (truncated to ``max_bond_dimension``);
        3. put the Schmidt matrix of the bond on the left back as its own node,
           and divide it out of ``T{site}``, so ``T{site}`` is again a bare
           Vidal ``Gamma`` tensor.

        After the sweep, the same is done on the right edge of the support with
        the Schmidt matrix saved at the start.

        Args:
            mpo: the operator to apply.
            sites: the qubits it acts on, which must be adjacent and ascending.
                Defaults to every qubit.
        """
        sites = self._check_sites(sites)

        # Link the MPS and MPO along the physical direction: each dummy D{site}
        # moves to the top of the operator site, which now sits between the
        # site tensor and the dummy.
        self.tensornet = nx.union(self.tensornet, mpo.tensornet)
        for operator_site, site in enumerate(sites):
            self._move_dummy(
                f"D{site}",
                mpo.prefix + f"{operator_site}",
                mpo.physical_directions[operator_site],
                out_edge_id=f"physical{site}",
            )

        # If only one site is affected, apply simple matrix multiplication
        if len(sites) == 1:
            return self.contract(
                f"T{sites[0]}", mpo.prefix + f"0", "v_link", f"T{sites[0]}"
            )

        # Otherwise, perform pairwise contraction
        # -- Step 1: Save the Schmidt coefficients of the right extreme, if
        #    applicable; the sweep absorbs them and step 4 restores them.
        if sites[-1] < self.n_qubits - 1:
            schmidt_right_boundary = self.tensornet.nodes[f"L{sites[-1]}"]["tensor"]

        # -- Step 2: Prepare the leftmost node to be contracted
        self.contract(
            f"T{sites[0]}", f"L{sites[0]}", f"chi{sites[0]}_l", f"T{sites[0]}"
        )
        self.contract(f"T{sites[0]}", mpo.prefix + f"0", "v_link", f"T{sites[0]}")

        # -- Step 3: Sequentially contract the MPO
        for operator_site, (site, next_site) in enumerate(
            zip(sites, sites[1:]), start=1
        ):

            # -- Step 3.1: Contract the nodes involving two consecutive sites
            if site > 0:
                schmidt_left = self.tensornet.nodes[f"L{site-1}"]["tensor"]
                self.contract(f"T{site}", f"L{site-1}", f"chi{site-1}_r", f"T{site}")

            self.contract(f"T{next_site}", f"T{site}", f"chi{site}_r", f"T{site}")
            self.contract(
                f"T{site}",
                mpo.prefix + f"{operator_site}",
                [mpo.link, "v_link"],
                f"T{site}",
            )

            if next_site < self.n_qubits - 1:
                self.contract(
                    f"T{site}", f"L{next_site}", f"chi{next_site}_l", f"T{site}"
                )

            # -- Step 3.2: SVD. The left child keeps the physical axis of
            #    ``site`` and its left bond; the right child takes the physical
            #    axis of ``next_site``, its right bond and, if the MPO goes on,
            #    the MPO bond still to be contracted.
            self.svd_decomposition(
                node=f"T{site}",
                left_node_id=f"T{site}",
                left_node_edges=[f"physical{site}"]
                + ([f"chi{site-1}_l"] if site > 0 else []),
                right_node_id=f"T{next_site}",
                right_node_edges=(
                    [f"chi{next_site}_r"] if next_site < self.n_qubits - 1 else []
                )
                + ([mpo.link] if next_site < sites[-1] else [])
                + [f"physical{next_site}"],
                middle_node_id=f"L{site}",
                middle_edge_left=f"chi{site}_l",
                middle_edge_right=f"chi{site}_r",
                max_bond_dimension=self.max_bond_dimension,
            )

            # -- Step 3.3: Insert the Schmidt coefficients back, to restore the
            #    normal form for the MPS. ``np.linalg.solve`` applies the
            #    inverse of the Schmidt matrix along the tensor's second-to-last
            #    axis, the left bond it was absorbed through.
            if site > 0:
                self._insert_square_matrix(
                    f"T{site-1}",
                    f"T{site}",
                    f"chi{site-1}_l",
                    schmidt_left,
                    f"L{site-1}",
                    right_edge_name=f"chi{site-1}_r",
                )
                site_tensor = self.tensornet.nodes[f"T{site}"]["tensor"]
                self.tensornet.nodes[f"T{site}"]["tensor"] = np.linalg.solve(
                    schmidt_left, site_tensor
                )

        # -- Step 4: Complete restoring the normal form of the MPS on the right
        #    edge of the support, dividing the saved Schmidt matrix back out of
        #    the right bond.
        if sites[-1] < self.n_qubits - 1:
            self._insert_square_matrix(
                f"T{sites[-1]+1}",
                f"T{sites[-1]}",
                f"chi{sites[-1]}_r",
                schmidt_right_boundary,
                f"L{sites[-1]}",
                right_edge_name=f"chi{sites[-1]}_l",
            )
            site_tensor = self.tensornet.nodes[f"T{sites[-1]}"]["tensor"]
            self.tensornet.nodes[f"T{sites[-1]}"]["tensor"] = np.linalg.solve(
                schmidt_right_boundary, site_tensor
            )

    def _insert_square_matrix(
        self,
        left_node: str,
        right_node: str,
        edge: str,
        matrix: np.ndarray,
        matrix_name: str,
        right_edge_name: Optional[str] = None,
        left_edge_name: Optional[str] = None,
    ):
        """
        Insert a square matrix into an edge, splitting it in two.

        Before and after::

            (left_node) --edge-- (right_node)
            (left_node) --left_edge_name-- (matrix) --right_edge_name-- (right_node)

        ``left_node`` attaches to the matrix's axis 1 and ``right_node`` to its
        axis 0. Only the graph changes; no tensor is modified.

        Args:
            left_node: node on the left of the edge.
            right_node: node on the right of the edge.
            edge: the edge to split.
            matrix: the square matrix to insert.
            matrix_name: node name for the inserted matrix.
            right_edge_name: name for the new edge on the right; ``None`` reuses
                the old edge name.
            left_edge_name: name for the new edge on the left; ``None`` reuses the
                old edge name.
        """

        left_axis, right_axis = self.tensornet.edges[left_node, right_node, edge][
            "directions"
        ]
        self.add_tensor(matrix_name, tensor=matrix)
        self.remove_edge(left_node, right_node, edge)
        self.add_edge(
            left_node,
            matrix_name,
            left_edge_name if left_edge_name is not None else edge,
            (left_axis, 1),
        )
        self.add_edge(
            right_node,
            matrix_name,
            right_edge_name if right_edge_name is not None else edge,
            (right_axis, 0),
        )

    def _move_dummy(
        self,
        dummy: str,
        tensor: str,
        tensor_directions: tuple[int, int],
        in_edge_id: str = "v_link",
        out_edge_id: str = "physical",
    ):
        """
        Splice a newly added tensor in where a dummy node hangs::

            (M)-(dummy)  -(T)-   =>   (M)-(T)-(dummy)

        The dummy takes the tensor's output axis, so it stays available as the
        chain's free end.

        Args:
            dummy: the dummy node to shift along.
            tensor: the tensor to splice in.
            tensor_directions: its (input, output) axes.
            in_edge_id: name for the incoming edge.
            out_edge_id: name for the outgoing edge.
        """
        self._link_to_dummy(dummy, tensor, tensor_directions[0], in_edge_id)
        self.add_edge(tensor, dummy, out_edge_id, (tensor_directions[1], 0))

    def _link_to_dummy(
        self, dummy: str, tensor: str, tensor_direction: int, edge_id: str = "v_link"
    ):
        """
        Move the edge feeding ``dummy`` onto a free axis of ``tensor``.

        The dummy is left unconnected; callers either reconnect it
        (:meth:`_move_dummy`) or leave it out of the contraction.

        Args:
            dummy: the dummy node; it must have exactly one incoming edge.
            tensor: the node receiving the edge.
            tensor_direction: the axis of ``tensor`` the edge attaches to.
            edge_id: name for the moved edge.
        """
        source, target, edge, data = list(
            self.tensornet.in_edges(dummy, data=True, keys=True)
        )[0]
        dummy_direction = data["directions"][0]
        self.remove_edge(source, target, edge)
        self.add_edge(source, tensor, edge_id, (dummy_direction, tensor_direction))
