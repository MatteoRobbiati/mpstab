"""The matrix product operator, used for both gates and observables."""

from typing import Optional

import numpy as np

from mpstab.engines.tensor_networks.native.tensor_network import TensorNetwork


class MPO(TensorNetwork):
    """
    A chain of tensors joined along one bond, representing a gate or observable.

    A matrix product operator writes an operator on ``n`` qubits as a chain of
    small tensors, one per qubit. Each site tensor has two physical axes (the
    operator's output and input index on that qubit) and up to two bond axes
    joining it to its neighbours. Contracting all bonds gives back the full
    ``2**n x 2**n`` operator.

    Site ``k`` is the node ``prefix + str(k)``; all bond edges share the name
    ``link``. With the default directions, a site's axes are ``(output,
    input, bonds...)``, as for a matrix ``O[row, column]``: the physical
    directions ``(1, 0)`` say that the ket attaches to axis 1 (the input) and
    the bra, or the next gate, to axis 0 (the output).

    Attributes:
        physical_directions: per site, the ``(input axis, output axis)`` pair,
            i.e. the axis the ket attaches to, then the one facing the bra.
        prefix: prefix of the node names.
        link: name shared by every bond edge.
    """

    def __init__(
        self,
        tensors: list[np.ndarray],
        link_directions: Optional[list[tuple[int, int]]] = None,
        physical_directions: Optional[list[tuple[int, int]]] = None,
        tensor_prefix: str = "O",
        link_name: str = "h_link",
    ):
        """
        Build the chain and connect neighbouring sites.

        Args:
            tensors: one array per site, in order.
            link_directions: which axes each neighbouring pair joins. Defaults to
                axes ``(2, 3)`` inside the chain and ``(2, 2)`` at its right end.
            physical_directions: the (input, output) axes of each site: first
                the axis the ket attaches to, then the one facing the bra or
                the next gate. Defaults to ``(1, 0)`` everywhere.
            tensor_prefix: node names are this plus the site index.
            link_name: name shared by every bond edge.

        Raises:
            ValueError: if the number of physical or link directions does not
                match the number of tensors.
        """
        n_tensors = len(tensors)

        if link_directions is None:
            link_directions = (
                [
                    (2, 3) if bond < n_tensors - 2 else (2, 2)
                    for bond in range(n_tensors - 1)
                ]
                if n_tensors > 1
                else []
            )

        if physical_directions is None:
            physical_directions = [(1, 0) for _site in range(n_tensors)]

        if n_tensors != len(physical_directions):
            raise ValueError(
                f"{n_tensors} tensors but {len(physical_directions)} physical "
                "directions; there must be one per tensor."
            )
        if n_tensors != len(link_directions) + 1:
            raise ValueError(
                f"{n_tensors} tensors but {len(link_directions)} link directions; "
                f"there must be {n_tensors - 1}, one per bond."
            )

        self.physical_directions = physical_directions
        self.prefix = tensor_prefix
        self.link = link_name

        super().__init__()

        # Add the sites left to right, joining each to the previous one. Bond
        # ``site - 1 -> site`` uses axis ``link_axes[0]`` of the left site and
        # ``link_axes[1]`` of the right site.
        self.add_tensor(self.prefix + "0", tensor=tensors[0])
        for site, (site_tensor, link_axes) in enumerate(
            zip(tensors[1:], link_directions), start=1
        ):
            self.add_tensor(self.prefix + f"{site}", tensor=site_tensor)
            self.add_edge(
                self.prefix + f"{site-1}", self.prefix + f"{site}", link_name, link_axes
            )
