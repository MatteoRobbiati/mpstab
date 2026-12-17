"""
Plain site-array MPS and MPO, for engines that keep their own arrays.

An engine whose states are just lists of site arrays (on any array module:
numpy, cupy, ...) can use :class:`SiteMPS` as its state and :class:`SiteMPO`
as its operator: :class:`SiteMPS` is already the canonical site view the shared
algorithms of :class:`~mpstab.engines.TensorNetworkEngine` run on, so the
engine's :meth:`~mpstab.engines.TensorNetworkEngine.state_sites` returns the
state itself.
"""

from __future__ import annotations

import numpy as np

from mpstab.gates import gate_matrix
from mpstab.pauli import PAULI_MATRICES


class SiteMPS:
    """
    An MPS as ``(left_bond, physical, right_bond)`` site arrays in mixed
    canonical form around ``center``.

    It behaves like a list of site arrays (``len``, indexing, item
    assignment), so the kernels of :mod:`.kernels` run on it directly.
    The shared kernels replace site arrays rather than write into them, so
    :meth:`copy` shares the arrays and only copies the list. The arrays are
    kept in ``sites``, one per qubit, and the orthogonality center's index in
    ``center``.
    """

    __slots__ = ("sites", "center")

    def __init__(self, sites: list, center: int = 0):
        """
        Args:
            sites: site arrays ``(left_bond, 2, right_bond)``; the list is
                copied, the arrays are not.
            center: orthogonality center the arrays are canonical around.
        """
        self.sites = list(sites)
        self.center = center

    @property
    def L(self) -> int:
        """The number of sites (qubits)."""
        return len(self.sites)

    def __len__(self) -> int:
        """The number of sites."""
        return len(self.sites)

    def __getitem__(self, index: int):
        """The site array at ``index``."""
        return self.sites[index]

    def __setitem__(self, index: int, array):
        """Replace the site array at ``index`` by ``array``."""
        self.sites[index] = array

    def commit(self):
        """Nothing to write back: the state is its own site view."""

    def copy(self) -> SiteMPS:
        """An independent copy sharing the (never written into) arrays."""
        return SiteMPS(self.sites, self.center)

    def max_bond(self) -> int:
        """The largest bond dimension (the right bond of every site but the last)."""
        return max((site.shape[2] for site in self.sites[:-1]), default=1)


class SiteMPO:
    """
    An MPO as ``(left_bond, 4, right_bond)`` site arrays, the middle index
    ``2 * out + in``, with the Pauli string it stands for when it is one.

    The arrays are kept in ``sites``, one per qubit, and the Pauli string in
    ``pauli`` (``None`` for a general operator).
    """

    __slots__ = ("sites", "pauli")

    def __init__(self, sites: list, pauli: str | None = None):
        """
        Args:
            sites: site arrays ``(left_bond, 4, right_bond)``; the list is
                copied, the arrays are not.
            pauli: the Pauli string these sites encode, if they encode one.
        """
        self.sites = list(sites)
        self.pauli = pauli

    @property
    def L(self) -> int:
        """The number of sites (qubits)."""
        return len(self.sites)

    def max_bond(self) -> int:
        """The largest bond dimension (the right bond of every site but the last)."""
        return max((site.shape[2] for site in self.sites[:-1]), default=1)


class CanonicalMPO:
    """
    An operator as ``(left_bond, 4, right_bond)`` site arrays, the middle index
    ``2 * out + in``, in mixed canonical form around ``center`` for the
    Frobenius inner product ``Tr(A^dag B)``: the operator seen as an MPS whose
    physical dimension is 4.

    The noisy MPO passes keep their density matrices and observables in this
    form: a map ``O -> sum w L O R`` then touches only the sites its Pauli
    strings act on, and the truncation after it is optimal, as for a state.
    The shared kernels replace site arrays rather than write into them, so
    :meth:`copy` shares the arrays and only copies the list.
    """

    __slots__ = ("sites", "center")

    def __init__(self, sites: list, center: int):
        """
        Args:
            sites: site arrays ``(left_bond, 4, right_bond)``; the list is
                copied, the arrays are not.
            center: orthogonality center the arrays are canonical around.
        """
        self.sites = list(sites)
        self.center = center

    def copy(self) -> CanonicalMPO:
        """An independent copy sharing the (never written into) arrays."""
        return CanonicalMPO(self.sites, self.center)

    def max_bond(self) -> int:
        """The largest bond dimension (the right bond of every site but the last)."""
        return max((site.shape[2] for site in self.sites[:-1]), default=1)


def pauli_mpo_sites(pauli: str) -> list[np.ndarray]:
    """Build the bond-1 MPO site arrays of a Pauli string, on numpy.

    Each letter's 2x2 matrix is flattened row-major, so the physical index is
    ``2 * out + in``.

    Args:
        pauli: Pauli string, one letter per site.

    Returns:
        One complex ``(1, 4, 1)`` array per letter.
    """
    return [
        np.asarray(PAULI_MATRICES[label], dtype=complex).reshape(1, 4, 1)
        for label in pauli
    ]


def product_state_sites(n_qubits: int, circuit) -> list[np.ndarray]:
    """Build the MPS site arrays of the product state a one-qubit circuit prepares.

    The one-qubit gates acting on each qubit are multiplied into a single 2x2
    unitary; its first column is that qubit's state, since the circuit starts
    from ``|0...0>``. Measurement gates are skipped.

    Args:
        n_qubits: number of qubits.
        circuit: qibo circuit made of one-qubit gates (and measurements).

    Returns:
        One complex ``(1, 2, 1)`` numpy array per qubit.

    Raises:
        ValueError: if a gate acts on more than one qubit.
    """
    unitaries = [np.eye(2, dtype=complex) for _ in range(n_qubits)]
    for gate in circuit.queue:
        if getattr(gate, "name", None) == "measure":
            continue
        if len(gate.qubits) != 1:
            raise ValueError(
                "Only product initial states are supported: the circuit has "
                f"{gate.name} on qubits {gate.qubits}."
            )
        (qubit,) = gate.qubits
        unitaries[qubit] = gate_matrix(gate) @ unitaries[qubit]
    return [unitary[:, 0].reshape(1, 2, 1) for unitary in unitaries]
