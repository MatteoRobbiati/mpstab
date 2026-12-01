"""Single-qubit states and Pauli S-tensors used to build the native MPOs."""

from functools import lru_cache

import numpy as np

from mpstab.engines.tensor_networks.native.tensor_network import TensorNetwork
from mpstab.pauli import PAULI_LABELS

_BASIS_STATES = {
    "0": np.array([1.0, 0.0]),
    "1": np.array([0.0, 1.0]),
    "+": np.array([1.0, 1.0]) / np.sqrt(2),
    "-": np.array([1.0, -1.0]) / np.sqrt(2),
}


def basis(state_name: str) -> np.ndarray:
    """
    A single-qubit basis state, one of ``"0"``, ``"1"``, ``"+"`` or ``"-"``.

    Args:
        state_name: the state's label.

    Returns:
        Its two amplitudes in the Z basis.

    Raises:
        ValueError: on an unknown label.
    """
    if state_name not in _BASIS_STATES:
        raise ValueError(
            f'Unknown basis state "{state_name}", expected one of 0, 1, + or -.'
        )
    return _BASIS_STATES[state_name]


@lru_cache(maxsize=None)
def theta_state(theta: float) -> np.ndarray:
    """
    The vector ``(cos(theta/2), -i sin(theta/2))``, which carries a rotation's
    angle into an MPO.

    It is ``RX(theta)|0>``; as the left boundary of
    :class:`~mpstab.engines.tensor_networks.native.operators.gates.PauliExp` it gives
    the weights of ``I`` and ``P`` in ``exp(-i theta/2 P)``.

    Args:
        theta: the rotation angle.
    """
    return np.array([np.cos(theta / 2), -1j * np.sin(theta / 2)])


@lru_cache(maxsize=None)
def x_state() -> np.ndarray:
    """
    The un-normalised ``|+>`` state ``(1, 1)``, which closes a rotation MPO's bond.

    Contracting a bond with it sums over the bond's values, adding up the
    ``I`` and ``P`` terms of the rotation.
    """
    return np.array([1.0, 1.0])


def _s_tensor(pauli: str) -> np.ndarray:
    """
    The S-tensor of a Pauli matrix: an ``(I, P)`` pair joined to a copy tensor.

    Contracting one S-tensor per site against :func:`theta_state` and
    :func:`x_state` builds ``cos(theta/2) I - i sin(theta/2) P`` as an MPO. Axes
    are ordered ``(row, column, bond_a, bond_b)``: ``row`` and ``column`` index
    the Pauli matrix in the Z basis, ``bond_a`` and ``bond_b`` are the copy
    tensor's two free axes. Both bonds carry the same value ``b``: the tensor
    is ``I`` when ``b = 0`` and ``P`` when ``b = 1``.

    Args:
        pauli: one of ``"I"``, ``"X"``, ``"Y"``, ``"Z"``.

    Returns:
        The S-tensor, shape ``(2, 2, 2, 2)``.
    """
    network = TensorNetwork()
    # (selector, row, column): selector 0 is I, 1 is P.
    network.add_pauli_pair("gamma", p0="I", p1=pauli)
    network.add_copy_tensor("copy", n=2)

    # Tie the selector to the copy tensor, which hands it to both bonds.
    network.add_edge("gamma", "copy", "link", (0, 0))
    network.contract("gamma", "copy", "link", "S")
    return network.tensornet.nodes["S"]["tensor"]


#: One :func:`_s_tensor` per Pauli label, built once at import.
S_TENSORS = {label: _s_tensor(label) for label in PAULI_LABELS}
