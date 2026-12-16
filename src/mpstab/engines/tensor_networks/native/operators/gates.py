"""Quantum gates as MPOs, for the pure-Python tensor network."""

from typing import Union

import numpy as np

from mpstab.engines.stabilizers.native.pauli_string import Pauli
from mpstab.engines.tensor_networks.native.operators import MPO
from mpstab.engines.tensor_networks.native.operators.utils import (
    S_TENSORS,
    theta_state,
    x_state,
)
from mpstab.pauli import PAULI_MATRICES


class PauliExp(MPO):
    """
    The MPO for ``exp(-i theta/2 P)``, with ``P`` a Pauli string.

    Built from one S-tensor per site, closed on the left by
    :func:`~mpstab.engines.tensor_networks.native.operators.utils.theta_state`
    (which carries the angle) and on the right by
    :func:`~mpstab.engines.tensor_networks.native.operators.utils.x_state`.

    Why this works: since ``P**2 = I``,
    ``exp(-i theta/2 P) = cos(theta/2) I - i sin(theta/2) P``, a sum of two
    product operators, ``I x I x ...`` and ``P_0 x P_1 x ...``. Each S-tensor
    holds the pair ``(I, P_k)`` for its qubit, selected by a bond index ``b``
    in ``{0, 1}``; the copy tensor inside it makes every site pick the same
    ``b``. The left boundary vector ``(cos(theta/2), -i sin(theta/2))``
    weights the two choices and the right boundary vector ``(1, 1)`` sums
    them, so the bond dimension is 2 whatever the number of qubits.
    """

    def __init__(self, pauli_string: Union[Pauli, str], theta: float):
        """
        Build the rotation MPO.

        Args:
            pauli_string: the generator ``P``, as text (e.g. ``"XZ"``) or a
                :class:`~mpstab.engines.stabilizers.native.pauli_string.Pauli`.
                Its phase multiplies the angle.
            theta: the rotation angle.
        """
        if type(pauli_string) is str:
            pauli_string = Pauli(pauli_string)

        phase = pauli_string.complex_phase()
        labels = pauli_string.to_string(ignore_phase=True)

        # One S-tensor per qubit. All have axes (row, column, bond, bond); the
        # boundary bonds are closed below.
        tensors = [S_TENSORS[label] for label in labels[:-1]] or [S_TENSORS[labels[0]]]
        if len(tensors) > 1:
            tensors.append(S_TENSORS[labels[-1]])

        super().__init__(tensors, tensor_prefix=f"exp(-i{theta/2:.2f}{labels})")

        # Close the open left bond of the first site with the angle vector and
        # the open right bond of the last site with the summing vector.
        self.add_tensor("Angle", tensor=theta_state(phase * theta))
        self.add_edge("Angle", self.prefix + "0", "tmp", (0, 3))
        self.add_tensor("X", tensor=x_state())
        self.add_edge(
            "X",
            self.prefix + f"{len(labels) - 1}",
            "tmp",
            (0, 3 if len(tensors) > 1 else 2),
        )

        self.contract("Angle", self.prefix + "0", "tmp", self.prefix + "0")
        self.contract(
            "X",
            self.prefix + f"{len(labels) - 1}",
            "tmp",
            self.prefix + f"{len(labels) - 1}",
        )


#: CNOT with control on the first (left) site, as a bond-dimension-2 MPO.
CNOT = MPO(
    tensors=[
        np.array([[[1, 0], [0, 0]], [[0, 0], [0, 1]]]),
        np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]]]),
    ],
    tensor_prefix="CNOT",
)

#: CNOT with control on the second (right) site.
CNOT_inv = MPO(
    tensors=[
        np.array([[[1, 0], [0, 1]], [[0, 1], [1, 0]]]),
        np.array([[[1, 0], [0, 0]], [[0, 0], [0, 1]]]),
    ],
    tensor_prefix="CNOT_inv",
)

#: Controlled-Z, as a bond-dimension-2 MPO.
CZ = MPO(
    tensors=[
        np.array([[[1, 0], [0, 0]], [[0, 0], [0, 1]]]),
        np.array([[[1, 1], [0, 0]], [[0, 0], [1, -1]]]),
    ],
    tensor_prefix="CZ",
)

#: SWAP of two neighbouring qubits, as a bond-dimension-4 MPO.
SWAP = MPO(
    tensors=[
        np.array([[[1, 0, 0, 0], [0, 1, 0, 0]], [[0, 0, 1, 0], [0, 0, 0, 1]]]),
        np.array([[[1, 0, 0, 0], [0, 0, 1, 0]], [[0, 1, 0, 0], [0, 0, 0, 1]]]),
    ],
    tensor_prefix="SWAP",
)

#: Hadamard gate.
H = MPO(tensors=[np.array([[1, 1], [1, -1]]) / np.sqrt(2)], tensor_prefix="Hadamard")

#: Pauli X gate.
X = MPO(tensors=[PAULI_MATRICES["X"]], tensor_prefix="X_gate")

#: Pauli Y gate.
Y = MPO(tensors=[PAULI_MATRICES["Y"]], tensor_prefix="Y_gate")

#: Pauli Z gate.
Z = MPO(tensors=[PAULI_MATRICES["Z"]], tensor_prefix="Z_gate")

#: Phase gate ``diag(1, i)``.
S = MPO(tensors=[np.array([[1, 0], [0, 1j]])], tensor_prefix="S_gate")

#: T gate ``diag(1, exp(i pi/4))``.
T = MPO(
    tensors=[np.array([[1, 0], [0, np.exp(1j * np.pi / 4)]])],
    tensor_prefix="T_gate",
)
