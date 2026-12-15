"""Clifford circuits synthesized by stim from the images of every X_k and Z_k."""

import numpy as np
import pytest
import stim

from mpstab.engines.stabilizers.stim import clifford_circuit
from mpstab.pauli import PAULI_MATRICES


def matrix(pauli: str) -> np.ndarray:
    """The matrix of a Pauli string, qubit 0 the most significant."""
    result = np.ones((1, 1))
    for letter in pauli:
        result = np.kron(result, PAULI_MATRICES[letter])
    return result


def unsigned(pauli: stim.PauliString) -> str:
    return str(pauli)[1:].replace("_", "I")


@pytest.mark.parametrize(
    "source",
    ["H 0\nCX 0 1\nS 2\nCX 2 0", "S 0\nH 1\nCZ 1 2\nSWAP 0 2\nH 2", "CX 0 1\nCX 1 2"],
)
def test_circuit_maps_every_x_and_z_as_asked(source):
    tableau = stim.Tableau.from_circuit(stim.Circuit(source))
    xs = [unsigned(tableau.x_output(k)) for k in range(3)]
    zs = [unsigned(tableau.z_output(k)) for k in range(3)]
    unitary = clifford_circuit(xs, zs).unitary()
    for k in range(3):
        x, z = ["I"] * 3, ["I"] * 3
        x[k], z[k] = "X", "Z"
        x_image = unitary @ matrix("".join(x)) @ unitary.conj().T
        z_image = unitary @ matrix("".join(z)) @ unitary.conj().T
        np.testing.assert_allclose(x_image, matrix(xs[k]), atol=1e-12)
        np.testing.assert_allclose(z_image, matrix(zs[k]), atol=1e-12)


def test_rejects_strings_that_are_not_a_clifford():
    with pytest.raises(ValueError):
        clifford_circuit(xs=["X"], zs=["X"])
