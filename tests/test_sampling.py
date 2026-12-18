"""Exact bitstring sampling through the Bruhat split of the Clifford frame."""

import numpy as np
import pytest
import stim
from qibo import Circuit, gates

from mpstab import HSMPO
from mpstab.engines import QuimbEngine
from mpstab.evolutors.sampling import (
    clifford_tableau,
    measured_state,
    measurement_frame,
    sample,
)
from mpstab.models.ansatze import HardwareEfficient, KickedIsing

NQUBITS = 6


def clifford_t_circuit(nqubits: int, n_t: int, seed: int) -> Circuit:
    """Global random Cliffords (stim) with one T gate between each pair."""
    rng = np.random.default_rng(seed)
    circuit = Circuit(nqubits)
    for k in range(n_t + 1):
        clifford = stim.Tableau.random(nqubits).to_circuit("elimination")
        for instruction in clifford:
            targets = [target.value for target in instruction.targets_copy()]
            if instruction.name == "H":
                circuit.add(gates.H(q) for q in targets)
            elif instruction.name == "S":
                circuit.add(gates.S(q) for q in targets)
            else:
                circuit.add(
                    gates.CNOT(a, b) for a, b in zip(targets[::2], targets[1::2])
                )
        if k < n_t:
            circuit.add(gates.T(int(rng.integers(nqubits))))
    return circuit


def hardware_efficient_circuit(nqubits: int, seed: int) -> Circuit:
    circuit = HardwareEfficient(nqubits=nqubits, nlayers=2).circuit
    rng = np.random.default_rng(seed)
    circuit.set_parameters(rng.uniform(0, 2 * np.pi, len(circuit.get_parameters())))
    return circuit


CIRCUITS = {
    "clifford": lambda: clifford_t_circuit(NQUBITS, 0, seed=1),
    "clifford_t": lambda: clifford_t_circuit(NQUBITS, 4, seed=2),
    "kicked_ising": lambda: KickedIsing(
        nqubits=NQUBITS, n_steps=3, theta_h=0.7
    ).circuit,
    "hardware_efficient": lambda: hardware_efficient_circuit(NQUBITS, seed=3),
}


def bitstring_index(bitstrings: np.ndarray) -> np.ndarray:
    """Statevector index of each row, qubit 0 the most significant bit."""
    weights = 2 ** np.arange(bitstrings.shape[1] - 1, -1, -1)
    return bitstrings.astype(np.int64) @ weights


@pytest.mark.parametrize("nqubits", [1, 2, 5, 12])
def test_measurement_frame_leaves_a_relabelling(nqubits):
    """For random Cliffords the split passes its own checks and A is invertible."""
    for seed in range(5):
        frame = measurement_frame(stim.Tableau.random(nqubits))
        determinant = np.linalg.det(frame.relabel_matrix.astype(float))
        assert round(determinant) % 2 == 1


@pytest.mark.parametrize("name", CIRCUITS)
def test_distribution_is_the_born_distribution(name):
    """Every outcome's probability matches the statevector's, to machine precision."""
    circuit = CIRCUITS[name]()
    exact = np.asarray(circuit.copy(deep=True)().probabilities())
    hsmpo = HSMPO(circuit, tn_engine=QuimbEngine(svd_cutoff=0.0), progress=False)
    frame = measurement_frame(clifford_tableau(hsmpo))
    amplitudes = np.asarray(measured_state(hsmpo, frame).to_dense()).ravel()
    every_z = (
        (np.arange(2**NQUBITS)[:, None] >> np.arange(NQUBITS - 1, -1, -1)) & 1
    ).astype(np.uint8)
    probabilities = np.zeros(2**NQUBITS)
    probabilities[bitstring_index(frame.relabel(every_z))] = np.abs(amplitudes) ** 2
    np.testing.assert_allclose(probabilities, exact, atol=1e-12)


def test_sampled_frequencies_converge():
    """Shots drawn by sample() reproduce the Born distribution."""
    circuit = CIRCUITS["clifford_t"]()
    exact = np.asarray(circuit.copy(deep=True)().probabilities())
    hsmpo = HSMPO(circuit, progress=False)
    shots = sample(hsmpo, nshots=100_000, seed=7)
    frequencies = np.bincount(bitstring_index(shots), minlength=2**NQUBITS)
    total_variation = 0.5 * np.abs(frequencies / len(shots) - exact).sum()
    assert total_variation < 0.02
