"""
Two-qubit edge cases of the ansätze whose couplings wrap around a ring.
"""

import inspect

import numpy as np

from mpstab.models import ansatze
from mpstab.models.ansatze import HammingWeightPreserving, HardwareEfficient


def _two_qubit_gates(circuit):
    return [gate for gate in circuit.queue if len(gate.qubits) == 2]


def test_hardware_efficient_entangles_two_qubits():
    """The ring on 2 qubits is the single bond (0, 1): CZ(0, 1) CZ(1, 0)
    would cancel out and leave a product state."""
    np.random.seed(0)
    ansatz = HardwareEfficient(nqubits=2, nlayers=1)
    cz = _two_qubit_gates(ansatz.circuit)
    assert [gate.qubits for gate in cz] == [(0, 1)]
    state = ansatz.circuit().state().reshape(2, 2)
    assert np.linalg.svd(state, compute_uv=False)[1] > 1e-6


def test_hardware_efficient_ring_is_unchanged_on_more_qubits():
    ansatz = HardwareEfficient(nqubits=4, nlayers=1)
    pairs = [gate.qubits for gate in _two_qubit_gates(ansatz.circuit)]
    assert pairs == [(0, 1), (1, 2), (2, 3), (3, 0)]


def test_hamming_weight_preserving_on_two_qubits():
    """A jump of 2 on 2 qubits wraps onto the same qubit and is skipped."""
    ansatz = HammingWeightPreserving(nqubits=2, nlayers=2)
    for gate in _two_qubit_gates(ansatz.circuit):
        assert len(set(gate.qubits)) == 2
    probabilities = np.abs(ansatz.circuit().state()) ** 2
    assert np.allclose(probabilities[[0, 3]], 0)


def test_transpiled_ansatz_is_defined_once():
    source = inspect.getsource(ansatze)
    assert source.count("class TranspiledAnsatz(") == 1
