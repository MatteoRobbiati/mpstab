"""
A global phase multiplies the state by a number, which no expectation value
sees. qibo >= 0.3.7 adds ``GlobalPhase`` gates when it transpiles a circuit;
mpstab drops them.
"""

import numpy as np
import pytest
from qibo import Circuit, gates

from mpstab.evolutors.hqsmpo import HQSMPO
from mpstab.evolutors.hsmpo import HSMPO
from mpstab.models.noise import DepolarizingError, NoiseModel
from mpstab.pauli import pauli_matrix
from mpstab.qpu.execution.qasm import circuit_to_qasm

pytestmark = pytest.mark.skipif(
    not hasattr(gates, "GlobalPhase"), reason="qibo < 0.3.7 has no GlobalPhase"
)

OBSERVABLE = "XZY"


def _circuit(with_phase):
    circuit = Circuit(3)
    circuit.add(gates.H(0))
    circuit.add(gates.CNOT(0, 1))
    circuit.add(gates.RZ(1, 0.3))
    if with_phase:
        circuit.add(gates.GlobalPhase(0.7))
    circuit.add(gates.T(2))
    circuit.add(gates.CNOT(1, 2))
    circuit.add(gates.RX(2, 0.2))
    circuit.add(gates.H(2))
    return circuit


def _exact(circuit):
    state = circuit().state()
    operator = np.ones((1, 1))
    for letter in OBSERVABLE:
        operator = np.kron(operator, pauli_matrix(letter))
    return float(np.real(np.vdot(state, operator @ state)))


@pytest.mark.parametrize("clifford_frame", ["full", "local", "auto"])
def test_global_phase_changes_no_expectation(clifford_frame):
    with_phase = HSMPO(_circuit(True), clifford_frame=clifford_frame)
    without = HSMPO(_circuit(False), clifford_frame=clifford_frame)
    assert with_phase.n_magic_gates == without.n_magic_gates
    assert with_phase.n_clifford_gates == without.n_clifford_gates
    assert with_phase.expectation(OBSERVABLE) == pytest.approx(
        _exact(_circuit(True)), abs=1e-12
    )
    assert with_phase.truncation_fidelity_pure_tn == pytest.approx(1.0)


def test_global_phase_split_noise_and_qasm():
    with_phase, without = HQSMPO(_circuit(True)), HQSMPO(_circuit(False))
    for cut in range(with_phase.n_magic_gates + 1):
        value = with_phase.expectation_at_cut(OBSERVABLE, cut, method="simulation")
        reference = without.expectation_at_cut(OBSERVABLE, cut, method="simulation")
        assert value.value == pytest.approx(reference.value, abs=1e-12)

    noise = NoiseModel().add(DepolarizingError(0.05))
    noisy = with_phase.noisy_expectation(OBSERVABLE, noise, n_samples=200, seed=0)
    reference = without.noisy_expectation(OBSERVABLE, noise, n_samples=200, seed=0)
    assert noisy.mean == pytest.approx(reference.mean, abs=1e-12)

    assert circuit_to_qasm(_circuit(True)) == circuit_to_qasm(_circuit(False))
