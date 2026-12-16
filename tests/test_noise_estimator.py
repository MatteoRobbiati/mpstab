"""Tests for the variance and cost reductions of the noisy estimator."""

import numpy as np
import pytest
from qibo import Circuit, gates

from mpstab import HSMPO
from mpstab.models.ansatze import HardwareEfficient, KickedIsing
from mpstab.models.noise import (
    AmplitudeDampingError,
    DepolarizingError,
    NoiseModel,
    PauliError,
)
from mpstab.pauli import pauli_matrix

OBSERVABLE = {"ZZIII": 0.7, "IXIXI": -0.4, "IIYZI": 0.3}


def _exact(noise, circuit, observable):
    rho = noise.apply(circuit)().state()
    return sum(
        c * np.real(np.trace(rho @ pauli_matrix(p))) for p, c in observable.items()
    )


def _hardware_efficient():
    np.random.seed(3)
    return HardwareEfficient(nqubits=5, nlayers=2)


def _kicked_ising():
    return KickedIsing(nqubits=5, n_steps=2, theta_h=0.8, theta_z=0.3, theta_j=0.4)


# -- Control variates --------------------------------------------------------------------


def test_multiplicative_model_is_exact_on_clifford_circuits():
    """
    Without rotations every fault only flips the sign of a Pauli term: for one
    term the multiplicative model is the value. (For a sum of terms it is not,
    as the model multiplies ratios of the total; fold_observable_faults is
    exact there.)
    """
    circuit = Circuit(4)
    for q in range(4):
        circuit.add(gates.H(q))
    for q in range(3):
        circuit.add(gates.CNOT(q, q + 1))
    circuit.add(gates.S(2))
    noise = NoiseModel().add(DepolarizingError(0.3))
    observable = {"XXYX": 0.6}
    exact = _exact(noise, circuit, observable)
    hsmpo = HSMPO(circuit)
    result = hsmpo.noisy_expectation(
        observable,
        noise,
        method="sampling",
        n_samples=500,
        seed=0,
        control_variates=True,
    )
    assert result.stratum_weights[2] > 0.1
    assert result.mean == pytest.approx(exact, abs=1e-10)
    assert result.stderr < 1e-10
    assert result.variance_reduction > 1e6


@pytest.mark.parametrize("seed", range(4))
def test_control_variates_are_unbiased_and_reduce_variance(seed):
    ansatz = _hardware_efficient()
    noise = (
        NoiseModel()
        .add(DepolarizingError(0.03))
        .add(PauliError({"ZZ": 0.01}), gates.CZ)
    )
    exact = _exact(noise, ansatz.circuit, OBSERVABLE)
    result = HSMPO(ansatz).noisy_expectation(
        OBSERVABLE,
        noise,
        method="sampling",
        n_samples=400,
        seed=seed,
        control_variates=True,
    )
    assert result.stratum_weights[2] > 0.05
    assert abs(result.mean - exact) <= 4 * result.stderr + 1e-10
    assert result.variance_reduction > 1.0


def test_control_variates_with_coherences_are_unbiased():
    ansatz = _kicked_ising()
    noise = NoiseModel().add(AmplitudeDampingError(0.03)).add(DepolarizingError(0.01))
    exact = _exact(noise, ansatz.circuit, OBSERVABLE)
    result = HSMPO(ansatz).noisy_expectation(
        OBSERVABLE,
        noise,
        method="sampling",
        n_samples=1500,
        seed=5,
        control_variates=True,
    )
    assert abs(result.mean - exact) <= 4 * result.stderr + 1e-10


# -- Evaluation --------------------------------------------------------------------------


def test_parallel_evaluation_matches_serial():
    ansatz = _kicked_ising()
    noise = NoiseModel().add(AmplitudeDampingError(0.02)).add(DepolarizingError(0.01))
    hsmpo = HSMPO(ansatz)
    serial = hsmpo.noisy_expectation(
        OBSERVABLE, noise, method="sampling", n_samples=200, seed=2
    )
    parallel = hsmpo.noisy_expectation(
        OBSERVABLE, noise, method="sampling", n_samples=200, seed=2, n_workers=2
    )
    assert parallel.mean == pytest.approx(serial.mean, abs=1e-13)
    assert parallel.stderr == pytest.approx(serial.stderr, abs=1e-13)
    assert parallel.n_transitions == serial.n_transitions > 0
