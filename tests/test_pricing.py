import itertools

import numpy as np
import pytest
from qibo import Circuit, gates

from mpstab.models.noise import DepolarizingError, NoiseModel, PauliError, ReadoutError
from mpstab.pauli import pauli_matrix
from mpstab.qpu.pricing import (
    Mitigation,
    path_signal,
    readout_scales,
    string_fidelities,
)


def _full(label):
    matrix = np.ones((1, 1))
    for letter in label:
        matrix = np.kron(matrix, pauli_matrix(letter))
    return matrix


def _noise():
    noise = NoiseModel()
    noise.add(DepolarizingError(0.02), gates.CNOT)
    noise.add(PauliError({"X": 0.01, "Z": 0.03}), gates.H)
    noise.add(PauliError({"ZZ": 0.01, "XI": 0.005}), gates.CZ)
    noise.add_idle(PauliError({"Z": 0.004}))
    return noise


def _clifford_circuit(nqubits, seed):
    rng = np.random.default_rng(seed)
    circuit = Circuit(nqubits)
    for _ in range(20):
        kind = rng.integers(5)
        a, b = (int(q) for q in rng.choice(nqubits, size=2, replace=False))
        if kind == 0:
            circuit.add(gates.CNOT(a, b))
        elif kind == 1:
            circuit.add(gates.CZ(a, b))
        elif kind == 2:
            circuit.add(gates.H(a))
        elif kind == 3:
            circuit.add(gates.S(a))
        else:
            circuit.add(gates.SX(a))
    return circuit


def _values(circuit, noise, labels):
    ideal = np.asarray(circuit().state())
    rho = np.asarray(noise.apply(circuit)().state())
    return [
        (
            float(np.real(np.vdot(ideal, _full(label) @ ideal))),
            float(np.real(np.trace(rho @ _full(label)))),
        )
        for label in labels
    ]


@pytest.mark.parametrize("seed", range(3))
def test_clifford_damping_is_exact(seed):
    # A Clifford circuit under Pauli noise damps each string by exactly f_P:
    # test it on every string the ideal state stabilises.
    nqubits = 4
    circuit = _clifford_circuit(nqubits, seed)
    noise = _noise()
    labels = ["".join(p) for p in itertools.product("IXYZ", repeat=nqubits)][1:]
    values = _values(circuit, noise, labels)
    stabilised = [
        (label, ideal, noisy)
        for label, (ideal, noisy) in zip(labels, values)
        if abs(ideal) > 0.5
    ]
    assert len(stabilised) == 2**nqubits - 1
    fidelities = string_fidelities(circuit, [s[0] for s in stabilised], noise)
    for (label, ideal, noisy), fidelity in zip(stabilised, fidelities):
        assert noisy == pytest.approx(fidelity * ideal, abs=1e-12), label
    assert fidelities.min() < 0.95


def test_non_clifford_damping_is_estimated():
    # One rotation off the Clifford grid: the damping of the strings with a
    # large signal is the average over the two Clifford paths, within a few
    # percent of the density matrix.
    circuit = Circuit(3)
    circuit.add([gates.H(0), gates.CNOT(0, 1), gates.RZ(1, 0.3), gates.CNOT(1, 2)])
    circuit.add([gates.H(2), gates.CZ(0, 2), gates.CNOT(2, 1)])
    noise = _noise()
    labels = ["".join(p) for p in itertools.product("IXYZ", repeat=3)][1:]
    values = _values(circuit, noise, labels)
    large = [
        (label, ideal, noisy)
        for label, (ideal, noisy) in zip(labels, values)
        if abs(ideal) > 0.5
    ]
    assert large
    fidelities = string_fidelities(
        circuit, [s[0] for s in large], noise, replicas=4000, seed=1
    )
    for (label, ideal, noisy), fidelity in zip(large, fidelities):
        assert noisy / ideal == pytest.approx(fidelity, rel=0.02), label


def test_readout_scales():
    noise = NoiseModel()
    noise.add(ReadoutError(0.02, 0.04), qubits=[0, 1])
    scales = readout_scales(["ZIZ", "XXI", "IIZ"], noise)
    assert scales == pytest.approx([0.94, 0.94**2, 1.0])
    assert readout_scales(["ZZ"], 0.01) == pytest.approx([0.98**2])


def test_mitigation_factors():
    f = 0.6
    assert Mitigation("rescaling").factor(f) == pytest.approx(f**-2)
    assert Mitigation("pec").factor(f) == pytest.approx(f**-4)
    zne = Mitigation("zne")
    assert zne.coefficients == pytest.approx([1.5, -0.5])
    assert zne.factor(f) == pytest.approx(2.25 * f**-2 + 0.25 * f**-6)
    # exponential extrapolation is exact on a signal f**lambda
    signals = np.array([f**s for s in zne.scales])
    assert np.prod(signals**zne.coefficients) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        Mitigation("zne", scales=(1,))


def test_general_one_qubit_gates_are_priced():
    # A U3 is split into Euler rotations; on a Clifford one it is exact.
    circuit = Circuit(2)
    circuit.add([gates.U3(0, np.pi / 2, 0.0, np.pi), gates.CNOT(0, 1)])
    circuit.add(gates.U3(1, 0.4, -0.3, 1.1))
    noise = _noise()
    noise.add(PauliError({"Y": 0.02}), gates.U3)
    labels = ["".join(p) for p in itertools.product("IXYZ", repeat=2)][1:]
    values = _values(circuit, noise, labels)
    large = [(l, a, b) for l, (a, b) in zip(labels, values) if abs(a) > 0.5]
    fidelities = string_fidelities(
        circuit, [x[0] for x in large], noise, replicas=4000, seed=0
    )
    for (label, ideal, noisy), fidelity in zip(large, fidelities):
        assert noisy / ideal == pytest.approx(fidelity, rel=0.02), label


def test_log_factor_matches_factor():
    for mitigation in (Mitigation("rescaling"), Mitigation("zne"), Mitigation("pec")):
        f = np.array([0.9, 0.3, 0.05])
        assert np.exp(mitigation.log_factor(np.log(f))) == pytest.approx(
            mitigation.factor(f)
        )
    # e^{-gamma N} for a long head: the factor overflows, its logarithm does not
    assert Mitigation("rescaling").log_factor(-0.018 * 30000) == pytest.approx(
        2 * 0.018 * 30000
    )


def test_paths_sum_to_the_ideal_expectation():
    # The signed, importance-weighted paths average to <P> on |0...0>: the
    # denominator of f_P is unbiased (every |z| within 4 standard errors).
    rng = np.random.default_rng(3)
    circuit = Circuit(3)
    for _ in range(12):
        kind = rng.integers(5)
        a, b = (int(q) for q in rng.choice(3, size=2, replace=False))
        angle = float(rng.uniform(-2, 2))
        if kind == 0:
            circuit.add(gates.CNOT(a, b))
        elif kind == 1:
            circuit.add(gates.RY(a, angle))
        elif kind == 2:
            circuit.add(gates.RZ(a, angle))
        elif kind == 3:
            circuit.add(gates.RX(a, angle))
        else:
            circuit.add(gates.U3(a, *rng.uniform(-2, 2, 3)))
    labels = ["".join(p) for p in itertools.product("IXYZ", repeat=3)][1:]
    values = _values(circuit, NoiseModel(), labels)
    for label, (ideal, _) in zip(labels, values):
        mean, error = path_signal(circuit, label, paths=4000, seed=0)
        assert abs(mean - ideal) <= 4 * error + 1e-12, label
