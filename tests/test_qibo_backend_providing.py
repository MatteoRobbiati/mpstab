import numpy as np
import pytest
from qibo import Circuit, construct_backend, gates, set_backend
from qibo.hamiltonians import SymbolicHamiltonian
from qibo.result import MeasurementOutcomes
from qibo.symbols import X, Z
from utils import DEFAULT_ATOL, construct_symbolic_hamiltonian, construct_test_circuit

from mpstab.qibo_tools.provided_backends import MPStabBackend


@pytest.mark.parametrize("rng_seed", range(5))
@pytest.mark.parametrize("nqubits", [8, 12])
def test_providing_backend_to_qibo(rng_seed, nqubits):
    """The "mpstab" qibo backend gives the same expectation as numpy."""
    circ = construct_test_circuit(nqubits=nqubits, rng_seed=rng_seed)
    expectations = [
        construct_symbolic_hamiltonian(
            nqubits=nqubits,
            qibo_backend=construct_backend(backend),
            rng_seed=rng_seed,
        ).expectation(circ)
        for backend in ("mpstab", "numpy")
    ]
    assert np.allclose(*expectations, atol=DEFAULT_ATOL)


def test_mpstab_as_global_backend():
    """With qibo.set_backend("mpstab"), observables use mpstab without a backend argument."""
    circuit = construct_test_circuit(nqubits=8, rng_seed=0)
    form = Z(0) * Z(1) + 0.5 * X(3)
    reference = SymbolicHamiltonian(
        form=form, nqubits=8, backend=construct_backend("numpy")
    ).expectation(circuit)
    set_backend("mpstab")
    try:
        observable = SymbolicHamiltonian(form=form, nqubits=8)
        assert isinstance(observable.backend, MPStabBackend)
        assert np.isclose(observable.expectation(circuit), reference, atol=DEFAULT_ATOL)
    finally:
        set_backend("numpy")


def measured_circuit() -> Circuit:
    """Four qubits measured in X, Y, Z and Z, through two registers."""
    circuit = Circuit(4)
    circuit.add(gates.H(0))
    circuit.add(gates.CNOT(0, 1))
    circuit.add(gates.T(1))
    circuit.add(gates.RX(2, theta=0.7))
    circuit.add(gates.CNOT(2, 3))
    circuit.add(gates.RY(3, theta=0.4))
    circuit.add(gates.M(0, 1, basis=["X", "Y"]))
    circuit.add(gates.M(2, 3, register_name="b"))
    return circuit


def test_measurements_follow_the_born_distribution():
    """circuit(nshots) samples, in each measurement's basis, the Born distribution."""
    backend = MPStabBackend()
    backend.set_seed(1)
    nshots = 100_000
    result = backend.execute_circuit(measured_circuit(), nshots=nshots)
    assert isinstance(result, MeasurementOutcomes)
    assert set(result.samples(registers=True)) == {"register0", "b"}
    frequencies = result.frequencies(binary=False)
    sampled = np.array([frequencies.get(index, 0) for index in range(16)]) / nshots
    # A separate circuit: qibo stores samples on the measurement gates.
    exact = (
        construct_backend("numpy").execute_circuit(measured_circuit()).probabilities()
    )
    assert 0.5 * np.abs(sampled - np.asarray(exact)).sum() < 0.015


def test_measurement_bit_flips_are_applied():
    """A measurement gate's bit-flip noise flips the sampled outcomes."""
    circuit = Circuit(2)
    circuit.add(gates.M(0, 1, p0=[1.0, 0.0]))
    samples = MPStabBackend().execute_circuit(circuit, nshots=50).samples()
    assert np.array_equal(samples, np.tile([1, 0], (50, 1)))


def test_expectation_from_shots_on_many_qubits():
    """
    A 40-qubit Hamiltonian from shots, past what a dense simulator holds and
    past the 31 qubits qibo's 32-bit outcome integers can index.
    """
    nqubits = 40
    circuit = Circuit(nqubits)
    circuit.add(gates.H(0))
    circuit.add([gates.CNOT(q, q + 1) for q in range(nqubits - 1)])
    circuit.add([gates.RY(q, theta=0.2) for q in range(0, nqubits, 7)])
    form = sum(Z(q) * Z(q + 1) for q in range(nqubits - 1)) + 0.5 * X(0)
    backend = MPStabBackend()
    backend.set_seed(2)
    hamiltonian = SymbolicHamiltonian(form=form, nqubits=nqubits, backend=backend)
    exact = hamiltonian.expectation(circuit)
    assert hamiltonian.expectation(circuit, nshots=4000) == pytest.approx(
        exact, abs=0.15
    )


@pytest.mark.parametrize("nqubits", [5, 40, 100])
def test_outcome_integers_are_exact_for_any_width(nqubits):
    backend = MPStabBackend()
    bits = np.random.default_rng(nqubits).integers(0, 2, size=(20, nqubits))
    decimals = backend.samples_to_decimal(bits, nqubits)
    assert int(decimals[0]) == int("".join(map(str, bits[0])), 2)
    assert np.array_equal(backend.samples_to_binary(decimals, nqubits), bits)


def test_backend_seed_makes_shots_reproducible():
    backend = MPStabBackend()
    runs = []
    for seed in (4, 4, 5):
        backend.set_seed(seed)
        runs.append(backend.execute_circuit(measured_circuit(), nshots=200).samples())
    assert np.array_equal(runs[0], runs[1])
    assert not np.array_equal(runs[0], runs[2])
