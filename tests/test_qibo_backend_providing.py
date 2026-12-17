import numpy as np
import pytest
from qibo import construct_backend, set_backend
from qibo.hamiltonians import SymbolicHamiltonian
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
