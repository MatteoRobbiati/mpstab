"""
`HSMPO.expectation(method=...)`: the exact light-cone contraction against the
statevector, and how `"auto"` chooses between it and the MPS evolution.
"""

import numpy as np
import pytest
from qibo import Circuit, gates
from qibo.hamiltonians import SymbolicHamiltonian
from qibo.symbols import X, Y, Z
from test_clifford_frame import exact_expectation, kicked_ising, random_circuit

from mpstab.evolutors import contraction
from mpstab.evolutors.hsmpo import HSMPO
from mpstab.pauli import pauli_matrix

CENTRAL_Z = "I" * 5 + "Z" + "I" * 4


def exact_observable(circuit, terms, constant=0.0):
    state = circuit().state()
    operator = sum(c * pauli_matrix(p) for p, c in terms.items())
    return constant + float(np.real(np.conj(state) @ operator @ state))


@pytest.mark.parametrize("frame", ["full", "local", "auto"])
def test_exact_contraction_matches_the_statevector(frame):
    circuit = random_circuit(5, 3, np.random.default_rng(3))
    # A cap of 2 truncates the MPS; the contraction never uses it.
    hsmpo = HSMPO(circuit, max_bond_dimension=2, clifford_frame=frame)
    for pauli in ["ZIIIZ", "XYZIX", "IIZII"]:
        value, fidelity = hsmpo.expectation(
            pauli, return_fidelity=True, method="exact_contraction"
        )
        assert value == pytest.approx(exact_expectation(circuit, pauli), abs=1e-10)
        assert fidelity == 1.0
        assert hsmpo.last_method == "exact_contraction"
        assert hsmpo.last_frame in ("full", "local")


def test_exact_contraction_of_a_hamiltonian_with_a_constant():
    circuit = random_circuit(4, 3, np.random.default_rng(7))
    hamiltonian = SymbolicHamiltonian(
        0.5 + 0.3 * Z(0) * Z(1) - 0.7 * X(1) * Y(3) + 1.1 * Z(2)
    )
    terms = {"ZZII": 0.3, "IXIY": -0.7, "IIZI": 1.1}
    hsmpo = HSMPO(circuit, max_bond_dimension=2)
    assert hsmpo.expectation(hamiltonian, method="exact_contraction") == pytest.approx(
        exact_observable(circuit, terms, constant=0.5), abs=1e-10
    )


def test_exact_contraction_of_an_identity_term():
    circuit = random_circuit(4, 2, np.random.default_rng(5))
    terms = {"ZZII": 0.7, "IIII": 0.1, "IXIY": -0.4}
    hsmpo = HSMPO(circuit, max_bond_dimension=2)
    assert hsmpo.expectation(terms, method="exact_contraction") == pytest.approx(
        exact_observable(circuit, terms), abs=1e-10
    )


def test_exact_contraction_from_a_product_initial_state():
    circuit = random_circuit(4, 2, np.random.default_rng(11))
    initial = Circuit(4)
    initial.add([gates.RY(0, theta=0.4), gates.H(1), gates.X(2), gates.T(3)])
    initial.add(gates.RX(3, theta=-1.2))
    hsmpo = HSMPO(circuit, initial_state=initial, max_bond_dimension=2)
    for pauli in ["ZIZI", "XXYZ", "IYII"]:
        assert hsmpo.expectation(pauli, method="exact_contraction") == pytest.approx(
            exact_expectation(initial + circuit, pauli), abs=1e-10
        )


def test_auto_evolves_the_mps_without_a_cap():
    circuit = random_circuit(5, 3, np.random.default_rng(3))
    hsmpo = HSMPO(circuit)
    assert hsmpo.expectation("XYZIX") == pytest.approx(
        exact_expectation(circuit, "XYZIX"), abs=1e-10
    )
    assert hsmpo.last_method == "mps_evolution"


def test_auto_evolves_the_mps_when_it_fits_the_cap():
    # One central Z in the full frame needs few rotations: their bound stays
    # within the cap, so the MPS is exact.
    circuit = kicked_ising(10, 2, 0.3)
    hsmpo = HSMPO(circuit, max_bond_dimension=64)
    hsmpo.expectation(CENTRAL_Z)
    assert hsmpo.last_method == "mps_evolution"


def test_auto_contracts_when_the_mps_would_truncate():
    circuit = kicked_ising(10, 6, np.pi / 4)
    exact = exact_expectation(circuit, CENTRAL_Z)
    hsmpo = HSMPO(circuit, max_bond_dimension=4, clifford_frame="auto")
    truncated = hsmpo.expectation(CENTRAL_Z, method="mps_evolution")
    assert hsmpo.last_method == "mps_evolution"
    assert abs(truncated - exact) > 1e-3
    value, fidelity = hsmpo.expectation(CENTRAL_Z, return_fidelity=True)
    assert hsmpo.last_method == "exact_contraction"
    assert value == pytest.approx(exact, abs=1e-10)
    assert fidelity == 1.0


def test_auto_falls_back_to_the_mps_over_the_flop_budget(monkeypatch):
    monkeypatch.setattr(contraction, "EXACT_CONTRACTION_FLOP_BUDGET", 0.0)
    hsmpo = HSMPO(kicked_ising(10, 6, np.pi / 4), max_bond_dimension=4)
    _, fidelity = hsmpo.expectation(CENTRAL_Z, return_fidelity=True)
    assert hsmpo.last_method == "mps_evolution"
    assert fidelity < 1.0


def test_partition_contracts_the_sampled_circuit():
    circuit = kicked_ising(6, 4, np.pi / 4)
    hsmpo = HSMPO(circuit, max_bond_dimension=2)
    pauli = "IIZIII"
    value, partitions = hsmpo.expectation_from_partition(
        pauli, 0.0, return_partitions=True, method="exact_contraction"
    )
    assert hsmpo.last_method == "exact_contraction"
    assert partitions["mps"] is None
    assert value == pytest.approx(exact_expectation(circuit, pauli), abs=1e-10)


def test_unknown_method_is_rejected():
    hsmpo = HSMPO(random_circuit(3, 1, np.random.default_rng(0)))
    with pytest.raises(ValueError, match="Unknown method"):
        hsmpo.expectation("ZII", method="contraction")
    with pytest.raises(ValueError, match="Unknown method"):
        hsmpo.expectation_from_partition("ZII", 0.0, method="mps")


def test_exact_contraction_needs_the_light_cone():
    hsmpo = HSMPO(random_circuit(3, 1, np.random.default_rng(0)))
    with pytest.raises(ValueError, match="cached MPS"):
        hsmpo.expectation("ZII", light_cone=False, method="exact_contraction")


def test_exact_contraction_rejects_a_replaced_state():
    hsmpo = HSMPO(random_circuit(3, 1, np.random.default_rng(0)))
    hsmpo.minimize_expectation("ZZI", bond_dims=2, max_sweeps=2, verbosity=0)
    with pytest.raises(ValueError, match="cached MPS"):
        hsmpo.expectation("ZII", method="exact_contraction")
    hsmpo.expectation("ZII")
    assert hsmpo.last_method == "mps_evolution"


def test_light_cone_network_of_nothing_is_one():
    network = contraction.light_cone_network(
        [], "II", contraction.product_state_vectors(2, [])
    )
    value = contraction.contract(network, contraction.plan_contraction(network))
    assert value == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("letter", ["X", "Y", "Z"])
def test_light_cone_network_of_one_rotation(letter):
    # <0| R^dag Z R |0> with R = exp(-i theta/2 P): cos(theta) for X and Y,
    # 1 for Z, which commutes with Z.
    theta = 0.7
    network = contraction.light_cone_network(
        [(letter, theta)], "Z", contraction.product_state_vectors(1, [])
    )
    value = contraction.contract(network, contraction.plan_contraction(network))
    expected = 1.0 if letter == "Z" else np.cos(theta)
    assert value == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("search_from_flops", [np.inf, 0.0], ids=["greedy", "search"])
def test_plan_contraction_slices_to_the_memory_budget(monkeypatch, search_from_flops):
    # 64 KiB, 4096 complex128 entries, force the 10-qubit cone (width 18) to be
    # sliced; a threshold of 0 sends it through the hyper-optimizer search.
    monkeypatch.setattr(contraction, "EXACT_CONTRACTION_MEMORY_BUDGET_BYTES", 2**16)
    monkeypatch.setattr(contraction, "_SEARCH_FROM_FLOPS", search_from_flops)
    circuit = kicked_ising(10, 3, np.pi / 4)
    hsmpo = HSMPO(circuit)
    ((pauli, sign),) = hsmpo.stab_engine.backpropagate_many(
        [CENTRAL_Z], hsmpo.clifford_circuit
    )
    network = contraction.light_cone_network(
        list(hsmpo._dressed_rotations()), pauli, hsmpo._initial_vectors()
    )
    tree = contraction.plan_contraction(network)
    assert tree.max_size() <= 2**12
    assert tree.multiplicity > 1
    assert sign * contraction.contract(network, tree) == pytest.approx(
        exact_expectation(circuit, CENTRAL_Z), abs=1e-10
    )
