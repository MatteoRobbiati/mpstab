import numpy as np
import pytest
from qibo import Circuit, gates

from mpstab.evolutors.hqsmpo import HQSMPO
from mpstab.pauli import pauli_matrix
from mpstab.qpu.synthesis.cone import observable_cone, two_qubit_cost


def _pauli(label):
    matrix = np.ones((1, 1))
    for letter in label:
        matrix = np.kron(matrix, pauli_matrix(letter))
    return matrix


def _expectation(circuit, label, state):
    final = np.asarray(circuit(initial_state=state.copy()).state())
    return float(np.real(np.vdot(final, _pauli(label) @ final)))


def _random_circuit(nqubits, n_gates, rng):
    circuit = Circuit(nqubits)
    for _ in range(n_gates):
        kind = rng.integers(7)
        a, b = (int(q) for q in rng.choice(nqubits, size=2, replace=False))
        angle = float(rng.uniform(-np.pi, np.pi))
        if kind == 0:
            circuit.add(gates.CNOT(a, b))
        elif kind == 1:
            circuit.add(gates.CZ(a, b))
        elif kind == 2:
            circuit.add([gates.CNOT(a, b), gates.RZ(b, angle), gates.CNOT(a, b)])
        elif kind == 3:
            circuit.add(gates.RZ(a, angle))
        elif kind == 4:
            circuit.add(gates.RX(a, angle))
        elif kind == 5:
            circuit.add(gates.H(a))
        else:
            circuit.add(gates.S(a))
    return circuit


def _kicked_chain(nqubits, cycles):
    """Kicked Ising on a line at the Clifford coupling: kicks, then a ZZ layer."""
    circuit = Circuit(nqubits)
    for _ in range(cycles):
        for qubit in range(nqubits):
            circuit.add([gates.H(qubit), gates.RZ(qubit, np.pi / 4), gates.H(qubit)])
        for qubit in range(nqubits - 1):
            circuit.add(
                [gates.CNOT(qubit, qubit + 1), gates.SDG(qubit + 1)]
                + [gates.CNOT(qubit, qubit + 1)]
            )
    return circuit


@pytest.mark.parametrize("seed", range(6))
def test_cone_keeps_the_expectation_on_any_input(seed):
    rng = np.random.default_rng(seed)
    nqubits = 6
    circuit = _random_circuit(nqubits, 60, rng)
    label = "".join(rng.choice(list("IXYZ"), size=nqubits))
    label = label[:2] + "II" + label[4:]
    cone = observable_cone(circuit, label)
    assert len(cone.queue) <= len(circuit.queue)
    for _ in range(3):
        state = rng.normal(size=2**nqubits) + 1j * rng.normal(size=2**nqubits)
        state /= np.linalg.norm(state)
        assert _expectation(cone, label, state) == pytest.approx(
            _expectation(circuit, label, state), abs=1e-10
        )


def test_cone_cuts_a_commuting_layer_to_the_blocks_it_touches():
    # Z on qubit 3 of a line: the last ZZ layer commutes with it, and each
    # earlier layer adds the bonds touching the cone, 2, 4 and 6 for four
    # cycles, each one CNOT.
    circuit = _kicked_chain(8, 4)
    cone = observable_cone(circuit, "IIIZIIII")
    two_qubit = sum(len(gate.qubits) == 2 for gate in cone.queue)
    assert two_qubit == 2 * 12
    assert two_qubit_cost(cone) == 12
    rng = np.random.default_rng(0)
    state = rng.normal(size=2**8) + 1j * rng.normal(size=2**8)
    state /= np.linalg.norm(state)
    assert _expectation(cone, "IIIZIIII", state) == pytest.approx(
        _expectation(circuit, "IIIZIIII", state), abs=1e-10
    )


def test_cost_follows_the_known_product_state():
    zero_control = Circuit(2)
    zero_control.add(gates.CNOT(0, 1))
    assert two_qubit_cost(zero_control) == 0

    bell = Circuit(2)
    bell.add([gates.H(0), gates.CNOT(0, 1)])
    assert two_qubit_cost(bell) == 1

    # A SWAP of known qubits leaves a product state: no CNOT.
    swap = Circuit(2)
    swap.add([gates.H(0), gates.SWAP(0, 1)])
    assert two_qubit_cost(swap) == 0

    # Once entangled, a block costs what its unitary needs: a SWAP, three.
    entangled = Circuit(3)
    entangled.add([gates.H(0), gates.CNOT(0, 1), gates.H(2), gates.CNOT(2, 0)])
    entangled.add(gates.SWAP(1, 2))
    assert two_qubit_cost(entangled) == 1 + 1 + 3

    # Any two-qubit state needs at most one CNOT from a product.
    rng = np.random.default_rng(0)
    q, r = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    haar = q * (np.diag(r) / np.abs(np.diag(r)))
    state = Circuit(2)
    state.add([gates.H(0), gates.RY(1, 0.4), gates.Unitary(haar, 0, 1)])
    assert two_qubit_cost(state) == 1
    unknown = Circuit(3)
    unknown.add([gates.H(0), gates.CNOT(0, 2), gates.H(1), gates.CNOT(1, 2)])
    unknown.add(gates.Unitary(haar, 0, 1))
    assert two_qubit_cost(unknown) == 1 + 1 + 3


def test_cost_of_one_known_qubit():
    # Qubit 1 is entangled with 2; a CNOT controlled by the untouched qubit 0
    # is the identity, one controlled by qubit 1 is not.
    circuit = Circuit(3)
    circuit.add([gates.H(1), gates.CNOT(1, 2), gates.CNOT(0, 1)])
    assert two_qubit_cost(circuit) == 1
    circuit.add([gates.CNOT(1, 2), gates.CNOT(1, 0)])
    assert two_qubit_cost(circuit) == 3
    # Moving an unknown state onto a known qubit takes two CNOTs, not a SWAP's three.
    moved = Circuit(3)
    moved.add([gates.H(1), gates.CNOT(1, 2), gates.SWAP(0, 1)])
    assert two_qubit_cost(moved) == 1 + 2


def test_recipe_prices_the_original_on_its_cone():
    circuit = _kicked_chain(8, 4)
    model = HQSMPO(
        circuit, max_bond_dimension=2, progress=False, head_synthesis="extraction"
    )
    result = model.recipe("IIIZIIII", classical_check="bounds", n_cuts=1)
    assert result.original_two_qubit_gates == 12
    assert result.original_two_qubit_gates_total == 2 * 7 * 4
