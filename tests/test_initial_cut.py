import numpy as np
import pytest
from qibo import Circuit, gates

from mpstab.evolutors.hqsmpo import HQSMPO
from mpstab.pauli import pauli_matrix
from mpstab.qpu import PauliSampling

NQUBITS = 4


def _layered(nqubits=NQUBITS, layers=4, seed=0):
    """A layer of one-qubit rotations, then CNOT bricks and RX layers."""
    rng = np.random.default_rng(seed)
    circuit = Circuit(nqubits)
    for q in range(nqubits):
        circuit.add(gates.RY(q, rng.uniform(-np.pi, np.pi)))
        circuit.add(gates.RZ(q, rng.uniform(-np.pi, np.pi)))
    for layer in range(layers):
        for q in range(layer % 2, nqubits - 1, 2):
            circuit.add(gates.CNOT(q, q + 1))
        for q in range(nqubits):
            circuit.add(gates.RX(q, rng.uniform(-np.pi, np.pi)))
    return circuit


def _initial_state(nqubits=NQUBITS):
    state = Circuit(nqubits)
    state.add(gates.X(0))
    state.add(gates.H(2))
    state.add(gates.RY(3, 0.4))
    return state


def _model(initial_cut=0, initial_state=None, light_cone=False):
    return HQSMPO(
        _layered(),
        initial_state=initial_state,
        initial_cut=initial_cut,
        light_cone=light_cone,
        head_synthesis="extraction",
        progress=False,
    )


def _head_state(head):
    return np.asarray((head.circuit + head.residual_circuit)().state())


def _apply(state, pauli):
    psi = state.reshape((2,) * len(pauli))
    for q, letter in enumerate(pauli):
        if letter != "I":
            psi = np.moveaxis(
                np.tensordot(pauli_matrix(letter), psi, axes=([1], [q])), 0, q
            )
    return psi.reshape(-1)


@pytest.mark.parametrize("with_state", [False, True])
def test_the_initial_cut_prepares_the_same_head(with_state):
    # The first 2n rotations act on one qubit each: they leave a product state.
    initial_state = _initial_state() if with_state else None
    full = _model(initial_state=initial_state)
    cut = _model(initial_cut=2 * NQUBITS, initial_state=initial_state)
    n_rotations = len(full._dressed_rotations())
    for k in (2 * NQUBITS, (2 * NQUBITS + n_rotations) // 2, n_rotations):
        reference = _head_state(full.resynthesize_head(k))
        state = _head_state(cut.resynthesize_head(k))
        assert abs(np.vdot(reference, state)) == pytest.approx(1.0, abs=1e-9)


def test_the_initial_cut_gives_the_full_value():
    circuit = _layered()
    observable = "IZXI"
    exact_state = np.asarray(circuit().state())
    exact = float(np.real(np.vdot(exact_state, _apply(exact_state, observable))))
    model = _model(initial_cut=2 * NQUBITS, light_cone=True)
    cut = len(model._dressed_rotations()) // 2
    plan = model.plan(
        observable,
        cut,
        method=PauliSampling(n_string_samples=20_000),
        n_shots=10_000,
        seed=0,
        out_folder=False,
    )
    assert plan.truncation_l2 == pytest.approx(0.0, abs=1e-9)
    head = model.resynthesize_head(cut, observable=observable)
    state = np.asarray(head.circuit().state())
    groups, coefficients = plan.recombination
    value = plan.constant + sum(
        coefficients[m] * np.real(np.vdot(state, _apply(state, m)))
        for group in groups
        for m in group.members
    )
    assert value == pytest.approx(exact, abs=1e-9)


def test_the_initial_cut_must_leave_a_product_state():
    # The first RX after the CNOT layer acts on a control: X_q X_{q+1}.
    model = _model(initial_cut=2 * NQUBITS + 1)
    with pytest.raises(ValueError, match="not a product state"):
        model.resynthesize_head(3 * NQUBITS)
    with pytest.raises(ValueError, match="cut >= initial_cut"):
        _model(initial_cut=2 * NQUBITS).resynthesize_head(NQUBITS)
