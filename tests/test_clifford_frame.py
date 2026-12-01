"""The Clifford frame HSMPO evolves its MPS in: full, local, or chosen per observable."""

from functools import reduce

import numpy as np
import pytest
from qibo import Circuit, gates

from mpstab.engines import QuimbEngine
from mpstab.evolutors.hsmpo import HSMPO, _localize_cliffords
from mpstab.models.noise import NoiseModel

PAULIS = {
    "I": np.eye(2),
    "X": np.array([[0, 1], [1, 0]]),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1, -1]),
}


def exact_expectation(circuit, pauli):
    state = circuit().state()
    operator = reduce(np.kron, [PAULIS[p] for p in pauli])
    return float(np.real(np.conj(state) @ operator @ state))


def random_circuit(nqubits, nlayers, rng):
    """Rotations, one-qubit Cliffords, T and two-qubit Cliffords on neighbours."""
    circuit = Circuit(nqubits)
    for _ in range(nlayers):
        for q in range(nqubits):
            rotation = [gates.RX, gates.RY, gates.RZ][rng.integers(3)]
            circuit.add(rotation(q, theta=rng.uniform(-3, 3)))
            circuit.add([gates.H, gates.S, gates.T][rng.integers(3)](q))
        for q in range(nqubits - 1):
            a, b = (q, q + 1) if rng.random() < 0.5 else (q + 1, q)
            circuit.add([gates.CZ, gates.CNOT, gates.SWAP][rng.integers(3)](a, b))
    return circuit


def kicked_ising(nqubits, nlayers, delta):
    """RZZ(pi/2) as CNOT-S-CNOT, then RX(pi/2 + delta) as H-S-H and RX(delta)."""
    circuit = Circuit(nqubits)
    for _ in range(nlayers):
        for q in range(nqubits - 1):
            circuit.add([gates.CNOT(q, q + 1), gates.S(q + 1), gates.CNOT(q, q + 1)])
        for q in range(nqubits):
            circuit.add([gates.H(q), gates.S(q), gates.H(q), gates.RX(q, theta=delta)])
    return circuit


def t_doped_clifford(nqubits, nlayers, rng):
    """Random-looking Clifford brickwork with a single T gate in the middle."""
    circuit = Circuit(nqubits)
    for layer in range(nlayers):
        for q in range(layer % 2, nqubits - 1, 2):
            circuit.add([gates.H(q), gates.S(q + 1), gates.CNOT(q, q + 1)])
        if layer == nlayers // 2:
            circuit.add(gates.T(nqubits // 2))
    return circuit


@pytest.mark.parametrize("frame", ["full", "local", "auto"])
@pytest.mark.parametrize("light_cone", [True, False])
def test_every_frame_is_exact(frame, light_cone):
    rng = np.random.default_rng(3)
    circuit = random_circuit(5, 3, rng)
    hsmpo = HSMPO(circuit, clifford_frame=frame)
    for pauli in ["ZIIIZ", "XYZIX", "IIZII"]:
        exact = exact_expectation(circuit, pauli)
        assert hsmpo.expectation(pauli, light_cone=light_cone) == pytest.approx(
            exact, abs=1e-10
        )
        value, _ = hsmpo.expectation_from_partition(pauli, 0.0, light_cone=light_cone)
        assert value == pytest.approx(exact, abs=1e-10)


def test_localize_keeps_the_circuit_and_parameters():
    rng = np.random.default_rng(5)
    circuit = random_circuit(4, 2, rng)
    full = HSMPO(circuit)
    magic, clifford = _localize_cliffords(full.magic_gates, full.clifford_circuit)
    assert all(len(gate.qubits) == 1 for gate in clifford.queue)
    added = [gate for _, gate in magic if gate.name == "rzz"]
    assert added and not any(gate.trainable for gate in added)
    local = HSMPO(circuit, clifford_frame="local")
    np.testing.assert_allclose(local.gradient("ZZII"), full.gradient("ZZII"), atol=1e-7)


def test_localize_rejects_decreasing_breakpoints():
    clifford = Circuit(2)
    clifford.add([gates.H(0), gates.CZ(0, 1)])
    magic = [(2, gates.T(0)), (1, gates.T(1))]
    with pytest.raises(ValueError):
        _localize_cliffords(magic, clifford)


def test_auto_picks_local_when_cliffords_entangle():
    # The mean magnetisation sees every rotation; in the full frame they spread
    # over many sites and overflow the bond cap, in the local one they do not.
    zbar = {"I" * q + "Z" + "I" * (9 - q): 0.1 for q in range(10)}
    hsmpo = HSMPO(kicked_ising(10, 4, 0.3), max_bond_dimension=8, clifford_frame="auto")
    _, fidelity = hsmpo.expectation(zbar, return_fidelity=True)
    assert hsmpo.last_frame == "local"
    assert fidelity == pytest.approx(1.0, abs=1e-10)


def test_auto_keeps_full_for_a_narrow_light_cone():
    # One central Z sees few dressed rotations in the full frame.
    hsmpo = HSMPO(kicked_ising(10, 5, 0.3), max_bond_dimension=8, clifford_frame="auto")
    hsmpo.expectation("I" * 5 + "Z" + "I" * 4)
    assert hsmpo.last_frame == "full"


def test_auto_picks_full_on_t_doped_cliffords():
    circuit = t_doped_clifford(10, 12, np.random.default_rng(0))
    hsmpo = HSMPO(circuit, max_bond_dimension=4, clifford_frame="auto")
    pauli = "I" * 5 + "Z" + "I" * 4
    value = hsmpo.expectation(pauli)
    assert hsmpo.last_frame == "full"
    assert value == pytest.approx(exact_expectation(circuit, pauli), abs=1e-10)


def test_auto_is_never_less_accurate_than_full():
    circuit = kicked_ising(10, 6, np.pi / 4)
    pauli = "I" * 5 + "Z" + "I" * 4
    exact = exact_expectation(circuit, pauli)
    errors = {
        frame: abs(
            HSMPO(circuit, max_bond_dimension=8, clifford_frame=frame).expectation(
                pauli
            )
            - exact
        )
        for frame in ("full", "auto")
    }
    assert errors["auto"] <= errors["full"] + 1e-12


def test_noise_needs_the_full_frame():
    hsmpo = HSMPO(kicked_ising(4, 1, 0.1), clifford_frame="local")
    with pytest.raises(ValueError):
        hsmpo.noisy_expectation("ZIII", NoiseModel())


def test_unknown_frame_raises():
    with pytest.raises(ValueError):
        HSMPO(kicked_ising(3, 1, 0.1), clifford_frame="diagonal")


def test_construction_builds_no_mps_until_needed():
    hsmpo = HSMPO(kicked_ising(4, 2, 0.1))
    assert "original_circuit_mps" not in hsmpo.__dict__
    hsmpo.expectation("ZIII")
    assert "original_circuit_mps" not in hsmpo.__dict__
    hsmpo.expectation("ZIII", light_cone=False)
    assert "original_circuit_mps" in hsmpo.__dict__


def test_bond_bound_counts_crossing_rotations():
    # Cuts after sites 0, 1, 2 are crossed twice each; the outer ones hold 2**1.
    bound = QuimbEngine().bond_bound
    assert bound([(p, 0.3) for p in ["ZZII", "IZZI", "IIZZ", "XIIX"]]) == (2, 4)
    assert bound([("IIZI", 0.3)]) == (0, 0)
    assert bound([("XXXXXX", 0.3)] * 10) == (3, 9)


def test_bond_bound_counts_a_fused_gate_by_its_schmidt_rank():
    # Rotations on one pair fuse into one gate: commuting ZZ rotations keep
    # operator Schmidt rank 2 (one bit) however many there are; generic
    # non-commuting ones reach rank 4 (two bits). Six qubits, so the cut
    # after site 2 can hold up to 2**3 and the side cap does not bind.
    bound = QuimbEngine().bond_bound
    assert bound([("IIZZII", 0.3)] * 5) == (1, 1)
    generic = [("IIZZII", 0.4), ("IIXXII", 0.7), ("IIYZII", 0.2), ("IIZIII", 0.1)]
    assert bound(generic) == (2, 2)
    assert bound([("IIZZII", 0.0)]) == (0, 0)


def test_auto_skips_the_trial_when_a_frame_is_surely_exact(monkeypatch):
    def no_trial(*args, **kwargs):
        raise AssertionError("no trial expected")

    monkeypatch.setattr(HSMPO, "_race", no_trial)
    circuit = kicked_ising(8, 2, 0.3)
    zbar = {"I" * q + "Z" + "I" * (7 - q): 0.125 for q in range(8)}
    # Eight qubits hold at most 2**4 on any cut, so both frames are surely exact.
    for bond in (None, 16):
        hsmpo = HSMPO(circuit, max_bond_dimension=bond, clifford_frame="auto")
        assert hsmpo.expectation(zbar) == pytest.approx(
            sum(c * exact_expectation(circuit, p) for p, c in zbar.items()), abs=1e-10
        )


def test_bond_bound_takes_angles_without_a_value():
    """A traced autodiff angle counts as generic: the bound stays a bound."""

    class Traced:
        def __float__(self):
            raise TypeError("no concrete value while tracing")

    bound = QuimbEngine().bond_bound
    assert bound([("IIZZII", Traced())]) == bound([("IIZZII", 0.3)])
