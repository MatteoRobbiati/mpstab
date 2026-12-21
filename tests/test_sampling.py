"""Exact measurement sampling: measurement frame, gauged replay, shots."""

import logging

import numpy as np
import pytest
from qibo import Circuit, gates

from mpstab import HSMPO
from mpstab.engines import QuimbEngine, StimEngine
from mpstab.engines.stabilizers._core.conjugation import conjugate_through
from mpstab.evolutors import sampling
from mpstab.evolutors.sampling import product_state_rotations, sample_in_basis
from mpstab.models.ansatze import HardwareEfficient, KickedIsing

NQUBITS = 6


def random_clifford_circuit(nqubits: int, rng: np.random.Generator) -> Circuit:
    """A random circuit of H, S and CNOT, deep enough to scramble."""
    circuit = Circuit(nqubits)
    for _ in range(8 * nqubits):
        qubit = int(rng.integers(nqubits))
        choice = rng.integers(3) if nqubits > 1 else rng.integers(2)
        if choice == 0:
            circuit.add(gates.H(qubit))
        elif choice == 1:
            circuit.add(gates.S(qubit))
        else:
            other = int(rng.choice([q for q in range(nqubits) if q != qubit]))
            circuit.add(gates.CNOT(qubit, other))
    return circuit


def clifford_t_circuit(nqubits: int, n_t: int, seed: int) -> Circuit:
    """Random Clifford circuits with one T gate between each pair."""
    rng = np.random.default_rng(seed)
    circuit = Circuit(nqubits)
    for k in range(n_t + 1):
        circuit.add(random_clifford_circuit(nqubits, rng).queue)
        if k < n_t:
            circuit.add(gates.T(int(rng.integers(nqubits))))
    return circuit


def hardware_efficient_circuit(nqubits: int, seed: int) -> Circuit:
    circuit = HardwareEfficient(nqubits=nqubits, nlayers=2).circuit
    rng = np.random.default_rng(seed)
    circuit.set_parameters(rng.uniform(0, 2 * np.pi, len(circuit.get_parameters())))
    return circuit


CIRCUITS = {
    "clifford": lambda: clifford_t_circuit(NQUBITS, 0, seed=1),
    "clifford_t": lambda: clifford_t_circuit(NQUBITS, 4, seed=2),
    "kicked_ising": lambda: KickedIsing(
        nqubits=NQUBITS, n_steps=3, theta_h=0.7
    ).circuit,
    "hardware_efficient": lambda: hardware_efficient_circuit(NQUBITS, seed=3),
    "wide_clifford_t": lambda: clifford_t_circuit(10, 3, seed=4),
}


def bitstring_index(bitstrings: np.ndarray) -> np.ndarray:
    """Statevector index of each row, qubit 0 the most significant bit."""
    weights = 2 ** np.arange(bitstrings.shape[1] - 1, -1, -1)
    return bitstrings.astype(np.int64) @ weights


def born_distribution(circuit: Circuit) -> np.ndarray:
    return np.asarray(circuit.copy(deep=True)().probabilities())


def all_bitstrings(nqubits: int) -> np.ndarray:
    return (
        (np.arange(2**nqubits)[:, None] >> np.arange(nqubits - 1, -1, -1)) & 1
    ).astype(np.uint8)


def sampled_distribution(hsmpo, setting: str) -> np.ndarray:
    """
    The exact distribution :func:`sample_in_basis` samples: the gauged MPS's
    probabilities, every bitstring relabelled as the shots are.
    """
    engine = hsmpo.tn_engine
    frame = hsmpo.stab_engine.measurement_frame(hsmpo.clifford_circuit, setting)
    plus = Circuit(hsmpo.nqubits)
    plus.add([gates.H(qubit) for qubit in frame.hadamard_qubits])
    state = engine.build_circuit_mps(
        n=hsmpo.nqubits, initial_state_circuit=plus, max_bond_dimension=None
    )
    rotations = frame.replayed(
        product_state_rotations(hsmpo.initial_state) + list(hsmpo._dressed_rotations())
    )
    gauge, kept_fraction = engine.gauged_replay(state, rotations, None)
    assert kept_fraction == pytest.approx(1.0)
    amplitudes = np.asarray(state.to_dense()).ravel()
    outcomes = frame.relabel(gauge.relabel(all_bitstrings(hsmpo.nqubits)))
    probabilities = np.zeros(2**hsmpo.nqubits)
    probabilities[bitstring_index(outcomes)] = np.abs(amplitudes) ** 2
    return probabilities


def measured_born_distribution(circuit: Circuit, setting: str) -> np.ndarray:
    """Born distribution of ``circuit`` measured in the bases of ``setting``."""
    measured = circuit.copy(deep=True)
    for qubit, letter in enumerate(setting):
        measured.add([gate(qubit) for gate in sampling.BASIS_CHANGES[letter]])
    return born_distribution(measured)


@pytest.mark.parametrize("nqubits", [1, 2, 5, 12])
def test_measurement_frame_leaves_a_relabelling(nqubits, stab_engine):
    """For random Cliffords the split passes its own checks and A is invertible."""
    rng = np.random.default_rng(nqubits)
    for _ in range(5):
        frame = stab_engine.measurement_frame(random_clifford_circuit(nqubits, rng))
        determinant = np.linalg.det(frame.relabel_matrix.astype(float))
        assert round(determinant) % 2 == 1


@pytest.mark.parametrize("nqubits", [5, 30])
def test_frame_rotations_grow_linearly_with_the_hadamards(nqubits):
    """At most nine rotations per qubit of T, however many CZs the graph has."""
    frame = StimEngine().measurement_frame(
        random_clifford_circuit(nqubits, np.random.default_rng(nqubits))
    )
    assert len(frame.rotations) <= 9 * len(frame.hadamard_qubits)


def test_conjugation_kernel_matches_the_engine(stab_engine):
    """The bit-sliced kernel conjugates as the stabilizers engines do."""
    rng = np.random.default_rng(5)
    nqubits = 7
    names = ["H", "S", "SDG", "CZ", "CNOT"]
    qibo_gates = {
        "H": gates.H,
        "S": gates.S,
        "SDG": gates.SDG,
        "CZ": gates.CZ,
        "CNOT": gates.CNOT,
    }
    gate_list, circuit = [], Circuit(nqubits)
    for _ in range(60):
        name = names[int(rng.integers(len(names)))]
        qubits = tuple(
            int(q)
            for q in rng.choice(
                nqubits, 2 if name in ("CZ", "CNOT") else 1, replace=False
            )
        )
        gate_list.append((name, qubits))
        circuit.add(qibo_gates[name](*qubits))
    paulis = ["".join(rng.choice(list("IXYZ"), nqubits)) for _ in range(100)]
    # backpropagation through the circuit is conjugation by its inverse gates,
    # last gate first
    inverse = [
        ({"S": "SDG", "SDG": "S"}.get(name, name), qubits)
        for name, qubits in reversed(gate_list)
    ]
    expected = [
        (pauli, int(sign))
        for pauli, sign in stab_engine.backpropagate_many(paulis, circuit)
    ]
    assert conjugate_through(paulis, np.ones(len(paulis)), inverse) == expected


def test_gauge_moves_on_entangling_circuits():
    """The distribution tests exercise the gauge: it picks gates on them."""
    hsmpo = HSMPO(CIRCUITS["kicked_ising"](), progress=False)
    frame = hsmpo.stab_engine.measurement_frame(hsmpo.clifford_circuit)
    state = hsmpo.tn_engine.build_circuit_mps(
        n=NQUBITS, initial_state_circuit=Circuit(NQUBITS), max_bond_dimension=None
    )
    gauge, _ = hsmpo.tn_engine.gauged_replay(
        state, frame.replayed(hsmpo._dressed_rotations()), None
    )
    assert len(gauge) > 0


@pytest.mark.parametrize("name", CIRCUITS)
def test_distribution_is_the_born_distribution(name, stab_engine):
    """Every outcome's probability matches the statevector's, to machine precision."""
    circuit = CIRCUITS[name]()
    hsmpo = HSMPO(
        circuit,
        tn_engine=QuimbEngine(svd_cutoff=0.0),
        stab_engine=stab_engine,
        progress=False,
    )
    setting = "Z" * circuit.nqubits
    np.testing.assert_allclose(
        sampled_distribution(hsmpo, setting), born_distribution(circuit), atol=1e-12
    )


@pytest.mark.parametrize("setting", ["XXXXXX", "YZXIYX", "IYYZXZ"])
def test_distribution_in_other_bases(setting):
    circuit = CIRCUITS["clifford_t"]()
    hsmpo = HSMPO(circuit, tn_engine=QuimbEngine(svd_cutoff=0.0), progress=False)
    np.testing.assert_allclose(
        sampled_distribution(hsmpo, setting),
        measured_born_distribution(circuit, setting),
        atol=1e-12,
    )


def test_distribution_from_a_product_initial_state():
    """A product initial state joins the replay as rotations."""
    circuit = CIRCUITS["clifford_t"]()
    initial_state = Circuit(NQUBITS)
    initial_state.add(
        [
            gates.RY(0, 0.4),
            gates.RZ(0, 1.1),
            gates.X(2),
            gates.H(3),
            gates.U3(5, 0.3, 0.8, -0.5),
        ]
    )
    hsmpo = HSMPO(
        circuit,
        tn_engine=QuimbEngine(svd_cutoff=0.0),
        initial_state=initial_state,
        progress=False,
    )
    np.testing.assert_allclose(
        sampled_distribution(hsmpo, "Z" * NQUBITS),
        born_distribution(initial_state + circuit),
        atol=1e-12,
    )


def test_sampled_frequencies_converge(tn_engine):
    """Every engine with a site view samples the Born distribution."""
    circuit = CIRCUITS["clifford_t"]()
    hsmpo = HSMPO(circuit, tn_engine=tn_engine, progress=False)
    if not tn_engine.has_site_view:
        with pytest.raises(NotImplementedError, match="gauged replay"):
            sample_in_basis(hsmpo, "Z" * NQUBITS, 10, np.random.default_rng(7))
        return
    outcomes, fidelity = sample_in_basis(
        hsmpo, "Z" * NQUBITS, 100_000, np.random.default_rng(7)
    )
    frequencies = np.bincount(bitstring_index(outcomes), minlength=2**NQUBITS)
    total_variation = np.abs(
        frequencies / len(outcomes) - born_distribution(circuit)
    ).sum()
    assert 0.5 * total_variation < 0.02
    assert fidelity == pytest.approx(1.0)


def test_expectation_with_shots_matches_the_exact_value():
    """X, Y and Z terms estimated from shots agree with the exact values."""
    hsmpo = HSMPO(CIRCUITS["kicked_ising"](), progress=False)
    observables = ["ZZIIII", "IXXIII", "IIYZXI", {"XIIIIZ": 0.5, "IIZIII": -1.0}]
    exact = hsmpo.expectation(observable=observables)
    nshots = 50_000
    estimated = hsmpo.expectation(observable=observables, nshots=nshots, seed=3)
    np.testing.assert_allclose(estimated, exact, atol=6 / np.sqrt(nshots))


def test_expectation_with_shots_is_reproducible():
    hsmpo = HSMPO(CIRCUITS["hardware_efficient"](), progress=False)
    first = hsmpo.expectation(observable="XXIIII", nshots=500, seed=11)
    again = hsmpo.expectation(observable="XXIIII", nshots=500, seed=11)
    other = hsmpo.expectation(observable="XXIIII", nshots=500, seed=12)
    assert first == again
    assert first != other


@pytest.mark.parametrize("nshots", [0, -3, 2.5, True])
def test_nshots_must_be_a_positive_integer(nshots):
    hsmpo = HSMPO(CIRCUITS["clifford"](), progress=False)
    with pytest.raises(ValueError, match="positive integer"):
        hsmpo.expectation(observable="ZIIIII", nshots=nshots)


def test_shot_noise_is_announced_when_it_changes(monkeypatch):
    """One notice per change between exact values and shots, none in between."""
    messages = []

    class Collect(logging.Handler):
        def emit(self, record):
            messages.append(record.getMessage())

    handler = Collect()
    logging.getLogger("mpstab").addHandler(handler)
    monkeypatch.setattr(sampling, "_announced_nshots", sampling._NOTHING_ANNOUNCED)
    try:
        hsmpo = HSMPO(CIRCUITS["clifford"](), progress=False)
        for nshots in [None, None, 100, 100, None]:
            hsmpo.expectation(observable="ZIIIII", nshots=nshots, seed=1)
    finally:
        logging.getLogger("mpstab").removeHandler(handler)
    assert [message[0] for message in messages] == ["🎯", "🎲", "🎯"]
    assert "100 shots" in messages[1]
