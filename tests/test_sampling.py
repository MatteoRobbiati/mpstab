"""Exact measurement sampling through the Bruhat split of the Clifford frame."""

import logging

import numpy as np
import pytest
from qibo import Circuit, gates

from mpstab import HSMPO
from mpstab.engines import QuimbEngine, StimEngine
from mpstab.evolutors import sampling
from mpstab.evolutors.sampling import measurement_frame, sample_in_basis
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


@pytest.mark.parametrize("nqubits", [1, 2, 5, 12])
def test_measurement_frame_leaves_a_relabelling(nqubits):
    """For random Cliffords the split passes its own checks and A is invertible."""
    rng = np.random.default_rng(nqubits)
    for _ in range(5):
        frame = measurement_frame(
            random_clifford_circuit(nqubits, rng), stab_engine=StimEngine()
        )
        determinant = np.linalg.det(frame.relabel_matrix.astype(float))
        assert round(determinant) % 2 == 1


@pytest.mark.parametrize("nqubits", [5, 30])
def test_frame_rotations_grow_linearly_with_the_hadamards(nqubits):
    """At most nine rotations per qubit of T, however many CZs the graph has."""
    frame = measurement_frame(
        random_clifford_circuit(nqubits, np.random.default_rng(nqubits)),
        stab_engine=StimEngine(),
    )
    assert len(frame.rotations) <= 9 * len(frame.hadamard_qubits)


@pytest.mark.parametrize("name", CIRCUITS)
def test_distribution_is_the_born_distribution(name):
    """Every outcome's probability matches the statevector's, to machine precision."""
    circuit = CIRCUITS[name]()
    hsmpo = HSMPO(circuit, tn_engine=QuimbEngine(svd_cutoff=0.0), progress=False)
    frame = measurement_frame(hsmpo.clifford_circuit, stab_engine=hsmpo.stab_engine)
    state = hsmpo.tn_engine.copy_state(hsmpo.original_circuit_mps)
    hsmpo.tn_engine.pauli_rots(state, frame.rotations, None)
    amplitudes = np.asarray(state.to_dense()).ravel()
    nqubits = circuit.nqubits
    every_z = (
        (np.arange(2**nqubits)[:, None] >> np.arange(nqubits - 1, -1, -1)) & 1
    ).astype(np.uint8)
    probabilities = np.zeros(2**nqubits)
    probabilities[bitstring_index(frame.relabel(every_z))] = np.abs(amplitudes) ** 2
    np.testing.assert_allclose(probabilities, born_distribution(circuit), atol=1e-12)


def test_sampled_frequencies_converge(tn_engine):
    """Every engine with a site view samples the Born distribution."""
    circuit = CIRCUITS["clifford_t"]()
    hsmpo = HSMPO(circuit, tn_engine=tn_engine, progress=False)
    if not tn_engine.has_site_view:
        with pytest.raises(NotImplementedError, match="bitstring sampling"):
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
