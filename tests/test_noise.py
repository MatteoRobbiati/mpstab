"""Tests for mpstab.models.noise: Pauli, coherent and Kraus noise in the HSMPO frame."""

import inspect
import itertools
import textwrap
from dataclasses import replace

import numpy as np
import pytest
import stim
from qibo import Circuit, gates
from scipy import sparse
from utils import monte_carlo_expectation_from_noise_model

import mpstab.models.noise
from mpstab import HSMPO
from mpstab.engines import NativeTensorNetworkEngine, QuimbEngine
from mpstab.engines.tensor_networks._core import kernels
from mpstab.hamiltonians import pauli_terms
from mpstab.models import ansatze
from mpstab.models.ansatze import HardwareEfficient, KickedIsing
from mpstab.models.noise import (
    AmplitudeDampingError,
    CoherentError,
    DepolarizingError,
    KrausError,
    MonteCarloNoiseSampling,
    NoiseModel,
    NoiseMPO,
    PauliError,
    ReadoutError,
    StatePreparationError,
    ThermalRelaxationError,
)
from mpstab.models.noise.compile import CompiledNoise, _PauliSet, compile_noise
from mpstab.models.noise.events import (
    CoherentRotation,
    KrausChannel,
    NoiseEvent,
    PauliChannel,
)
from mpstab.models.noise.mc_noise_estimator import (
    PILOT_SAMPLES,
    _ControlVariates,
    _stratum_weights,
    monte_carlo_expectation,
)
from mpstab.models.noise.model import _depth, _moments, _qibo_gate
from mpstab.models.noise.noise_mpo import (
    NoiseGradient,
    noise_gradient,
    noise_mpo_expectation,
    noise_mpo_expectations,
)
from mpstab.pauli import _symplectic, anticommutation, pauli_light_cone, pauli_matrix

OBSERVABLE = {"ZZIII": 0.7, "IXIXI": -0.4, "IIYZI": 0.3}


def _exact_expectation(circuit: Circuit, events, observable: dict) -> float:
    """``<observable>`` on a qibo density matrix with the events inserted."""
    by_gate = {}
    for event in events:
        by_gate.setdefault(event.after_gate, []).append(event)

    noisy = Circuit(circuit.nqubits, density_matrix=True)

    def add_events(index):
        for event in by_gate.get(index, ()):
            if isinstance(event, PauliChannel):
                noisy.add(
                    gates.PauliNoiseChannel(event.qubits, list(event.probs.items()))
                )
            else:
                support = [q for q, p in enumerate(event.generator) if p != "I"]
                local = "".join(event.generator[q] for q in support)
                unitary = np.cos(event.angle / 2) * np.eye(
                    2 ** len(support)
                ) - 1j * np.sin(event.angle / 2) * pauli_matrix(local)
                noisy.add(gates.Unitary(unitary, *support))

    add_events(-1)
    for index, gate in enumerate(circuit.queue):
        noisy.add(gate)
        add_events(index)

    rho = noisy().state()
    return sum(
        c * np.real(np.trace(rho @ pauli_matrix(p))) for p, c in observable.items()
    )


def _hardware_efficient():
    np.random.seed(3)
    return HardwareEfficient(nqubits=5, nlayers=2)


def _kicked_ising():
    return KickedIsing(nqubits=5, n_steps=2, theta_h=0.8, theta_z=0.3, theta_j=0.4)


ANSATZE = [_hardware_efficient, _kicked_ising]


def _depolarizing(circuit, p):
    return [
        PauliChannel(index, (q,), {label: p / 3 for label in "XYZ"})
        for index, gate in enumerate(circuit.queue)
        for q in gate.qubits
    ]


def _correlated(circuit, rng):
    """A random correlated channel after every two-qubit gate, local noise elsewhere."""
    events = []
    for index, gate in enumerate(circuit.queue):
        if len(gate.qubits) == 2:
            probs = {"ZZ": rng.uniform(0, 0.02), "XY": rng.uniform(0, 0.01)}
            probs["IX"] = rng.uniform(0, 0.01)
        else:
            probs = {"Z": rng.uniform(0, 0.02), "X": rng.uniform(0, 0.005)}
        events.append(PauliChannel(index, gate.qubits, probs))
    return events


def _coherent(circuit, rng):
    """ZZ crosstalk after every two-qubit gate and an over-rotation after every RY/RX."""
    n = circuit.nqubits
    events = []
    for index, gate in enumerate(circuit.queue):
        labels = ["I"] * n
        if len(gate.qubits) == 2:
            for q in gate.qubits:
                labels[q] = "Z"
        elif gate.name in ("rx", "ry"):
            labels[gate.qubits[0]] = gate.name[1].upper()
        else:
            continue
        events.append(CoherentRotation(index, "".join(labels), rng.uniform(-0.1, 0.1)))
    return events


# -- Flip vectors ---------------------------------------------------------------


def _hand_circuit():
    circuit = Circuit(2)
    circuit.add(gates.H(0))
    circuit.add(gates.RZ(0, theta=0.3))  # magic, dressed by H: generator XI
    circuit.add(gates.CNOT(0, 1))
    circuit.add(gates.RX(1, theta=0.5))  # magic, dressed by CNOT.H: generator IX
    return circuit


def test_flip_vectors_by_hand():
    events = [
        PauliChannel(0, (0,), {"X": 0.1}),  # dressed ZI: anticommutes with XI
        PauliChannel(2, (1,), {"Z": 0.1}),  # dressed XZ: after XI, flips IX
        PauliChannel(-1, (0, 1), {"ZZ": 0.1}),  # undressed: flips XI and IX
    ]
    compiled = compile_noise(HSMPO(_hand_circuit()), events)

    assert compiled.generators == ["XI", "IX"]
    # Faults are stored in circuit order, so the initial-state one comes first.
    assert compiled.fault_paulis == ["ZZ", "ZI", "XZ"]
    np.testing.assert_array_equal(
        compiled.flips, [[True, True], [True, False], [False, True]]
    )
    # Z on the control commutes with the CNOT, so ZI is dressed to XI by the H.
    assert compiled.dress_observable("ZI") == ("XI", 1)
    np.testing.assert_array_equal(
        compiled.observable_flips(["XI"]), [[True], [True], [False]]
    )


def test_restricted_to_by_hand():
    events = [
        PauliChannel(0, (0,), {"X": 0.1}),  # dressed ZI
        PauliChannel(2, (1,), {"Z": 0.2}),  # dressed XZ
        PauliChannel(-1, (0, 1), {"ZZ": 0.3}),  # undressed ZZ
    ]
    compiled = compile_noise(HSMPO(_hand_circuit()), events)

    # IZ: IX anticommutes with it and stays; XI commutes with IZ and IX and
    # drops out. ZI then flips nothing, so its location goes.
    restricted = compiled.restricted_to(["IZ"])
    assert restricted.generators == ["IX"]
    assert restricted.fault_paulis == ["ZZ", "XZ"]
    np.testing.assert_allclose(restricted.location_probs, [0.3, 0.2])
    np.testing.assert_array_equal(restricted.fault_location, [0, 1])
    np.testing.assert_array_equal(restricted.flips, [[True], [True]])

    # XI: neither rotation reaches it, and only ZZ and ZI flip its sign.
    restricted = compiled.restricted_to(["XI"])
    assert restricted.generators == []
    assert restricted.fault_paulis == ["ZZ", "ZI"]
    assert restricted.flips.shape == (2, 0)
    assert compiled.generators == ["XI", "IX"]  # the original is untouched


@pytest.mark.parametrize("make_ansatz", ANSATZE)
def test_light_cone_is_exact(make_ansatz):
    """Coherent noise is deterministic: the light cone must give the exact value."""
    circuit = make_ansatz().circuit
    events = _coherent(circuit, np.random.default_rng(7))
    hsmpo = HSMPO(circuit, tn_engine=QuimbEngine(svd_cutoff=0.0))
    compiled = compile_noise(hsmpo, events)
    for observable in (OBSERVABLE, "IIIIZ", "XIIII"):
        cut = monte_carlo_expectation(compiled, observable, n_samples=0)
        exact = _events_exact(circuit, events, pauli_terms_dict(observable))
        assert cut.mean == pytest.approx(exact, abs=1e-10)


def test_flips_match_prefix_backpropagation():
    """The single tableau pass agrees with dressing every fault through its own prefix."""
    circuit = _kicked_ising().circuit
    hsmpo = HSMPO(circuit)
    events = _depolarizing(circuit, 0.03)
    compiled = compile_noise(hsmpo, events)
    generators = [stim.PauliString(g) for g in compiled.generators]

    n_cliffords = n_magic = 0
    row = 0
    for index, gate in enumerate(circuit.queue):
        if gate.clifford:
            n_cliffords += 1
        else:
            n_magic += 1
        prefix = hsmpo._clifford_subcircuit(hsmpo.clifford_circuit, n_cliffords)
        for q in gate.qubits:
            for label in "XYZ":
                fault = "".join(
                    label if i == q else "I" for i in range(circuit.nqubits)
                )
                dressed, _ = hsmpo.stab_engine.backpropagate(fault, prefix)
                expected = [
                    j >= n_magic and not stim.PauliString(dressed).commutes(g)
                    for j, g in enumerate(generators)
                ]
                assert compiled.fault_paulis[row] == dressed
                np.testing.assert_array_equal(compiled.flips[row], expected)
                row += 1
    assert row == len(compiled.fault_paulis)


def test_noiseless_compilation_matches_dressed_rotations():
    hsmpo = HSMPO(_hardware_efficient().circuit)
    compiled = compile_noise(hsmpo, [])
    generators, angles = zip(*hsmpo._dressed_rotations())
    assert compiled.generators == list(generators)
    np.testing.assert_array_equal(compiled.angles, angles)
    assert compiled.flips.shape == (0, len(generators))


# -- Estimator against exact simulation -----------------------------------------


@pytest.mark.parametrize("make_ansatz", ANSATZE)
def test_zero_noise_reproduces_expectation(make_ansatz):
    hsmpo = HSMPO(make_ansatz())
    circuit = hsmpo.ansatz.circuit
    events = _depolarizing(circuit, 0.0)
    compiled = compile_noise(hsmpo, events)

    result = monte_carlo_expectation(compiled, "ZZIII", n_samples=100, seed=0)
    # Equal up to roundoff: the noise chain applies one rotation at a time (it
    # checkpoints each), the noiseless MPS fuses neighbouring ones into gates.
    assert result.mean == pytest.approx(hsmpo.expectation("ZZIII"), abs=1e-14)
    assert result.stratum_weights == (1.0, 0.0, 0.0)
    assert result.n_patterns == 1

    result = monte_carlo_expectation(compiled, OBSERVABLE, n_samples=100, seed=0)
    assert result.mean == pytest.approx(hsmpo.expectation(OBSERVABLE), abs=1e-14)


@pytest.mark.parametrize("make_ansatz", ANSATZE)
def test_uniform_depolarizing(make_ansatz):
    circuit = make_ansatz().circuit
    events = _depolarizing(circuit, 0.02)
    result = monte_carlo_expectation(
        compile_noise(HSMPO(circuit), events), OBSERVABLE, n_samples=1500, seed=1
    )
    exact = _exact_expectation(circuit, events, OBSERVABLE)
    # The sampled stratum matters, even after folding the observable-only faults.
    assert result.stratum_weights[2] > 0.02
    assert abs(result.mean - exact) <= 4 * result.stderr + 1e-10
    np.testing.assert_allclose(result.fidelities, 1.0, atol=1e-10)


@pytest.mark.parametrize("make_ansatz", ANSATZE)
def test_correlated_two_qubit_channel(make_ansatz):
    circuit = make_ansatz().circuit
    events = _correlated(circuit, np.random.default_rng(2))
    result = monte_carlo_expectation(
        compile_noise(HSMPO(circuit), events), OBSERVABLE, n_samples=1500, seed=3
    )
    exact = _exact_expectation(circuit, events, OBSERVABLE)
    assert abs(result.mean - exact) <= 4 * result.stderr + 1e-10


@pytest.mark.parametrize("make_ansatz", ANSATZE)
def test_coherent_only_is_exact(make_ansatz):
    circuit = make_ansatz().circuit
    events = _coherent(circuit, np.random.default_rng(4))
    hsmpo = HSMPO(circuit)
    # quimb's default SVD cutoff drops the tiny Schmidt values many small
    # rotations leave behind, worth ~1e-7 here; disable it for an exact check.
    hsmpo.set_engines(tn_engine=QuimbEngine(svd_cutoff=0.0))
    result = monte_carlo_expectation(
        compile_noise(hsmpo, events), OBSERVABLE, n_samples=0
    )
    exact = _exact_expectation(circuit, events, OBSERVABLE)
    assert result.stratum_weights == (1.0, 0.0, 0.0)
    assert result.stderr == 0.0
    assert result.mean == pytest.approx(exact, abs=1e-10)
    assert abs(result.mean - hsmpo.expectation(OBSERVABLE)) > 1e-4  # noise matters


@pytest.mark.parametrize("make_ansatz", ANSATZE)
def test_coherent_and_pauli(make_ansatz):
    circuit = make_ansatz().circuit
    rng = np.random.default_rng(5)
    events = _coherent(circuit, rng) + _correlated(circuit, rng)
    result = monte_carlo_expectation(
        compile_noise(HSMPO(circuit), events), OBSERVABLE, n_samples=1500, seed=6
    )
    exact = _exact_expectation(circuit, events, OBSERVABLE)
    assert abs(result.mean - exact) <= 4 * result.stderr + 1e-10


def test_six_qubits_noise_on_initial_state():
    circuit = KickedIsing(nqubits=6, n_steps=2, theta_h=0.6, theta_z=0.2).circuit
    events = [PauliChannel(-1, (q,), {"X": 0.05}) for q in range(6)]
    events += _depolarizing(circuit, 0.01)
    observable = {"ZIIIIZ": 1.0, "IIXXII": 0.5}
    result = monte_carlo_expectation(
        compile_noise(HSMPO(circuit), events), observable, n_samples=1500, seed=7
    )
    exact = _exact_expectation(circuit, events, observable)
    assert abs(result.mean - exact) <= 4 * result.stderr + 1e-10


def test_truncated_strata_bias_is_bounded():
    circuit = _hardware_efficient().circuit
    events = _depolarizing(circuit, 0.02)
    result = monte_carlo_expectation(
        compile_noise(HSMPO(circuit), events), OBSERVABLE, n_samples=0
    )
    exact = _exact_expectation(circuit, events, OBSERVABLE)
    bound = result.stratum_weights[2] * sum(abs(c) for c in OBSERVABLE.values())
    assert result.n_samples == 0
    assert abs(result.mean - exact) <= bound
    assert sum(result.stratum_weights) == pytest.approx(1.0, abs=1e-14)


# -- Validation -----------------------------------------------------------------


def test_invalid_events():
    hsmpo = HSMPO(_hand_circuit())
    with pytest.raises(NotImplementedError, match="Kraus"):
        compile_noise(hsmpo, [NoiseEvent(0)])
    with pytest.raises(ValueError, match="gates 0 to 3"):
        compile_noise(hsmpo, [PauliChannel(4, (0,), {"X": 0.1})])
    with pytest.raises(ValueError):
        compile_noise(hsmpo, [CoherentRotation(0, "ZZZ", 0.1)])
    with pytest.raises(ValueError, match="sum"):
        PauliChannel(0, (0,), {"X": 0.6, "Z": 0.6})
    with pytest.raises(ValueError, match="identity"):
        PauliChannel(0, (0, 1), {"II": 0.1})


# -- Two-qubit Pauli rotations ---------------------------------------------------


def _rzz_circuit():
    circuit = Circuit(3)
    circuit.add(gates.H(0))
    circuit.add(gates.RY(1, theta=0.4))
    circuit.add(gates.RZZ(0, 1, theta=0.7))
    circuit.add(gates.RXX(1, 2, theta=-0.3))
    circuit.add(gates.RYY(0, 2, theta=1.1))
    circuit.add(gates.CNOT(1, 2))
    return circuit


def test_two_qubit_rotations_as_magic_gates():
    circuit = _rzz_circuit()
    state = circuit().state()
    for pauli in ("ZZI", "XIY", "IYX"):
        exact = np.real(state.conj() @ pauli_matrix(pauli) @ state)
        assert HSMPO(circuit).expectation(pauli) == pytest.approx(exact, abs=1e-12)


def test_two_qubit_rotations_replaced_by_cliffords():
    """Replaced RZZ/RXX/RYY land in the Clifford part, which stim must handle."""
    surrogate = HSMPO(_rzz_circuit())
    for seed in range(3):
        np.random.seed(seed)
        expval, partitions = surrogate.expectation_from_partition(
            "ZXY",
            replacement_probability=1.0,
            replacement_method="random",
            return_partitions=True,
        )
        assert not partitions["magic_gates"]
        state = partitions["full_circuit"]().state()
        exact = np.real(state.conj() @ pauli_matrix("ZXY") @ state)
        assert expval == pytest.approx(exact, abs=1e-12)


# -- Documentation examples -----------------------------------------------------


def _docstring_examples():
    """Every ``::`` literal block in the docstrings of mpstab.models.noise."""
    blocks = []
    objects = [
        getattr(mpstab.models.noise, name) for name in mpstab.models.noise.__all__
    ]
    objects += [compile_noise, monte_carlo_expectation, noise_mpo_expectation]
    objects += [HSMPO.noisy_expectation, HSMPO.noisy_gradient]
    objects += [noise_gradient]
    objects += [CompiledNoise.fold_observable_faults]
    objects += [kernels.operator_channel]
    objects += [kernels.operator_trace_product]
    objects += [PauliChannel, CoherentRotation, KrausChannel]
    objects += [anticommutation, pauli_light_cone]
    for obj in objects:
        lines = (inspect.getdoc(obj) or "").splitlines()
        for i, line in enumerate(lines):
            if not line.rstrip().endswith("::"):
                continue
            body = []
            for following in lines[i + 1 :]:
                if following.strip() and not following.startswith(" "):
                    break
                body.append(following)
            blocks.append(
                pytest.param(textwrap.dedent("\n".join(body)), id=obj.__name__)
            )
    return blocks


@pytest.mark.parametrize("code", _docstring_examples())
def test_docstring_examples_run(code):
    exec(compile(code, "<docstring>", "exec"), {})


# -- NoiseModel and HSMPO.noisy_expectation -------------------------------------


def _model_expectation_exact(noise, circuit, observable):
    rho = noise.apply(circuit)().state()
    return sum(
        c * np.real(np.trace(rho @ pauli_matrix(p))) for p, c in observable.items()
    )


@pytest.mark.parametrize("make_ansatz", ANSATZE)
def test_noise_model_matches_densitypauli_matrix(make_ansatz):

    ansatz = make_ansatz()
    noise = NoiseModel()
    noise.add(PauliError({"X": 0.004, "Y": 0.002, "Z": 0.006}))
    noise.add(DepolarizingError(0.01), gates.CZ)
    noise.add(DepolarizingError(0.01), gates.CNOT)
    noise.add(PauliError({"ZZ": 0.005}), (gates.CZ, gates.CNOT))
    noise.add(CoherentError("ZZ", 0.03), (gates.CZ, gates.CNOT))
    noise.add(CoherentError("X", -0.02), gates.RY, qubits=[0, 2])

    value, error = HSMPO(ansatz).noisy_expectation(
        OBSERVABLE,
        noise,
        method=MonteCarloNoiseSampling(n_samples=1500, seed=4),
        return_error=True,
    )
    exact = _model_expectation_exact(noise, ansatz.circuit, OBSERVABLE)
    assert abs(value - exact) <= 4 * error + 1e-10


def test_noise_model_matches_events():

    circuit = _kicked_ising().circuit
    p = 0.01
    noise = NoiseModel().add(PauliError({label: p / 3 for label in "XYZ"}))
    assert noise.events(circuit) == _depolarizing(circuit, p)

    hsmpo = HSMPO(circuit)
    new = hsmpo.noisy_expectation(
        OBSERVABLE, noise, method=MonteCarloNoiseSampling(n_samples=300, seed=1)
    )
    old = monte_carlo_expectation(
        compile_noise(hsmpo, _depolarizing(circuit, p)),
        OBSERVABLE,
        n_samples=300,
        seed=1,
    )
    assert new == pytest.approx(old.mean, abs=1e-12)


def test_noise_model_rules():

    circuit = _hand_circuit()  # H(0), RZ(0), CNOT(0,1), RX(1)
    events = NoiseModel().add(PauliError({"Z": 0.1}), gates.CNOT).events(circuit)
    assert [(e.after_gate, e.qubits) for e in events] == [(2, (0,)), (2, (1,))]

    events = (
        NoiseModel().add(PauliError({"Z": 0.1}), gates.CNOT, qubits=1).events(circuit)
    )
    assert [(e.after_gate, e.qubits) for e in events] == [(2, (1,))]

    # A joint error needs the whole gate inside the qubit filter.
    assert (
        NoiseModel().add(DepolarizingError(0.1), gates.CNOT, qubits=[1]).events(circuit)
        == []
    )
    (event,) = NoiseModel().add(DepolarizingError(0.1), gates.CNOT).events(circuit)
    assert len(event.probs) == 15 and event.probs["XY"] == pytest.approx(0.1 / 16)

    (event,) = NoiseModel().add(CoherentError("XZ", 0.2), gates.CNOT).events(circuit)
    assert (event.after_gate, event.generator, event.angle) == (2, "XZ", 0.2)

    with pytest.raises(ValueError, match="width 2"):
        NoiseModel().add(PauliError({"ZZ": 0.1}), gates.H).events(circuit)
    with pytest.raises(TypeError, match="mpstab error"):
        NoiseModel().add(PauliChannel(0, (0,), {"X": 0.1}))


def test_noise_model_scaled():

    circuit = _hand_circuit()
    noise = (
        NoiseModel().add(PauliError({"X": 0.01})).add(CoherentError("Z", 0.1), gates.RX)
    )
    doubled = noise.scaled(2.0).events(circuit)
    for event, base in zip(doubled, noise.events(circuit)):
        if isinstance(event, PauliChannel):
            assert event.probs["X"] == pytest.approx(2 * base.probs["X"])
        else:
            assert event.angle == pytest.approx(2 * base.angle)
    assert noise.scaled(0.0).events(circuit)[0].probs["X"] == 0.0


def test_noisy_expectation_without_noise():

    hsmpo = HSMPO(_kicked_ising())
    value, error = hsmpo.noisy_expectation(
        OBSERVABLE, NoiseModel(), method=MonteCarloNoiseSampling(), return_error=True
    )
    assert value == pytest.approx(hsmpo.expectation(OBSERVABLE), abs=1e-10)
    assert error == 0.0


def test_readout_matches_bit_flips_before_measurement():

    circuit = _kicked_ising().circuit
    noise = NoiseModel().add(PauliError({"Z": 0.004, "X": 0.002}))
    noise.add(ReadoutError(0.03)).add(ReadoutError(0.05), qubits=[1])
    observable = {"ZZIII": 0.7, "IZIZI": -0.4, "IIIIZ": 0.3}

    # For Z-basis terms, readout bit flips are X flips right before measuring.
    noisy = noise.apply(circuit)
    for q in range(circuit.nqubits):
        noisy.add(gates.PauliNoiseChannel([q], [("X", 0.03)]))
    noisy.add(gates.PauliNoiseChannel([1], [("X", 0.05)]))
    rho = noisy().state()
    exact = sum(
        c * np.real(np.trace(rho @ pauli_matrix(p))) for p, c in observable.items()
    )

    value, error = HSMPO(circuit).noisy_expectation(
        observable,
        noise,
        method=MonteCarloNoiseSampling(n_samples=1500, seed=2),
        return_error=True,
    )
    assert abs(value - exact) <= 4 * error + 1e-10


def test_readout_only_attenuates_terms():

    hsmpo = HSMPO(_hardware_efficient())
    noise = NoiseModel().add(ReadoutError(0.1), qubits=[0, 2])
    np.testing.assert_allclose(noise.readout_attenuation(5), [0.8, 1, 0.8, 1, 1])

    constant, terms = noise.readout_observable(OBSERVABLE, 5)
    assert constant == 0.0
    assert terms == pytest.approx(
        {"ZZIII": 0.7 * 0.8, "IXIXI": -0.4, "IIYZI": 0.3 * 0.8}
    )

    value = hsmpo.noisy_expectation(OBSERVABLE, noise, method=MonteCarloNoiseSampling())
    assert value == pytest.approx(hsmpo.expectation(terms), abs=1e-10)
    assert noise.scaled(0.5).readout_attenuation(5)[0] == pytest.approx(0.9)

    with pytest.raises(ValueError, match="without a gate"):
        NoiseModel().add(ReadoutError(0.1), gates.M)


def test_parallel_patterns_match_serial():
    hsmpo = HSMPO(_kicked_ising(), max_bond_dimension=4)
    noise = NoiseModel().add(PauliError({"X": 0.01, "Z": 0.02}))
    serial = monte_carlo_expectation_from_noise_model(
        hsmpo, OBSERVABLE, noise, n_samples=200, seed=5
    )
    parallel = monte_carlo_expectation_from_noise_model(
        hsmpo, OBSERVABLE, noise, n_samples=200, seed=5, n_workers=3
    )
    assert parallel.mean == pytest.approx(serial.mean, abs=1e-12)
    assert parallel.stderr == pytest.approx(serial.stderr, abs=1e-12)
    np.testing.assert_allclose(parallel.fidelities, serial.fidelities, atol=1e-12)


# -- Kraus channels: amplitude damping, thermal relaxation ----------------------


def _events_exact(circuit, events, observable):
    """``<observable>`` on qibo's density matrix with ``events`` inserted."""
    by_gate = {}
    for event in events:
        by_gate.setdefault(event.after_gate, []).append(event)
    noisy = Circuit(circuit.nqubits, density_matrix=True)
    for event in by_gate.get(-1, ()):
        noisy.add(_qibo_gate(event))
    for index, gate in enumerate(circuit.queue):
        noisy.add(gate)
        for event in by_gate.get(index, ()):
            noisy.add(_qibo_gate(event))
    rho = noisy().state()
    return sum(
        c * np.real(np.trace(rho @ pauli_matrix(p))) for p, c in observable.items()
    )


def _random_kraus(rng, nqubits=2, rank=3):
    """A random channel, from an isometry stacked into Kraus operators."""
    dim = 2**nqubits
    matrix = rng.normal(size=(rank * dim, dim)) + 1j * rng.normal(
        size=(rank * dim, dim)
    )
    isometry, _ = np.linalg.qr(matrix)
    return [isometry[k * dim : (k + 1) * dim] for k in range(rank)]


def test_amplitude_damping_process_matrix():
    gamma = 0.2
    chi = AmplitudeDampingError(gamma)._event(0, (0,), 1).chi
    a, b = (1 + np.sqrt(1 - gamma)) / 2, (1 - np.sqrt(1 - gamma)) / 2
    assert chi[("I", "I")] == pytest.approx(a**2)
    assert chi[("Z", "Z")] == pytest.approx(b**2)
    assert chi[("X", "X")] == pytest.approx(gamma / 4)
    assert chi[("Y", "Y")] == pytest.approx(gamma / 4)
    assert chi[("I", "Z")] == pytest.approx(gamma / 4)
    assert chi[("X", "Y")] == pytest.approx(-1j * gamma / 4)
    for (p, q), value in chi.items():
        assert chi[(q, p)] == pytest.approx(np.conj(value))
    assert sum(chi[(p, p)] for p in "IXYZ").real == pytest.approx(1.0)


@pytest.mark.parametrize("make_ansatz", ANSATZE)
def test_single_kraus_location_is_exact(make_ansatz):
    """One channel leaves nothing to sample: the k <= 1 strata are the answer."""
    circuit = make_ansatz().circuit
    hsmpo = HSMPO(circuit, tn_engine=QuimbEngine(svd_cutoff=0.0))
    observable = dict(OBSERVABLE, IIIII=0.2, IIIIZ=0.5)
    rng = np.random.default_rng(8)
    two_qubit = [i for i, g in enumerate(circuit.queue) if len(g.qubits) == 2]
    events = [
        AmplitudeDampingError(0.3)._event(-1, (2,), 5),
        AmplitudeDampingError(0.3)._event(3, (0,), 5),
        ThermalRelaxationError(1.0, 0.6, 0.4, 0.2)._event(
            len(circuit.queue) - 1, (4,), 5
        ),
        KrausChannel(
            two_qubit[0], circuit.queue[two_qubit[0]].qubits, _random_kraus(rng)
        ),
    ]
    for event in events:
        result = monte_carlo_expectation(compile_noise(hsmpo, [event]), observable)
        assert result.n_samples == 0
        assert result.n_transitions > 0
        exact = _events_exact(circuit, [event], observable)
        assert result.mean == pytest.approx(exact, abs=1e-10)


def test_kraus_light_cone_is_exact():
    circuit = _kicked_ising().circuit
    hsmpo = HSMPO(circuit, tn_engine=QuimbEngine(svd_cutoff=0.0))
    events = _coherent(circuit, np.random.default_rng(9))
    events.append(AmplitudeDampingError(0.2)._event(4, (1,), 5))
    compiled = compile_noise(hsmpo, events)
    for observable in (OBSERVABLE, "IIIIZ", "ZIIII"):
        cut = monte_carlo_expectation(compiled, observable)
        assert cut.mean == pytest.approx(
            _events_exact(circuit, events, pauli_terms_dict(observable)), abs=1e-10
        )


def pauli_terms_dict(observable):
    return {observable: 1.0} if isinstance(observable, str) else observable


@pytest.mark.parametrize("make_ansatz", ANSATZE)
def test_relaxation_matches_density_matrix(make_ansatz):
    ansatz = make_ansatz()
    noise = NoiseModel()
    noise.add(
        ThermalRelaxationError(t1=1.0, t2=0.8, time=0.01, excited_population=0.05)
    )
    noise.add(AmplitudeDampingError(0.02), (gates.CZ, gates.CNOT))
    noise.add(PauliError({"X": 0.002, "Z": 0.004}))
    result = monte_carlo_expectation_from_noise_model(
        HSMPO(ansatz), OBSERVABLE, noise, n_samples=2000, seed=3
    )
    exact = _model_expectation_exact(noise, ansatz.circuit, OBSERVABLE)
    assert result.stratum_weights[2] > 0.05  # the sampled stratum matters
    assert abs(result.mean - exact) <= 4 * result.stderr + 1e-10
    noiseless = HSMPO(ansatz).expectation(OBSERVABLE)
    assert abs(exact - noiseless) > 1e-3  # and the noise matters


def test_bulk_value_does_not_depend_on_the_chain_length():
    # From 64 qubits on the symplectic matrices of the cone search are sparse.
    # A bulk observable two steps deep sees the same local circuit on 20 and
    # on 100 qubits, so its noisy value and derivatives must agree.
    noise = NoiseModel().add(ThermalRelaxationError(t1=100e-6, t2=80e-6, time=200e-9))
    results = []
    for nqubits, left in ((20, 9), (100, 49)):
        ansatz = KickedIsing(
            nqubits=nqubits, n_steps=2, theta_h=0.7, theta_z=0.3, theta_j=-np.pi / 2
        )
        observable = "I" * left + "ZZ" + "I" * (nqubits - left - 2)
        results.append(
            HSMPO(ansatz).noisy_gradient(
                observable=observable, noise=noise, return_value=True
            )
        )
    (short_value, short_gradient), (long_value, long_gradient) = results
    assert long_value == pytest.approx(short_value, abs=1e-10)
    assert abs(long_value - HSMPO(ansatz).expectation(observable)) > 1e-3
    short_derivatives, long_derivatives = (
        sorted(
            abs(value)
            for derivatives in gradient.event_derivatives.values()
            for value in derivatives.values()
        )
        for gradient in (short_gradient, long_gradient)
    )
    assert np.allclose(long_derivatives, short_derivatives, atol=1e-10)


@pytest.mark.parametrize("nqubits", [8, 100])
def test_pauli_set_anticommutation(nqubits):
    # The cone search keeps a set of Pauli strings and asks which new strings
    # anticommute with any of them. From 64 qubits on, _symplectic gives
    # sparse matrices, which the set must take like dense ones.
    def strings(*placed):
        labels = []
        for letters, first in placed:
            label = ["I"] * nqubits
            label[first : first + len(letters)] = letters
            labels.append("".join(label))
        return _symplectic(labels, nqubits)

    probes = strings(("Z", 3), ("X", 3), ("ZZ", 3), ("X", 6))
    assert sparse.issparse(probes[0]) == (nqubits >= 64)
    pauli_set = _PauliSet(nqubits)
    assert pauli_set.anticommutes(*probes).tolist() == [False] * 4
    # The identity is dropped, so the set stays empty.
    pauli_set.add(*_symplectic(["I" * nqubits], nqubits))
    assert pauli_set.size == 0
    pauli_set.add(*strings(("X", 3)))
    assert pauli_set.anticommutes(*probes).tolist() == [True, False, True, False]
    # Enough strings to grow the storage past its first 16 rows.
    pauli_set.add(*strings(*[("Y", 7)] * 20))
    assert pauli_set.size == 21
    assert pauli_set.anticommutes(*probes).tolist() == [True, False, True, False]
    no_strings = (np.zeros((0, nqubits)), np.zeros((0, nqubits)))
    assert pauli_set.anticommutes(*no_strings).shape == (0,)


def test_random_two_qubit_kraus_matches_density_matrix():
    circuit = _hardware_efficient().circuit
    rng = np.random.default_rng(10)
    # A weak random channel: mostly the identity, a little of a random channel.
    noise = NoiseModel()
    weak = [np.sqrt(0.97) * np.eye(4)] + [np.sqrt(0.03) * k for k in _random_kraus(rng)]
    noise.add(KrausError(weak), gates.CZ)
    value, error = HSMPO(circuit).noisy_expectation(
        OBSERVABLE,
        noise,
        method=MonteCarloNoiseSampling(n_samples=2000, seed=4),
        return_error=True,
    )
    exact = _model_expectation_exact(noise, circuit, OBSERVABLE)
    assert abs(value - exact) <= 4 * error + 1e-10


def test_kraus_validation():
    with pytest.raises(ValueError, match="trace preserving"):
        KrausError([np.eye(2), np.eye(2)])
    with pytest.raises(ValueError, match="2\\*\\*k"):
        KrausError([np.eye(3)])
    with pytest.raises(ValueError, match="2 t1"):
        ThermalRelaxationError(t1=1.0, t2=3.0, time=0.1)
    with pytest.raises(NotImplementedError):
        NoiseModel().add(KrausError([np.eye(2)])).scaled(2.0)
    with pytest.raises(ValueError, match="width 2"):
        NoiseModel().add(KrausError([np.eye(4)]), gates.H).events(_hand_circuit())


@pytest.mark.parametrize("nqubits", [1, 2])
def test_depolarizing_from_average_gate_fidelity(nqubits):
    fidelity = 0.97
    error = DepolarizingError.from_average_gate_fidelity(
        fidelity=fidelity, nqubits=nqubits
    )
    assert error.lam == pytest.approx({1: 2 * 0.03, 2: 4 * 0.03 / 3}[nqubits])
    # The average gate fidelity of the qibo channel, from its Choi state:
    # half of a maximally entangled state goes through the noisy identity,
    # and F = (d F_e + 1) / (d + 1) with F_e the overlap with the input.
    circuit = Circuit(2 * nqubits)
    for qubit in range(nqubits):
        circuit.add(gates.H(qubit))
        circuit.add(gates.CNOT(qubit, qubit + nqubits))
    maximally_entangled = np.asarray(circuit.copy()().state())
    circuit.add(gates.I(*range(nqubits)))
    choi = np.asarray(NoiseModel().add(error, gates.I).apply(circuit)().state())
    entanglement_fidelity = np.real(
        maximally_entangled.conj() @ choi @ maximally_entangled
    )
    dimension = 2**nqubits
    assert (dimension * entanglement_fidelity + 1) / (dimension + 1) == pytest.approx(
        fidelity, abs=1e-12
    )
    # The ends of the range: no error, and lam = d^2 / (d^2 - 1), the channel
    # with no weight on the identity.
    assert DepolarizingError.from_average_gate_fidelity(
        fidelity=1.0, nqubits=nqubits
    ).lam == pytest.approx(0.0, abs=1e-15)
    assert DepolarizingError.from_average_gate_fidelity(
        fidelity=1 / (dimension + 1), nqubits=nqubits
    ).lam == pytest.approx(dimension**2 / (dimension**2 - 1))


@pytest.mark.parametrize(
    "fidelity, nqubits, message",
    [
        (0.99, 0, "at least one qubit"),
        (1.01, 1, "outside"),
        (0.3, 1, "outside"),
        (0.19, 2, "outside"),
    ],
)
def test_depolarizing_from_average_gate_fidelity_rejects(fidelity, nqubits, message):
    with pytest.raises(ValueError, match=message):
        DepolarizingError.from_average_gate_fidelity(fidelity=fidelity, nqubits=nqubits)


def _cz_and_rx_circuit():
    circuit = Circuit(2)
    circuit.add(gates.CZ(0, 1))
    circuit.add(gates.RX(1, theta=0.5))
    return circuit


def test_depolarizing_bound_depends_on_the_gate_width():
    circuit = _cz_and_rx_circuit()
    # lam = 1.2 is a channel on one qubit, where lam <= 4/3, but not on two,
    # where lam <= 16/15.
    NoiseModel().add(DepolarizingError(1.2), gates.RX).events(circuit)
    with pytest.raises(ValueError, match=r"lam=1\.2 on 2 qubit\(s\).*16/15"):
        NoiseModel().add(DepolarizingError(1.2), gates.CZ).events(circuit)
    NoiseModel().add(DepolarizingError(16 / 15), gates.CZ).events(circuit)


def test_depolarizing_nqubits_ties_the_error_to_the_gate_width():
    circuit = _cz_and_rx_circuit()
    one_qubit = DepolarizingError.from_average_gate_fidelity(fidelity=0.999, nqubits=1)
    two_qubit = DepolarizingError.from_average_gate_fidelity(fidelity=0.995, nqubits=2)
    assert (one_qubit.nqubits, two_qubit.nqubits) == (1, 2)
    NoiseModel().add(one_qubit, gates.RX).events(circuit)
    with pytest.raises(ValueError, match="nqubits=1 added to a gate on 2 qubit"):
        NoiseModel().add(one_qubit, gates.CZ).events(circuit)
    NoiseModel().add(two_qubit, gates.CZ).events(circuit)
    # Without nqubits the error goes on gates of any width, as before.
    NoiseModel().add(DepolarizingError(0.01), (gates.RX, gates.CZ)).events(circuit)

    with pytest.raises(ValueError, match=r"lam=1\.2 on 2 qubit\(s\).*16/15"):
        DepolarizingError(1.2, nqubits=2)
    with pytest.raises(ValueError, match="at least one qubit"):
        DepolarizingError(0.1, nqubits=0)

    scaled = NoiseModel().add(two_qubit, gates.CZ).scaled(2.0).rules[0].error
    assert scaled == DepolarizingError(2 * two_qubit.lam, nqubits=2)


def test_new_errors_scaled():
    noise = NoiseModel().add(AmplitudeDampingError(0.01))
    noise.add(ThermalRelaxationError(1.0, 1.0, 0.1)).add(ReadoutError(0.01, 0.03))
    noise.add(StatePreparationError(0.02))
    errors = [rule.error for rule in noise.scaled(2.0).rules]
    assert errors[0].gamma == pytest.approx(0.02)
    assert errors[1].time == pytest.approx(0.2)
    assert (errors[2].p0, errors[2].p1) == pytest.approx((0.02, 0.06))
    assert errors[3].p == pytest.approx(0.04)


def test_pauli_transitions_against_statevectors():
    rng = np.random.default_rng(11)
    engine = QuimbEngine(svd_cutoff=0.0)
    hsmpo = HSMPO(_hardware_efficient(), tn_engine=engine)
    states, vectors = [], []
    for _ in range(2):
        mps = hsmpo.initial_mps()
        vector = np.zeros(32, dtype=complex)
        vector[0] = 1
        for _ in range(6):
            generator = "".join(rng.choice(list("IXYZ"), 5))
            angle = rng.uniform(-1, 1)
            engine.pauli_rot(mps, generator, angle, None)
            matrix = pauli_matrix(generator)
            vector = (
                np.cos(angle / 2) * vector - 1j * np.sin(angle / 2) * matrix @ vector
            )
        states.append(mps)
        vectors.append(vector)
    paulis = ["IIIII", "ZXIYZ", "XIIIX"]
    values = engine.pauli_transitions(states[0], states[1], paulis)
    expected = [vectors[0].conj() @ pauli_matrix(p) @ vectors[1] for p in paulis]
    np.testing.assert_allclose(values, expected, atol=1e-12)
    same = engine.pauli_transitions(states[0], states[0], paulis)
    np.testing.assert_allclose(
        same,
        [vectors[0].conj() @ pauli_matrix(p) @ vectors[0] for p in paulis],
        atol=1e-12,
    )


# -- Crosstalk, idle noise and preparation errors --------------------------------


def _layered_circuit():
    """Five qubits on a line, queued layer by layer; qubit 4 never acts."""
    circuit = Circuit(5)
    circuit.add(gates.H(0))  # 0, moment 0
    circuit.add(gates.CNOT(1, 2))  # 1, moment 0
    circuit.add(gates.RX(3, theta=0.3))  # 2, moment 0
    circuit.add(gates.CNOT(0, 1))  # 3, moment 1
    circuit.add(gates.RY(2, theta=0.5))  # 4, moment 1
    circuit.add(gates.CZ(2, 3))  # 5, moment 2
    return circuit


LINE = [(0, 1), (1, 2), (2, 3), (3, 4)]


def test_crosstalk_rule_events():
    circuit = _layered_circuit()
    events = NoiseModel().add_crosstalk(CoherentError("ZZ", 0.1), LINE, gates.CNOT)
    events = events.events(circuit)
    assert [(e.after_gate, e.generator) for e in events] == [
        (1, "ZZIII"),  # CNOT(1,2): spectators 0 (via 1) and 3 (via 2)
        (1, "IIZZI"),
        (3, "IZZII"),  # CNOT(0,1): spectator 2 (via 1)
    ]
    events = NoiseModel().add_crosstalk(PauliError({"Z": 0.1}), LINE, gates.CZ)
    assert [(e.after_gate, e.qubits) for e in events.events(circuit)] == [
        (5, (1,)),
        (5, (4,)),
    ]
    with pytest.raises(ValueError, match="width 3"):
        NoiseModel().add_crosstalk(PauliError({"ZZZ": 0.1}), LINE).events(circuit)


def test_idle_rule_events():
    circuit = _layered_circuit()
    events = NoiseModel().add_idle(PauliError({"Z": 0.1})).events(circuit)
    # Moment 0: 4 idle; moment 1: 3 and 4 idle; moment 2: 0, 1 and 4 idle.
    assert [(e.after_gate, e.qubits) for e in events] == [
        (-1, (4,)),
        (2, (3,)),
        (-1, (4,)),
        (3, (0,)),
        (3, (1,)),
        (-1, (4,)),
    ]
    events = NoiseModel().add_idle(CoherentError("ZZ", 0.1), coupling=LINE)
    assert [(e.after_gate, e.generator) for e in events.events(circuit)] == [
        (2, "IIIZZ"),  # moment 1: after RX(3)
        (3, "ZZIII"),  # moment 2: after CNOT(0,1)
    ]
    with pytest.raises(ValueError, match="coupling"):
        NoiseModel().add_idle(CoherentError("ZZ", 0.1)).events(circuit)


def test_idle_moments_follow_the_queue():
    """A gate never starts before the one queued ahead of it, so moments never go back."""
    circuit = Circuit(3)
    for _ in range(3):
        circuit.add(gates.H(2))  # 0-2: moments 0-2
    circuit.add(gates.H(0))  # 3: moment 2, not 0
    circuit.add(gates.CNOT(0, 2))  # 4: moment 3
    circuit.add(gates.H(1))  # 5: moment 3
    noise = NoiseModel().add_idle(PauliError({"ZZ": 0.1}), coupling=[(0, 1)])
    # Qubits 0 and 1 are both idle in moments 0 and 1, before any gate.
    assert [(e.after_gate, e.qubits) for e in noise.events(circuit)] == [
        (-1, (0, 1)),
        (-1, (0, 1)),
    ]
    events = NoiseModel().add_idle(PauliError({"Z": 0.1}), qubits=[1]).events(circuit)
    assert [e.after_gate for e in events] == [-1, -1, -1]


@pytest.mark.parametrize("make_ansatz", ANSATZE)
def test_crosstalk_and_idle_match_density_matrix(make_ansatz):
    ansatz = make_ansatz()
    line = [(q, q + 1) for q in range(4)]
    noise = NoiseModel()
    noise.add_crosstalk(CoherentError("ZZ", 0.04), line, (gates.CZ, gates.CNOT))
    noise.add_crosstalk(PauliError({"Z": 0.01}), line)
    noise.add_idle(CoherentError("ZZ", 0.03), coupling=line)
    noise.add_idle(AmplitudeDampingError(0.01))
    noise.add(StatePreparationError(0.01))
    hsmpo = HSMPO(ansatz, tn_engine=QuimbEngine(svd_cutoff=0.0))
    value, error = hsmpo.noisy_expectation(
        OBSERVABLE,
        noise,
        method=MonteCarloNoiseSampling(n_samples=2000, seed=5),
        return_error=True,
    )
    exact = _model_expectation_exact(noise, ansatz.circuit, OBSERVABLE)
    assert abs(value - exact) <= 4 * error + 1e-10


def test_coherent_twirled():
    twirled = CoherentError("ZZ", 0.2).twirled()
    assert twirled.probs == {"ZZ": pytest.approx(np.sin(0.1) ** 2)}


def test_preparation_error_events():
    circuit = _hand_circuit()
    events = NoiseModel().add(StatePreparationError(0.1), qubits=[1]).events(circuit)
    assert events == [PauliChannel(-1, (1,), {"X": 0.1})]
    with pytest.raises(ValueError, match="without a gate"):
        NoiseModel().add(StatePreparationError(0.1), gates.H)


# -- Asymmetric readout -----------------------------------------------------------


def _readout_exact(rho, observable, confusion):
    """
    ``<observable>`` read out with per-qubit confusion matrices
    ``confusion[q][reported, true]``, each term measured in its own eigenbasis.
    """
    n = len(confusion)
    total = 0.0
    for pauli, coefficient in observable.items():
        rotation = np.array([[1.0]])
        for p in pauli:
            basis = {
                "X": np.array([[1, 1], [1, -1]]) / np.sqrt(2),
                "Y": np.array([[1, -1j], [1, 1j]]) / np.sqrt(2),
            }.get(p, np.eye(2))
            rotation = np.kron(rotation, basis)
        probs = np.real(np.diag(rotation @ rho @ rotation.conj().T))
        probs = probs.reshape([2] * n)
        for q in range(n):
            probs = np.moveaxis(np.tensordot(confusion[q], probs, axes=(1, q)), 0, q)
        signs = np.ones([2] * n)
        for q, p in enumerate(pauli):
            if p != "I":
                shape = [1] * n
                shape[q] = 2
                signs = signs * np.array([1, -1]).reshape(shape)
        total += coefficient * float(np.sum(probs * signs))
    return total


def test_asymmetric_readout_matches_confusion_matrices():
    circuit = _kicked_ising().circuit
    noise = NoiseModel().add(PauliError({"Z": 0.004, "X": 0.002}))
    noise.add(ReadoutError(0.01, 0.04)).add(ReadoutError(0.02, 0.0), qubits=[1])
    observable = {"ZZIII": 0.7, "IXIXI": -0.4, "IIYZZ": 0.3, "IIIII": 0.1}

    confusion = []
    for q in range(5):
        matrix = np.eye(2)
        errors = [(0.01, 0.04)] + ([(0.02, 0.0)] if q == 1 else [])
        for p0, p1 in errors:
            matrix = np.array([[1 - p0, p1], [p0, 1 - p1]]) @ matrix
        confusion.append(matrix)
    exact = _readout_exact(noise.apply(circuit)().state(), observable, confusion)

    constant, terms = noise.readout_observable(observable, 5)
    rho = noise.apply(circuit)().state()
    folded = constant + sum(
        c * np.real(np.trace(rho @ pauli_matrix(p))) for p, c in terms.items()
    )
    assert folded == pytest.approx(exact, abs=1e-12)

    value, error = HSMPO(circuit).noisy_expectation(
        observable,
        noise,
        method=MonteCarloNoiseSampling(n_samples=1500, seed=6),
        return_error=True,
    )
    assert abs(value - exact) <= 4 * error + 1e-10


def test_causal_cone_drops_unreachable_kraus_locations():
    """Damping that cannot reach the observable is the identity, by trace preservation."""
    circuit = Circuit(4)
    circuit.add(gates.RY(0, theta=0.4))
    circuit.add(gates.CNOT(0, 1))
    circuit.add(gates.RX(1, theta=0.3))
    circuit.add(gates.RY(3, theta=0.7))
    circuit.add(gates.CNOT(2, 3))
    circuit.add(gates.RZ(2, theta=0.2))
    hsmpo = HSMPO(circuit, tn_engine=QuimbEngine(svd_cutoff=0.0))
    noise = NoiseModel().add(AmplitudeDampingError(0.1))
    compiled = compile_noise(hsmpo, noise.events(circuit))

    # Qubits 2 and 3 never meet 0 and 1: all of their damping drops out.
    restricted = compiled.restricted_to([compiled.dress_observable("ZZII")[0]])
    assert set(restricted.location_position) <= set(
        range(len(restricted.generators) + 1)
    )
    for pauli in restricted.coherence_ket + restricted.coherence_bra:
        assert pauli[2:] == "II"
    assert len(restricted.coherence_weights) < len(compiled.coherence_weights)

    # Damping after the last gate on qubits 2, 3 only: exactly noiseless for ZZII.
    late = NoiseModel().add(AmplitudeDampingError(0.3), gates.CNOT, qubits=[2, 3])
    result = monte_carlo_expectation_from_noise_model(hsmpo, "ZZII", late)
    assert result.n_transitions == 0
    assert result.mean == pytest.approx(hsmpo.expectation("ZZII"), abs=1e-12)

    value, error = hsmpo.noisy_expectation(
        "ZZII",
        noise,
        method=MonteCarloNoiseSampling(n_samples=3000, seed=12),
        return_error=True,
    )
    exact = _model_expectation_exact(noise, circuit, {"ZZII": 1.0})
    assert abs(value - exact) <= 4 * error + 1e-10


# -- Folding observable-only faults -----------------------------------------------


def _noise_models():
    """One noise model per kind of channel, each strong enough to matter."""
    line = [(q, q + 1) for q in range(4)]
    two_qubit = (gates.CZ, gates.CNOT)
    return {
        "pauli": NoiseModel().add(PauliError({"X": 0.004, "Y": 0.002, "Z": 0.008})),
        "depolarizing": NoiseModel().add(DepolarizingError(0.01)),
        "correlated": NoiseModel()
        .add(PauliError({"Z": 0.005}))
        .add(PauliError({"ZZ": 0.01, "XX": 0.003}), two_qubit),
        "crosstalk": NoiseModel()
        .add(PauliError({"Z": 0.004}))
        .add_crosstalk(PauliError({"ZZ": 0.01}), line, two_qubit)
        .add_crosstalk(CoherentError("ZZ", 0.04), line, two_qubit),
        "idle": NoiseModel()
        .add(DepolarizingError(0.005))
        .add_idle(PauliError({"Z": 0.01}))
        .add_idle(CoherentError("ZZ", 0.03), coupling=line),
        "amplitude_damping": NoiseModel()
        .add(PauliError({"X": 0.003, "Z": 0.005}))
        .add_idle(AmplitudeDampingError(0.01))
        .add(AmplitudeDampingError(0.02), two_qubit),
        "thermal_relaxation": NoiseModel()
        .add(PauliError({"Z": 0.004}))
        .add(
            ThermalRelaxationError(t1=1.0, t2=0.8, time=0.01, excited_population=0.05)
        ),
    }


def test_fold_observable_faults_by_hand():
    circuit = Circuit(2)
    circuit.add(gates.RY(0, theta=0.4))
    circuit.add(gates.CNOT(0, 1))
    events = [
        # After the last gate: it can only flip the observable's signs.
        PauliChannel(1, (0, 1), {"XI": 0.1, "ZZ": 0.05}),
        # Before the RY: both faults anticommute with its generator.
        PauliChannel(-1, (0,), {"X": 0.02, "Z": 0.03}),
    ]
    compiled = compile_noise(HSMPO(circuit), events)
    dressed = [pauli for pauli, _ in compiled.dress_observables(["ZI", "IZ", "XX"])]
    folded, factors = compiled.fold_observable_faults(dressed)

    # The initial-state location flips the RY and stays; the last one folds.
    assert list(folded.fault_probs) == [0.02, 0.03]
    flips = anticommutation(compiled.fault_paulis[2:], dressed, 2)
    expected = 1 - 2 * (np.array([0.1, 0.05]) @ flips)
    assert factors == pytest.approx(expected)


def test_folding_after_the_last_rotation_is_exact():
    """Noise after the last magic gate folds away whole: nothing left to sample."""
    circuit = _hardware_efficient().circuit
    n_gates = len(circuit.queue)
    for q in range(5):
        circuit.add(gates.H(q))
    for q in range(4):
        circuit.add(gates.CNOT(q, q + 1))
    rng = np.random.default_rng(13)
    events = _correlated(circuit, rng)
    events = [e for e in events if e.after_gate >= n_gates]
    events += _depolarizing(circuit, 0.02)[-8:]
    hsmpo = HSMPO(circuit, tn_engine=QuimbEngine(svd_cutoff=0.0))
    compiled = compile_noise(hsmpo, events)

    result = monte_carlo_expectation(compiled, OBSERVABLE)
    assert result.stratum_weights == pytest.approx((1.0, 0.0, 0.0))
    assert result.n_samples == 0
    exact = _events_exact(circuit, events, OBSERVABLE)
    assert result.mean == pytest.approx(exact, abs=1e-10)
    assert (
        _stratum_weights(compiled).stratum_weights[2] > 0
    )  # there was something to sample


@pytest.mark.parametrize("ordering", ["fault_first", "damping_first"])
def test_folding_respects_later_coherences(ordering):
    """
    A bit flip anticommutes with the damping's ``(I, Z)`` coherence: before
    the damping it must stay, after it it folds.
    """
    circuit = Circuit(1)
    circuit.add(gates.RY(0, theta=0.9))
    flip = PauliChannel(0, (0,), {"X": 0.1})
    damping = AmplitudeDampingError(0.3)._event(0, (0,), 1)
    events = [flip, damping] if ordering == "fault_first" else [damping, flip]
    hsmpo = HSMPO(circuit, tn_engine=QuimbEngine(svd_cutoff=0.0))
    compiled = compile_noise(hsmpo, events)
    folded, _ = compiled.fold_observable_faults(["Z"])
    assert len(folded.location_probs) == (2 if ordering == "fault_first" else 1)

    exact = _events_exact(circuit, events, {"Z": 1.0})
    result = monte_carlo_expectation(compiled, "Z", n_samples=4000, seed=14)
    if ordering == "damping_first":
        assert result.n_samples == 0
        assert result.mean == pytest.approx(exact, abs=1e-10)
    else:
        assert abs(result.mean - exact) <= 4 * result.stderr + 1e-10


@pytest.mark.parametrize("kind", list(_noise_models()))
def test_folding_matches_density_matrix(kind):
    ansatz = _kicked_ising()
    noise = _noise_models()[kind]
    hsmpo = HSMPO(ansatz, tn_engine=QuimbEngine(svd_cutoff=0.0))
    exact = _model_expectation_exact(noise, ansatz.circuit, OBSERVABLE)
    value, error = hsmpo.noisy_expectation(
        OBSERVABLE,
        noise,
        method=MonteCarloNoiseSampling(n_samples=2000, seed=15),
        return_error=True,
    )
    assert abs(value - exact) <= 4 * error + 1e-10


# -- Exact strata ------------------------------------------------------------------


@pytest.mark.parametrize("make_ansatz", ANSATZE)
def test_single_kraus_location_is_exact(make_ansatz):
    """With one location there is nothing to sample: the estimate is exact."""
    circuit = make_ansatz().circuit
    hsmpo = HSMPO(circuit, tn_engine=QuimbEngine(svd_cutoff=0.0))
    observable = dict(OBSERVABLE, IIIII=0.2, IIIIZ=0.5)
    rng = np.random.default_rng(17)
    two_qubit = [i for i, g in enumerate(circuit.queue) if len(g.qubits) == 2]
    events = [
        AmplitudeDampingError(0.3)._event(-1, (2,), 5),
        ThermalRelaxationError(1.0, 0.6, 0.4, 0.2)._event(3, (4,), 5),
        KrausChannel(
            two_qubit[0], circuit.queue[two_qubit[0]].qubits, _random_kraus(rng)
        ),
        PauliChannel(two_qubit[-1], (0, 1), {"ZZ": 0.1, "XY": 0.05}),
    ]
    for event in events:
        compiled = compile_noise(hsmpo, [event])
        result = monte_carlo_expectation(compiled, observable)
        exact = _events_exact(circuit, [event], observable)
        assert result.mean == pytest.approx(exact, abs=1e-10)


def test_fold_and_coherent_errors_match_density_matrix():
    ansatz = _hardware_efficient()
    events = _coherent(ansatz.circuit, np.random.default_rng(18))
    events += _correlated(ansatz.circuit, np.random.default_rng(19))
    hsmpo = HSMPO(ansatz, tn_engine=QuimbEngine(svd_cutoff=0.0))
    compiled = compile_noise(hsmpo, events)
    result = monte_carlo_expectation(compiled, OBSERVABLE, n_samples=1500, seed=20)
    exact = _exact_expectation(ansatz.circuit, events, OBSERVABLE)
    assert abs(result.mean - exact) <= 4 * result.stderr + 1e-10


# -- Control variates and sample allocation for k >= 2 ----------------------------


def _small_kraus_compiled():
    """Four locations on two qubits, Pauli and Kraus, small enough to enumerate."""
    circuit = Circuit(2)
    circuit.add(gates.RY(0, theta=0.7))
    circuit.add(gates.CNOT(0, 1))
    circuit.add(gates.RX(1, theta=0.4))
    events = [
        PauliChannel(0, (0,), {"X": 0.05, "Z": 0.02}),
        AmplitudeDampingError(0.2)._event(1, (1,), 2),
        PauliChannel(1, (0, 1), {"ZZ": 0.04}),
        ThermalRelaxationError(1.0, 0.7, 0.3, 0.1)._event(2, (0,), 2),
    ]
    hsmpo = HSMPO(circuit, tn_engine=QuimbEngine(svd_cutoff=0.0))
    return circuit, events, compile_noise(hsmpo, events)


def test_control_variate_sums_match_enumeration():
    """The closed-form stratum sums, against every configuration with k >= 2."""
    _, _, compiled = _small_kraus_compiled()
    rng = np.random.default_rng(22)
    v0 = 0.37
    fault_values = rng.normal(size=len(compiled.fault_probs))
    coherence_values = rng.normal(size=len(compiled.coherence_weights)) * (1 + 1j)
    null = 1.0 - compiled.location_probs
    total = 1.0
    models = _ControlVariates(compiled, null, v0, fault_values, coherence_values, total)

    # Each location: nothing, one of its faults, or a coherence either way.
    options = []
    for l in range(len(null)):
        choices = [(None, null[l])]
        choices += [
            ((f, False), compiled.fault_probs[f])
            for f in np.flatnonzero(compiled.fault_location == l)
        ]
        for c in np.flatnonzero(compiled.coherence_location == l):
            w = compiled.coherence_weights[c]
            choices += [((-1 - c, False), w), ((-1 - c, True), np.conj(w))]
        options.append(choices)
    expected = np.zeros(2, dtype=complex)
    for config in itertools.product(*options):
        acting = [action for action, _ in config if action is not None]
        if len(acting) < 2:
            continue
        weight = np.prod([w for _, w in config])
        if all(i >= 0 for i, _ in acting):
            expected[0] += weight * (v0 + sum(fault_values[i] - v0 for i, _ in acting))
        ratio = 1.0
        for i, swapped in acting:
            r = fault_values[i] / v0 if i >= 0 else coherence_values[-1 - i] / v0
            ratio *= np.conj(r) if swapped else r
        expected[1] += weight * v0 * ratio
    np.testing.assert_allclose(models.expected_control_means, expected.real, atol=1e-14)
    assert np.abs(expected.imag).max() < 1e-14


@pytest.mark.parametrize("kind", list(_noise_models()))
def test_control_variates_match_density_matrix(kind):
    ansatz = _kicked_ising()
    noise = _noise_models()[kind]
    hsmpo = HSMPO(ansatz, tn_engine=QuimbEngine(svd_cutoff=0.0))
    exact = _model_expectation_exact(noise, ansatz.circuit, OBSERVABLE)
    result = monte_carlo_expectation_from_noise_model(
        hsmpo, OBSERVABLE, noise, n_samples=2000, seed=23
    )
    assert abs(result.mean - exact) <= 4 * result.stderr + 1e-10
    # The residuals vary less than the samples themselves.
    assert result.variance_reduction > 1.0


def test_target_stderr_draws_what_it_needs():
    ansatz = _kicked_ising()
    noise = NoiseModel().add(DepolarizingError(0.01))
    hsmpo = HSMPO(ansatz, tn_engine=QuimbEngine(svd_cutoff=0.0))
    exact = _model_expectation_exact(noise, ansatz.circuit, OBSERVABLE)
    options = dict(n_samples=3000, seed=24)

    loose = monte_carlo_expectation_from_noise_model(
        hsmpo, OBSERVABLE, noise, target_stderr=1.0, **options
    )
    assert loose.n_samples == PILOT_SAMPLES
    tight = monte_carlo_expectation_from_noise_model(
        hsmpo, OBSERVABLE, noise, target_stderr=1e-9, **options
    )
    assert tight.n_samples == 3000
    middle = monte_carlo_expectation_from_noise_model(
        hsmpo, OBSERVABLE, noise, target_stderr=5e-4, **options
    )
    assert PILOT_SAMPLES < middle.n_samples < 3000
    assert middle.stderr == pytest.approx(5e-4, rel=0.5)
    for result in (loose, tight, middle):
        assert abs(result.mean - exact) <= 4 * result.stderr + 1e-10

    # Kraus noise: the extra batch has transitions too.
    _, _, compiled = _small_kraus_compiled()
    result = monte_carlo_expectation(
        compiled, "ZZ", n_samples=2000, seed=25, target_stderr=2e-3
    )
    assert result.n_samples > PILOT_SAMPLES


# -- Deterministic noisy Heisenberg MPO ---------------------------------------------


@pytest.mark.parametrize("make_ansatz", ANSATZE)
@pytest.mark.parametrize("kind", list(_noise_models()))
def test_noise_mpo_matches_density_matrix(make_ansatz, kind):
    ansatz = make_ansatz()
    noise = _noise_models()[kind]
    hsmpo = HSMPO(ansatz, tn_engine=QuimbEngine(svd_cutoff=0.0))
    result = noise_mpo_expectation(
        compile_noise(hsmpo, noise.events(ansatz.circuit)), OBSERVABLE
    )
    exact = _model_expectation_exact(noise, ansatz.circuit, OBSERVABLE)
    assert result.mean == pytest.approx(exact, abs=1e-8)
    assert result.stderr == 0 and result.n_samples == 0
    assert result.operator_fidelity == pytest.approx(1.0, abs=1e-10)


def test_noise_mpo_matches_sampling():
    """Where sampling is exact (one location), the two agree to rounding."""
    _, events, compiled = _small_kraus_compiled()
    for event in events:
        single = compile_noise(compiled.hsmpo, [event])
        sampled = monte_carlo_expectation(single, {"ZZ": 0.6, "XI": 0.3, "II": 0.1})
        mpo = noise_mpo_expectation(single, {"ZZ": 0.6, "XI": 0.3, "II": 0.1})
        assert mpo.mean == pytest.approx(sampled.mean, abs=1e-12)
    ansatz = _hardware_efficient()
    events = _correlated(ansatz.circuit, np.random.default_rng(26))
    events += _coherent(ansatz.circuit, np.random.default_rng(27))
    hsmpo = HSMPO(ansatz, tn_engine=QuimbEngine(svd_cutoff=0.0))
    compiled = compile_noise(hsmpo, events)
    sampled = monte_carlo_expectation(compiled, OBSERVABLE, n_samples=4000, seed=28)
    mpo = noise_mpo_expectation(compiled, OBSERVABLE)
    assert abs(mpo.mean - sampled.mean) <= 4 * sampled.stderr + 1e-10
    exact = _exact_expectation(ansatz.circuit, events, OBSERVABLE)
    assert mpo.mean == pytest.approx(exact, abs=1e-8)


@pytest.mark.parametrize("ordering", ["fault_first", "damping_first"])
def test_noise_mpo_keeps_the_order_at_one_position(ordering):
    """Two channels after the same gate do not commute; their order is kept."""
    circuit = Circuit(1)
    circuit.add(gates.RY(0, theta=0.9))
    flip = PauliChannel(0, (0,), {"X": 0.1})
    damping = AmplitudeDampingError(0.3)._event(0, (0,), 1)
    events = [flip, damping] if ordering == "fault_first" else [damping, flip]
    hsmpo = HSMPO(circuit, tn_engine=QuimbEngine(svd_cutoff=0.0))
    for observable in ("Z", "X", {"Z": 0.5, "Y": 0.4, "I": 0.1}):
        result = noise_mpo_expectation(compile_noise(hsmpo, events), observable)
        terms = {observable: 1.0} if isinstance(observable, str) else observable
        assert result.mean == pytest.approx(
            _events_exact(circuit, events, terms), abs=1e-12
        )


def test_noise_mpo_light_cone_and_bond_cap():
    ansatz = KickedIsing(nqubits=6, n_steps=3, theta_h=0.8, theta_z=0.3, theta_j=0.4)
    hsmpo = HSMPO(ansatz, tn_engine=QuimbEngine(svd_cutoff=0.0))
    noise = (
        NoiseModel().add(DepolarizingError(0.005)).add_idle(AmplitudeDampingError(0.01))
    )
    compiled = compile_noise(hsmpo, noise.events(ansatz.circuit))
    observable = {"I" * q + "Z" + "I" * (5 - q): 1 / 6 for q in range(6)}
    cut = noise_mpo_expectation(compiled, observable)
    # Even at cutoff 0 it stands ~1e-9 from the exact density matrix
    # (linalg.base._numerical_rank).
    exact = _model_expectation_exact(noise, ansatz.circuit, observable)
    assert cut.mean == pytest.approx(exact, abs=1e-8)

    capped_hsmpo = HSMPO(
        ansatz, max_bond_dimension=4, tn_engine=QuimbEngine(svd_cutoff=0.0)
    )
    capped = noise_mpo_expectation(
        compile_noise(capped_hsmpo, noise.events(ansatz.circuit)), observable
    )
    assert capped.operator_bond <= 4 < cut.operator_bond
    assert capped.operator_fidelity < 1.0
    assert abs(capped.mean - cut.mean) < 0.05
    with pytest.raises(TypeError, match="method"):
        hsmpo.noisy_expectation(observable, noise, method="mpo")


@pytest.mark.parametrize("split", [0.0, 0.5])
@pytest.mark.parametrize("theta_j", [-0.5 * np.pi, 0.4])
def test_mpo_truncation_error_bounds_the_error(split, theta_j):
    """The truncation estimate is never below the error the bond cap leaves."""
    ansatz = KickedIsing(
        nqubits=6, n_steps=6, theta_h=0.8, theta_z=0.3, theta_j=theta_j
    )
    noise = (
        NoiseModel()
        .add(DepolarizingError(1e-3), gates.CNOT)
        .add(AmplitudeDampingError(1e-3), gates.CNOT)
    )
    observable = {"IIZZII": 0.7, "XIIIII": -0.3}
    exact = _model_expectation_exact(noise, ansatz.circuit, observable)
    for bond in (2, 4, 8, None):
        value, error = HSMPO(ansatz, max_bond_dimension=bond).noisy_expectation(
            observable, noise, method=NoiseMPO(split=split), return_error=True
        )
        assert abs(value - exact) <= error


# -- Forward density matrix, meeting in the middle, removals ------------------------


@pytest.mark.parametrize("kind", list(_noise_models()))
def test_split_passes_match_density_matrix(kind):
    ansatz = _kicked_ising()
    noise = _noise_models()[kind]
    hsmpo = HSMPO(ansatz, tn_engine=QuimbEngine(svd_cutoff=0.0))
    exact = _model_expectation_exact(noise, ansatz.circuit, OBSERVABLE)
    for split in (0.3, 0.5, 1.0):
        value = hsmpo.noisy_expectation(OBSERVABLE, noise, method=NoiseMPO(split=split))
        # Even at cutoff 0 the backends drop singular values below roundoff,
        # s / s_max ~ 1e-7 (linalg.base._numerical_rank): harmless for an
        # operator, but a nearly pure density matrix keeps real weight there.
        assert value == pytest.approx(exact, abs=1e-7)


def _shifted(circuit, gate, shift):
    """A copy of ``circuit`` with the angle of its ``gate``-th gate shifted."""
    shifted = circuit.copy(deep=True)
    shifted.queue[gate].parameters = (shifted.queue[gate].parameters[0] + shift,)
    return shifted


def _mpo_value(circuit, events, observable):
    hsmpo = HSMPO(circuit, tn_engine=QuimbEngine(svd_cutoff=0.0))
    return noise_mpo_expectation(compile_noise(hsmpo, events), observable).mean


@pytest.mark.parametrize("kind", ["depolarizing", "amplitude_damping", "crosstalk"])
def test_noise_gradient_removals_are_exact(kind):
    ansatz = _kicked_ising()
    circuit = ansatz.circuit
    events = _noise_models()[kind].events(circuit)
    hsmpo = HSMPO(ansatz, tn_engine=QuimbEngine(svd_cutoff=0.0))
    (gradient,) = noise_gradient(compile_noise(hsmpo, events), [OBSERVABLE])
    assert gradient.mean == pytest.approx(
        _model_expectation_exact(_noise_models()[kind], circuit, OBSERVABLE), abs=1e-8
    )
    rng = np.random.default_rng(29)
    for e in rng.choice(sorted(gradient.removal_changes), 5, replace=False):
        without = _mpo_value(circuit, events[:e] + events[e + 1 :], OBSERVABLE)
        # Non-unital noise goes through the forward density matrix, ~5e-9
        # from exact (the mean above): the removals inherit it.
        assert gradient.removal_changes[e] == pytest.approx(
            without - gradient.mean, abs=1e-8
        )
    # Events outside the light cone do not move the value at all.
    outside = sorted(set(range(len(events))) - set(gradient.removal_changes))[:3]
    for e in outside:
        without = _mpo_value(circuit, events[:e] + events[e + 1 :], OBSERVABLE)
        assert without == pytest.approx(gradient.mean, abs=1e-9)


def test_noise_gradient_matches_parameter_shift():
    """The noise does not depend on the angles: the shift rule is exact."""
    ansatz = _kicked_ising()
    circuit = ansatz.circuit
    noise = _noise_models()["crosstalk"].add_idle(AmplitudeDampingError(0.02))
    events = noise.events(circuit)
    hsmpo = HSMPO(ansatz, tn_engine=QuimbEngine(svd_cutoff=0.0))
    (gradient,) = noise_gradient(compile_noise(hsmpo, events), [OBSERVABLE])
    for source in sorted(gradient.gate_derivatives)[:4]:
        plus = _mpo_value(_shifted(circuit, source, np.pi / 2), events, OBSERVABLE)
        minus = _mpo_value(_shifted(circuit, source, -np.pi / 2), events, OBSERVABLE)
        assert gradient.gate_derivatives[source] == pytest.approx(
            (plus - minus) / 2, abs=1e-9
        )
    coherent = [
        e
        for e in sorted(gradient.event_derivatives)
        if isinstance(events[e], CoherentRotation)
    ][:3]
    assert len(gradient.gate_derivatives) >= 4 and len(coherent) == 3
    for e in coherent:
        plus, minus = (
            _mpo_value(
                circuit,
                events[:e]
                + [replace(events[e], angle=events[e].angle + shift)]
                + events[e + 1 :],
                OBSERVABLE,
            )
            for shift in (np.pi / 2, -np.pi / 2)
        )
        assert gradient.event_derivatives[e] == pytest.approx(
            (plus - minus) / 2, abs=1e-9
        )
        without = _mpo_value(circuit, events[:e] + events[e + 1 :], OBSERVABLE)
        assert gradient.removal_changes[e] == pytest.approx(
            without - gradient.mean, abs=1e-9
        )


def test_hsmpo_noisy_gradient_with_readout():
    ansatz = _hardware_efficient()
    noise = NoiseModel().add(DepolarizingError(0.01)).add(ReadoutError(0.02, 0.05))
    hsmpo = HSMPO(ansatz, tn_engine=QuimbEngine(svd_cutoff=0.0))
    value_from_gradient, gradient = hsmpo.noisy_gradient(
        OBSERVABLE, noise, return_term_values=True, return_value=True
    )
    value = hsmpo.noisy_expectation(OBSERVABLE, noise)
    assert value_from_gradient == pytest.approx(value, abs=1e-12)
    assert gradient.mean == value_from_gradient
    events = noise.events(ansatz.circuit)
    assert all(0 <= e < len(events) for e in gradient.removal_changes)
    # Each term's value carries its readout error.
    assert set(gradient.term_values) == set(OBSERVABLE)
    for pauli in OBSERVABLE:
        alone = hsmpo.noisy_expectation(pauli, noise)
        assert gradient.term_values[pauli] == pytest.approx(alone, abs=1e-7)


def test_doubled_bond_error_estimate():
    ansatz = KickedIsing(nqubits=6, n_steps=4, theta_h=0.8, theta_z=0.3, theta_j=0.4)
    noise = (
        NoiseModel()
        .add(CoherentError("ZZ", 0.03), gates.CNOT)
        .add(DepolarizingError(0.01), gates.CNOT)
        .add(ThermalRelaxationError(t1=1.0, t2=0.8, time=0.01))
    )
    observables = ["ZZIIII", "IIXXII", "IIIZZI", "XIIIIX"]
    rho = noise.apply(ansatz.circuit)().state()
    exact = np.array(
        [np.real(np.trace(rho @ pauli_matrix(pauli))) for pauli in observables]
    )
    bond = 4
    hsmpo = HSMPO(ansatz, max_bond_dimension=bond)
    values, norm_errors = hsmpo.noisy_expectation(
        observable=observables, noise=noise, return_error=True
    )
    same_values, doubled_errors = hsmpo.noisy_expectation(
        observable=observables,
        noise=noise,
        method=NoiseMPO(error_estimate="doubled_bond"),
        return_error=True,
    )
    # The value stays the one at the cap; the error is the change at twice it.
    assert np.array_equal(same_values, values)
    values_at_twice = HSMPO(ansatz, max_bond_dimension=2 * bond).noisy_expectation(
        observable=observables, noise=noise
    )
    assert doubled_errors == pytest.approx(np.abs(values - values_at_twice), abs=1e-12)
    # Here the truncation matters, and the doubled bond sees about the true
    # error while the norm estimate is far above it.
    true_errors = np.abs(values - exact)
    assert np.all(true_errors > 1e-5)
    assert np.all(doubled_errors > true_errors / 3)
    assert np.all(doubled_errors < 3 * true_errors)
    assert np.all(norm_errors > doubled_errors)

    with pytest.raises(ValueError, match="does not set"):
        HSMPO(ansatz).noisy_expectation(
            observable="ZZIIII",
            noise=noise,
            method=NoiseMPO(error_estimate="doubled_bond"),
        )
    with pytest.raises(ValueError, match="use 'norm' or 'doubled_bond'"):
        hsmpo.noisy_expectation(
            observable="ZZIIII", noise=noise, method=NoiseMPO(error_estimate="bond")
        )


@pytest.mark.parametrize("split", [0.0, 0.5, 1.0])
def test_hsmpo_noisy_expectation_of_several_observables(split):
    ansatz = _kicked_ising()
    noise = (
        NoiseModel()
        .add(CoherentError("ZZ", 0.03), gates.CNOT)
        .add(DepolarizingError(0.01), gates.CNOT)
        .add(ThermalRelaxationError(t1=1.0, t2=0.8, time=0.01))
        .add(ReadoutError(0.02, 0.05))
    )
    hsmpo = HSMPO(ansatz, tn_engine=QuimbEngine(svd_cutoff=0.0))
    observables = ["ZZIII", "IXIXI", "IIYZI", "XIIII", "IIIXX", "IIIXZ"]
    # Even at svd_cutoff=0 the MPO passes drop singular values below about
    # sqrt(n * eps) of the largest, which their Gram-matrix splits cannot tell
    # from zero: the values agree with the exact ones, and with each other, to
    # about 1e-10, the digits depending on the BLAS.
    tolerance = 1e-8
    values, errors = hsmpo.noisy_expectation(
        observable=observables,
        noise=noise,
        method=NoiseMPO(split=split),
        return_error=True,
    )
    assert values.shape == errors.shape == (len(observables),)
    rho = noise.apply(ansatz.circuit)().state()
    for observable, value, error in zip(observables, values, errors):
        alone, alone_error = hsmpo.noisy_expectation(
            observable=observable,
            noise=noise,
            method=NoiseMPO(split=split),
            return_error=True,
        )
        assert value == pytest.approx(alone, abs=tolerance)
        assert error == pytest.approx(alone_error, abs=1e-6)
        constant, terms = noise.readout_observable(observable, 5)
        exact = constant + sum(
            c * np.real(np.trace(rho @ pauli_matrix(p))) for p, c in terms.items()
        )
        assert value == pytest.approx(exact, abs=tolerance)

    # A list is one value per Pauli string; a dict of the same strings is one
    # value, their weighted sum.
    summed = hsmpo.noisy_expectation(
        observable=OBSERVABLE, noise=noise, method=NoiseMPO(split=split)
    )
    assert isinstance(summed, float)
    assert summed == pytest.approx(
        sum(c * values[observables.index(p)] for p, c in OBSERVABLE.items()),
        abs=tolerance,
    )
    without_errors = hsmpo.noisy_expectation(
        observable=observables, noise=noise, method=NoiseMPO(split=split)
    )
    np.testing.assert_allclose(without_errors, values, atol=tolerance)

    # The low-level function takes one observable per entry, in any format.
    compiled = compile_noise(hsmpo, noise.events(ansatz.circuit))
    mixed = [OBSERVABLE, "ZZIII", {"IIIXZ": 1.0, "XIIII": 1.0}]
    for observable, result in zip(
        mixed, noise_mpo_expectations(compiled, mixed, split=split)
    ):
        alone = noise_mpo_expectation(compiled, observable, split=split)
        assert result.mean == pytest.approx(alone.mean, abs=1e-10)
        assert result.stratum_weights == pytest.approx(alone.stratum_weights)

    sampled, sampled_errors = hsmpo.noisy_expectation(
        observable=observables[:2],
        noise=noise,
        method=MonteCarloNoiseSampling(n_samples=200, seed=1),
        return_error=True,
    )
    assert sampled.shape == sampled_errors.shape == (2,)
    assert np.all(np.abs(sampled - values[:2]) < 5 * sampled_errors + 1e-12)


def test_hsmpo_noisy_gradient_of_several_observables():
    ansatz = _kicked_ising()

    def noise_with(angle):
        return (
            NoiseModel()
            .add(CoherentError("ZZ", angle), gates.CNOT)
            .add(DepolarizingError(0.01), gates.CNOT)
            .add(ReadoutError(0.02, 0.05))
        )

    noise = noise_with(0.03)
    hsmpo = HSMPO(ansatz, tn_engine=QuimbEngine(svd_cutoff=0.0))
    # Pauli strings and, as one entry, a weighted sum of them.
    observables = ["ZZIII", "IXIXI", "IIYZI", "XIIIZ", OBSERVABLE]
    values, gradients = hsmpo.noisy_gradient(
        observable=observables,
        noise=noise,
        return_term_values=True,
        return_value=True,
    )
    assert values.shape == (len(observables),)
    assert len(gradients) == len(observables)
    coherent = [
        index
        for index, event in enumerate(noise.events(ansatz.circuit))
        if isinstance(event, CoherentRotation)
    ]

    def exact(observable, angle):
        model = noise_with(angle)
        constant, terms = model.readout_observable(observable, 5)
        return constant + _model_expectation_exact(model, ansatz.circuit, terms)

    step = 1e-4
    for observable, value, gradient in zip(observables, values, gradients):
        alone_value, alone = hsmpo.noisy_gradient(
            observable=observable,
            noise=noise,
            return_term_values=True,
            return_value=True,
        )
        # Equal up to the rounding of the SVDs, about 1e-10.
        assert value == pytest.approx(alone_value, abs=1e-9)
        assert gradient.gate_derivatives.keys() == alone.gate_derivatives.keys()
        for gate, derivative in alone.gate_derivatives.items():
            assert gradient.gate_derivatives[gate] == pytest.approx(
                derivative, abs=1e-9
            )
        assert gradient.term_values == pytest.approx(alone.term_values, abs=1e-9)
        # Against the exact density matrix, and its central differences in the
        # angle of the ZZ error, shared by every CNOT.
        assert value == pytest.approx(exact(observable, 0.03), abs=1e-10)
        finite = (exact(observable, 0.03 + step) - exact(observable, 0.03 - step)) / (
            2 * step
        )
        analytic = sum(gradient.event_derivatives.get(index, 0.0) for index in coherent)
        assert analytic == pytest.approx(finite, rel=1e-6, abs=1e-9)

    # A list is one gradient per Pauli string; a dict of the same strings is
    # one gradient, of their weighted sum.
    gradients = hsmpo.noisy_gradient(observable=list(OBSERVABLE), noise=noise)
    assert all(isinstance(gradient, NoiseGradient) for gradient in gradients)
    summed = hsmpo.noisy_gradient(observable=OBSERVABLE, noise=noise)
    assert summed.mean == pytest.approx(
        sum(
            coefficient * gradient.mean
            for coefficient, gradient in zip(OBSERVABLE.values(), gradients)
        ),
        abs=1e-10,
    )


@pytest.mark.parametrize("observable", [[], ["ZZIII", ["IXIXI", "IIYZI"]]])
@pytest.mark.parametrize("method_name", ["noisy_expectation", "noisy_gradient"])
def test_noisy_methods_reject_a_list_inside_a_list(method_name, observable):
    noise = NoiseModel().add(DepolarizingError(0.01), gates.CNOT)
    method = getattr(HSMPO(_kicked_ising()), method_name)
    with pytest.raises(ValueError, match="one observable per entry"):
        method(observable=observable, noise=noise)


@pytest.mark.parametrize(
    "method", [NoiseMPO(), MonteCarloNoiseSampling(n_samples=50, seed=1)]
)
def test_hsmpo_noisy_expectation_of_a_list(method):
    """A list gives arrays, one value and one error per entry."""
    noise = NoiseModel().add(DepolarizingError(0.01), gates.CNOT)
    hsmpo = HSMPO(_kicked_ising())
    paulis = ["ZZIII", "IXIXI", OBSERVABLE]
    values, errors = hsmpo.noisy_expectation(
        observable=paulis, noise=noise, method=method, return_error=True
    )
    assert values.shape == errors.shape == (3,)
    for pauli, value, error in zip(paulis, values, errors):
        alone, alone_error = hsmpo.noisy_expectation(
            observable=pauli, noise=noise, method=method, return_error=True
        )
        assert value == pytest.approx(alone, abs=1e-12)
        assert error == pytest.approx(alone_error, abs=1e-12)
    without_errors = hsmpo.noisy_expectation(
        observable=paulis, noise=noise, method=method
    )
    np.testing.assert_allclose(without_errors, values, atol=1e-12)


# -- Gradients with respect to every noise parameter ------------------------------

GRADIENT_OBSERVABLES = [OBSERVABLE, "ZZIII", "IIIXZ", {"IXYII": 0.5, "IIIIZ": -1.0}]


def _damping(after_gate, qubit, gamma):
    kraus = (
        np.array([[1, 0], [0, np.sqrt(1 - gamma)]]),
        np.array([[0, np.sqrt(gamma)], [0, 0]]),
    )
    return KrausChannel(after_gate, (qubit,), kraus)


def _gradient_events(circuit):
    """Every kind of event, on a kicked Ising circuit."""
    events = []
    for g, gate in enumerate(circuit.queue):
        q = gate.qubits[0]
        events.append(PauliChannel(g, (q,), {"X": 0.003, "Z": 0.006 + 0.001 * q}))
        if len(gate.qubits) == 2:
            a, b = sorted(gate.qubits)
            generator = "I" * a + "Z" + "I" * (b - a - 1) + "Z" + "I" * (4 - b)
            events.append(CoherentRotation(g, generator, 0.03))
            events.append(_damping(g, b, 0.02 + 0.002 * b))
    return events


@pytest.mark.parametrize("checkpoint_interval", [None, 1, 7, 10**6])
def test_noise_gradient_matches_one_observable_at_a_time(checkpoint_interval):
    """One shared forward pass gives each observable what its own pass does."""
    circuit = _kicked_ising().circuit
    events = _gradient_events(circuit)
    hsmpo = HSMPO(circuit, tn_engine=QuimbEngine(svd_cutoff=0.0))
    compiled = compile_noise(hsmpo, events)
    gradients = noise_gradient(
        compiled,
        GRADIENT_OBSERVABLES,
        return_term_values=True,
        checkpoint_interval=checkpoint_interval,
    )
    for observable, gradient in zip(GRADIENT_OBSERVABLES, gradients):
        (alone,) = noise_gradient(compiled, [observable])
        assert gradient.mean == pytest.approx(alone.mean, abs=1e-10)
        whole = noise_mpo_expectation(compiled, observable)
        assert gradient.mean == pytest.approx(whole.mean, abs=1e-8)
        # Both meet a forward density matrix, here over a wider cone.
        assert gradient.gate_derivatives.keys() == alone.gate_derivatives.keys()
        for gate, derivative in alone.gate_derivatives.items():
            assert gradient.gate_derivatives[gate] == pytest.approx(
                derivative, abs=1e-8
            )
        assert gradient.removal_changes.keys() == alone.removal_changes.keys()
        for event, removal in alone.removal_changes.items():
            assert gradient.removal_changes[event] == pytest.approx(removal, abs=1e-8)
        for event, derivative in alone.event_derivatives.items():
            if not isinstance(derivative, dict):
                assert gradient.event_derivatives[event] == pytest.approx(
                    derivative, abs=1e-8
                )
        _, terms = pauli_terms(observable, 5)
        assert set(gradient.term_values) == set(terms)
        # From the forward density matrix, which keeps weight below roundoff
        # (test_split_passes_match_density_matrix).
        assert gradient.mean == pytest.approx(
            sum(c * gradient.term_values[p] for p, c in terms.items()), abs=1e-7
        )


def test_noise_gradient_events_match_finite_differences():
    circuit = _kicked_ising().circuit
    events = _gradient_events(circuit)
    hsmpo = HSMPO(circuit, tn_engine=QuimbEngine(svd_cutoff=0.0))
    (gradient,) = noise_gradient(compile_noise(hsmpo, events), [OBSERVABLE])
    step = 1e-5

    # Differences of exact density matrices: MPO values carry ~1e-12 of
    # roundoff, which a step of 1e-5 would blow up to ~1e-7.
    def value(e, event):
        return _events_exact(
            circuit, events[:e] + [event] + events[e + 1 :], OBSERVABLE
        )

    checked = {PauliChannel: 0, CoherentRotation: 0, KrausChannel: 0}
    for e, event in enumerate(events):
        kind = type(event)
        if e not in gradient.event_derivatives or checked[kind] == 3:
            continue
        if kind is PauliChannel:
            shifted = [
                replace(event, probs={**event.probs, "Z": event.probs["Z"] + s})
                for s in (step, -step)
            ]
            change = {"Z": 1.0}
        elif kind is CoherentRotation:
            shifted = [replace(event, angle=event.angle + s) for s in (step, -step)]
            change = 1.0
        else:
            gamma = abs(event.kraus[1][0, 1]) ** 2
            shifted = [
                _damping(event.after_gate, event.qubits[0], gamma + s)
                for s in (step, -step)
            ]
            plus, minus = shifted[0].chi, shifted[1].chi
            change = {
                (a if a == b else (a, b)): (plus[a, b] - minus[a, b]) / (2 * step)
                for a, b in plus
                if a < b or a == b != "I"
            }
        expected = (value(e, shifted[0]) - value(e, shifted[1])) / (2 * step)
        derivative = gradient.event_derivatives[e]
        if isinstance(change, dict):
            # Re(conj(g) d) for a complex entry g of chi, as NoiseGradient says.
            found = sum(
                float(np.real(np.conj(derivative.get(key, 0.0)) * delta))
                for key, delta in change.items()
            )
        else:
            found = derivative * change
        assert found == pytest.approx(expected, abs=1e-7)
        checked[kind] += 1
    assert list(checked.values()) == [3, 3, 3]


def test_noise_gradient_leaves_out_what_cannot_reach():
    circuit = _kicked_ising().circuit
    events = _gradient_events(circuit)
    hsmpo = HSMPO(circuit, tn_engine=QuimbEngine(svd_cutoff=0.0))
    compiled = compile_noise(hsmpo, events)
    near, far = noise_gradient(compiled, ["ZIIII", OBSERVABLE])
    (alone,) = noise_gradient(compiled, ["ZIIII"])
    assert set(near.event_derivatives) < set(far.event_derivatives)
    assert near.event_derivatives.keys() == alone.event_derivatives.keys()
    assert near.removal_changes.keys() == alone.removal_changes.keys()
    assert near.mean == pytest.approx(alone.mean, abs=1e-12)


def test_timed_idle_follows_gate_durations():
    circuit = Circuit(3)
    circuit.add(gates.RX(0, theta=0.3))  # moment 0: 30 ns, qubits 1 and 2 idle
    circuit.add(gates.RZ(1, theta=0.2))  # moment 0 too: virtual, idles 30 ns
    circuit.add(gates.CZ(0, 1))  # moment 1: 150 ns, qubit 2 idles
    circuit.add(gates.RZ(2, theta=0.1))  # moment 1, virtual: qubit 2 idles anyway
    circuit.add(gates.RZ(0, theta=0.4))  # moment 2: all virtual, 0 ns
    durations = {gates.CZ: 150.0, gates.RX: 30.0, gates.RZ: 0.0}
    error = ThermalRelaxationError(t1=1e4, t2=8e3, time=150.0)
    events = NoiseModel().add_idle(error, durations=durations).events(circuit)
    by_qubit = {}
    for event in events:
        (q,) = event.qubits
        by_qubit.setdefault(q, []).append(event)
    # Kraus operators of the relaxation for the expected idle times.
    expected = {1: [30.0], 2: [30.0, 150.0]}
    assert 0 not in by_qubit
    for q, times in expected.items():
        assert len(by_qubit[q]) == len(times)
        for event, time in zip(by_qubit[q], times):
            reference = ThermalRelaxationError(t1=1e4, t2=8e3, time=time).kraus
            assert all(np.allclose(a, b) for a, b in zip(event.kraus, reference))

    with pytest.raises(ValueError, match="no duration"):
        NoiseModel().add_idle(error, durations={gates.CZ: 1.0}).events(circuit)


LIBRARY_ANSATZE = [
    lambda: ansatze.HardwareEfficient(nqubits=6, nlayers=2),
    lambda: ansatze.HardwareEfficientBrickwork(nqubits=6, nlayers=2),
    lambda: ansatze.KickedIsing(nqubits=6, n_steps=3),
    lambda: ansatze.ParametricKickedIsing(nqubits=6, n_steps=3, delta_h=0.3),
    lambda: ansatze.RampedKickedIsing(nqubits=6, n_steps=3),
    lambda: ansatze.StarKickedIsing(nqubits=6, n_steps=3),
    lambda: ansatze.HammingWeightPreserving(nqubits=6, nlayers=2),
    lambda: ansatze.FloquetAnsatz(nqubits=6, nlayers=2),
    lambda: ansatze.QFT(nqubits=4),
    lambda: ansatze.QFTPhaseKernel(nqubits=3),
    lambda: ansatze.Grover(nqubits=3),
    lambda: ansatze.QPE(n_counting=3),
    lambda: ansatze.QAE(n_counting=3),
    lambda: ansatze.TrotterIsing(nqubits=4),
]


@pytest.mark.parametrize("make_ansatz", LIBRARY_ANSATZE)
def test_ansatz_moments_are_its_layers(make_ansatz):
    """Idle noise counts the moments of the queue: an ansatz has its depth."""
    circuit = make_ansatz().circuit
    layers, _ = _moments(circuit)
    assert len(layers) == _depth(circuit)


def test_idle_noise_warns_on_a_queue_deeper_than_the_circuit():
    """A user's circuit queued qubit by qubit keeps its order, with a warning."""
    circuit = Circuit(3)
    for q in range(3):
        circuit.add(gates.RX(q, theta=0.1 * (q + 1)))
        circuit.add(gates.RZ(q, theta=0.2))
    assert len(_moments(circuit)[0]) == 4 and _depth(circuit) == 2
    noise = NoiseModel().add_idle(DepolarizingError(1e-3))
    with pytest.warns(
        UserWarning, match="4 moments in order but the circuit has depth 2"
    ):
        noise.events(circuit)
    wrapped = ansatze.CircuitAnsatz(qibo_circuit=circuit).circuit
    assert [g.qubits for g in wrapped.queue] == [g.qubits for g in circuit.queue]
