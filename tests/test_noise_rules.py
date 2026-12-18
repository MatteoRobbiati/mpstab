"""Device noise written as NoiseModel rules: timed noise, gate durations,
barriers and waits, errors on one qubit of a pair, rule parameters and their
gradients, and serialization. Values are checked against qibo's exact density
matrix of ``NoiseModel.apply``."""

import inspect
import json
import textwrap

import numpy as np
import pytest
from qibo import Circuit, gates

from mpstab import HSMPO
from mpstab.engines import QuimbEngine
from mpstab.models.noise import (
    AmplitudeDampingError,
    CoherentError,
    DepolarizingError,
    KrausError,
    NoiseModel,
    PauliError,
    ReadoutError,
    StatePreparationError,
    ThermalRelaxationError,
)
from mpstab.models.noise.compile import compile_noise
from mpstab.models.noise.events import CoherentRotation, KrausChannel, PauliChannel
from mpstab.models.noise.model import _relaxation_chi_derivative, _Timing
from mpstab.models.noise.noise_mpo import noise_gradient
from mpstab.pauli import pauli_matrix

CHAIN = [(0, 1), (1, 2), (2, 3)]
OBSERVABLE = {"ZZII": 0.7, "IXXI": -0.4, "IIYZ": 0.3, "ZIIZ": 0.5}


def _exact(noise, circuit, observable):
    """``<observable>`` on qibo's density matrix of ``noise.apply(circuit)``."""
    rho = noise.apply(circuit)().state()
    return sum(
        c * np.real(np.trace(rho @ pauli_matrix(p))) for p, c in observable.items()
    )


def _exact_events(circuit, events, observable):
    """``<observable>`` with ``events`` inserted by hand, as qibo channels."""
    by_gate = {}
    for event in events:
        by_gate.setdefault(event.after_gate, []).append(event)
    noisy = Circuit(circuit.nqubits, density_matrix=True)

    def add(index):
        for event in by_gate.get(index, ()):
            if isinstance(event, PauliChannel):
                noisy.add(
                    gates.PauliNoiseChannel(event.qubits, list(event.probs.items()))
                )
            elif isinstance(event, KrausChannel):
                noisy.add(gates.KrausChannel(event.qubits, list(event.kraus)))
            else:
                support = [q for q, p in enumerate(event.generator) if p != "I"]
                local = pauli_matrix("".join(event.generator[q] for q in support))
                unitary = (
                    np.cos(event.angle / 2) * np.eye(len(local))
                    - 1j * np.sin(event.angle / 2) * local
                )
                noisy.add(gates.Unitary(unitary, *support))

    add(-1)
    for index, gate in enumerate(circuit.queue):
        noisy.add(gate)
        add(index)
    rho = noisy().state()
    return sum(
        c * np.real(np.trace(rho @ pauli_matrix(p))) for p, c in observable.items()
    )


def _hsmpo(circuit):
    """A surrogate with no SVD cutoff: exact to ~1e-10 on a few qubits."""
    return HSMPO(circuit, tn_engine=QuimbEngine(svd_cutoff=0.0))


def _parameter_finite_difference(hsmpo, observable, noise, name, derivative):
    """
    Fourth-order central difference of ``noisy_expectation`` in the named
    parameter. The values are exact to ~1e-9, not smooth below that; a step
    moving the value by ~1e-3 keeps that, and the curvature, below ~1e-7.
    """
    value = noise.parameters()[name]
    step = 1e-3 / max(1.0, abs(derivative))
    plus2, plus, minus, minus2 = (
        hsmpo.noisy_expectation(
            observable=observable,
            noise=noise.with_parameters({name: value + k * step}),
        )
        for k in (2, 1, -1, -2)
    )
    return (-plus2 + 8 * plus - 8 * minus + minus2) / (12 * step)


def _assert_same_events(events, expected):
    """Same events in the same order, up to rounding of their parameters."""
    assert len(events) == len(expected)
    for event, reference in zip(events, expected):
        assert type(event) is type(reference)
        assert event.after_gate == reference.after_gate
        if isinstance(event, CoherentRotation):
            assert event.generator == reference.generator
            assert event.angle == pytest.approx(reference.angle, rel=1e-12)
        elif isinstance(event, PauliChannel):
            assert event.qubits == reference.qubits
            assert event.probs.keys() == reference.probs.keys()
            for label, p in event.probs.items():
                assert p == pytest.approx(reference.probs[label], rel=1e-12)
        else:
            assert event.qubits == reference.qubits
            assert len(event.kraus) == len(reference.kraus)
            for a, b in zip(event.kraus, reference.kraus):
                assert np.allclose(a, b, atol=1e-14)


# -- 1. Timed noise through driven moments ----------------------------------------


def _driven_circuit():
    circuit = Circuit(3)
    circuit.add(gates.RX(0, theta=0.4))  # moment 0, 40
    circuit.add(gates.CZ(1, 2))  # moment 0 too, 200
    circuit.add(gates.RY(2, theta=0.7))  # moment 1, 40
    circuit.add(gates.RY(0, theta=-0.3))  # moment 1
    return circuit


DRIVEN_DURATIONS = {gates.RX: 40.0, gates.RY: 40.0, gates.CZ: 200.0}


def test_timed_noise_acts_on_driven_qubits():
    circuit = _driven_circuit()
    relaxation = ThermalRelaxationError(t1=2e3, t2=1.5e3, time=100.0)
    events = (
        NoiseModel()
        .add_timed(relaxation, durations=DRIVEN_DURATIONS, reference=100.0)
        .events(circuit)
    )
    # Every qubit, driven or not, relaxes for the whole moment, after its
    # last gate: 200 after gate 1, 40 after gate 3.
    expected = [
        KrausChannel(after, (q,), relaxation.scaled(length / 100.0).kraus)
        for after, length in ((1, 200.0), (3, 40.0))
        for q in range(3)
    ]
    _assert_same_events(events, expected)

    zz = CoherentError("ZZ", 0.01)
    edges = [(0, 1), (1, 2)]
    skipping = NoiseModel().add_timed(
        zz, durations=DRIVEN_DURATIONS, reference=10.0, coupling=edges
    )
    # (1, 2) plays its CZ in moment 0: only (0, 1), whose qubits are both
    # driven there, gets the ZZ; both edges get it in moment 1.
    assert [(e.after_gate, e.generator) for e in skipping.events(circuit)] == [
        (1, "ZZI"),
        (3, "ZZI"),
        (3, "IZZ"),
    ]
    assert skipping.events(circuit)[0].angle == pytest.approx(0.01 * 200 / 10)
    every = NoiseModel().add_timed(
        zz,
        durations=DRIVEN_DURATIONS,
        reference=10.0,
        coupling=edges,
        skip_own_gate=False,
    )
    assert len(every.events(circuit)) == 4


def _four_layers(barriers):
    circuit = Circuit(4)
    for q in range(4):
        circuit.add(gates.RX(q, theta=0.3 + 0.2 * q))
    circuit.add(gates.CZ(0, 1))
    circuit.add(gates.RY(2, theta=0.5))
    circuit.add(gates.CZ(2, 3))
    circuit.add(gates.CZ(1, 2))
    if barriers:
        circuit.add(gates.I(0, 1, 2, 3))
    for q in range(4):
        circuit.add(gates.RY(q, theta=-0.4 + 0.1 * q))
    return circuit


def test_timed_noise_matches_density_matrix():
    durations = {gates.RX: 30.0, gates.RY: 30.0, gates.CZ: 150.0}
    zz = NoiseModel().add_timed(
        CoherentError("ZZ", 0.004), durations=durations, reference=10.0, coupling=CHAIN
    )
    single = NoiseModel()
    single.add_timed(
        ThermalRelaxationError(t1=3e3, t2=2e3, time=10.0, excited_population=0.03),
        durations=durations,
        reference=10.0,
    )
    single.add_timed(
        DepolarizingError(1e-3), durations=durations, reference=30.0, qubits=[1, 2]
    )
    both = NoiseModel(zz.rules + single.rules)
    circuit = _four_layers(barriers=True)
    for noise in (zz, single, both):
        value = _hsmpo(circuit).noisy_expectation(observable=OBSERVABLE, noise=noise)
        assert value == pytest.approx(_exact(noise, circuit, OBSERVABLE), abs=1e-9)

    # Without the barrier, qibo's moments take RY(0), queued after CZ(1, 2),
    # back to the moment of CZ(2, 3): single-qubit noise goes after the last
    # gate on its qubit, the ZZ on (0, 1) at the end of that moment has no
    # place in the queue.
    circuit = _four_layers(barriers=False)
    value = _hsmpo(circuit).noisy_expectation(observable=OBSERVABLE, noise=single)
    assert value == pytest.approx(_exact(single, circuit, OBSERVABLE), abs=1e-9)
    with pytest.raises(ValueError, match="layer by layer"):
        zz.events(circuit)


def test_timed_noise_validation():
    zz = CoherentError("ZZ", 0.01)
    with pytest.raises(ValueError, match="needs coupling"):
        NoiseModel().add_timed(zz, durations=DRIVEN_DURATIONS, reference=1.0)
    with pytest.raises(ValueError, match="reference"):
        NoiseModel().add_timed(
            zz, durations=DRIVEN_DURATIONS, reference=0.0, coupling=[(0, 1)]
        )
    with pytest.raises(TypeError, match="KrausError"):
        NoiseModel().add_timed(
            KrausError([np.eye(2)]), durations=DRIVEN_DURATIONS, reference=1.0
        )
    with pytest.raises(ValueError, match="time_unit"):
        NoiseModel().add_timed(
            PauliError({"Z": 0.01}),
            durations=DRIVEN_DURATIONS,
            reference=1.0,
            time_unit="minutes",
        )
    noise = NoiseModel().add_timed(
        PauliError({"Z": 0.01}), durations={gates.RX: 1.0}, reference=1.0
    )
    with pytest.raises(ValueError, match="no duration for CZ"):
        noise.events(_driven_circuit())


# -- 2. Durations per gate instance ------------------------------------------------


def test_durations_per_gate_instance():
    timing = _Timing.build(
        {
            gates.ParametrizedGate: 30.0,
            gates.RX: 40.0,
            (gates.RX, 1): 50.0,
            gates.CZ: 100.0,
            (gates.CZ, (0, 1)): 200.0,
            (gates.CZ, (2, 1)): 300.0,
            gates.CNOT: 120.0,
            (gates.CNOT, (2, 1)): 400.0,
            gates.RZ: 0.0,
        },
        spacing={gates.CZ: 20.0},
        time_unit="ns",
    )
    assert timing.duration(gates.RX(0, theta=0.1)) == 40.0  # its class beats a base
    assert timing.duration(gates.RY(0, theta=0.1)) == 30.0  # the base class
    assert timing.duration(gates.RX(1, theta=0.1)) == 50.0  # its instance
    assert timing.duration(gates.CZ(0, 1)) == 220.0  # spacing added
    assert timing.duration(gates.CZ(1, 0)) == 220.0  # CZ is symmetric
    assert timing.duration(gates.CZ(1, 2)) == 320.0
    assert timing.duration(gates.CZ(2, 3)) == 120.0
    assert timing.duration(gates.CNOT(1, 2)) == 120.0  # CNOT is not symmetric
    assert timing.duration(gates.CNOT(2, 1)) == 400.0
    assert timing.duration(gates.RZ(0, theta=0.3)) == 0.0  # no spacing either
    with pytest.raises(TypeError, match="gate class"):
        _Timing.build({"CZ": 1.0}, None, "ns")
    with pytest.raises(ValueError, match="negative"):
        _Timing.build({gates.CZ: -1.0}, None, "ns")


def test_virtual_gates_take_no_moment():
    # Under the in-order layering of add_idle the RZ would push RX(1) to a
    # second moment; for timed noise it takes no time and no moment.
    circuit = Circuit(2)
    circuit.add(gates.RX(0, theta=0.3))
    circuit.add(gates.RZ(0, theta=0.2))
    circuit.add(gates.RX(1, theta=0.5))
    circuit.add(gates.CZ(0, 1))
    durations = {gates.RX: 40.0, (gates.RX, 1): 48.0, gates.RZ: 0.0, gates.CZ: 200.0}
    noise = NoiseModel().add_timed(
        PauliError({"Z": 0.01}),
        durations=durations,
        reference=100.0,
        qubits=[0],
        spacing={gates.CZ: 20.0},
    )
    events = noise.events(circuit)
    assert [(e.after_gate, e.qubits) for e in events] == [(2, (0,)), (3, (0,))]
    assert events[0].probs["Z"] == pytest.approx(0.01 * 48 / 100)
    assert events[1].probs["Z"] == pytest.approx(0.01 * 220 / 100)
    value = _hsmpo(circuit).noisy_expectation(observable="XY", noise=noise)
    assert value == pytest.approx(_exact(noise, circuit, {"XY": 1.0}), abs=1e-10)


def test_timed_moments_are_qibos():
    """qibo's moments of the gates that take time: a gate goes in the first
    moment where its qubits are free, and a virtual gate pushes nothing."""
    durations = {gates.RZ: 0.0, gates.RX: 40.0, (gates.RX, 1): 48.0}
    noise = NoiseModel().add_timed(
        PauliError({"Z": 0.01}), durations=durations, reference=40.0, qubits=[1]
    )
    # In qibo's moments of the whole queue the RZ would take a moment and
    # push RX(0) after RX(1); without it the two RX share one.
    circuit = Circuit(2)
    circuit.add(gates.RZ(0, theta=0.2))
    circuit.add(gates.RX(0, theta=0.3))
    circuit.add(gates.RX(1, theta=0.5))
    assert len(circuit.queue.moments) == 2
    (event,) = noise.events(circuit)
    assert (event.after_gate, event.probs["Z"]) == (2, pytest.approx(0.01 * 48 / 40))

    # Queued qubit by qubit: RX(1) joins the first RX(0), so the end of that
    # moment is no single place in the queue; qubit 1's error goes after
    # its own gate, in both moments.
    circuit = Circuit(2)
    circuit.add(gates.RX(0, theta=0.1))
    circuit.add(gates.RX(0, theta=0.2))
    circuit.add(gates.RX(1, theta=0.3))
    events = noise.events(circuit)
    assert [(e.after_gate, e.probs["Z"]) for e in events] == [
        (2, pytest.approx(0.01 * 48 / 40)),
        (2, pytest.approx(0.01)),
    ]
    value = _hsmpo(circuit).noisy_expectation(observable="YZ", noise=noise)
    assert value == pytest.approx(_exact(noise, circuit, {"YZ": 1.0}), abs=1e-10)


# -- 3. Barriers and waits ---------------------------------------------------------


def _waiting_circuit():
    circuit = Circuit(3)
    circuit.add(gates.RX(0, theta=0.4))
    circuit.add(gates.I(0, 1, 2))  # barrier
    circuit.add(gates.RX(1, theta=0.6))  # a new moment, though qubit 1 was free
    circuit.add(gates.CZ(0, 2))
    circuit.add(gates.I(0, 1, 2))
    circuit.add(gates.RY(2, theta=0.3))
    circuit.add(gates.I(0, 1, 2))
    for q in range(3):
        circuit.add(gates.Align(q, delay=500))  # 0.5 us before the readout
    return circuit


OBSERVABLE_3 = {"ZIZ": 0.6, "XYI": -0.5, "IZX": 0.4}


def test_hsmpo_accepts_barriers_and_waits():
    circuit = _waiting_circuit()
    plain = Circuit(3)
    for gate in circuit.queue:
        if not isinstance(gate, (gates.I, gates.Align)):
            plain.add(gate)
    for observable in ("ZIZ", "XYI", "IZX"):
        assert HSMPO(circuit).expectation(observable) == pytest.approx(
            HSMPO(plain).expectation(observable), abs=1e-12
        )
    noise = NoiseModel().add(DepolarizingError(0.02), gates.CZ)
    value = _hsmpo(circuit).noisy_expectation(observable=OBSERVABLE_3, noise=noise)
    assert value == pytest.approx(_exact(noise, circuit, OBSERVABLE_3), abs=1e-10)


def test_barriers_and_waits_in_timed_noise():
    circuit = _waiting_circuit()
    durations = {gates.RX: 0.04, gates.RY: 0.04, gates.CZ: 0.2}  # in us
    relaxation = ThermalRelaxationError(t1=50.0, t2=40.0, time=1.0)
    noise = NoiseModel().add_timed(
        relaxation, durations=durations, reference=1.0, qubits=[1], time_unit="us"
    )
    events = noise.events(circuit)
    # Moments: RX(0) | RX(1), CZ(0, 2) | RY(2) | the wait, in us, the
    # barriers between them taking no time: without the first barrier,
    # RX(1) would join RX(0).
    expected = [
        KrausChannel(after, (1,), relaxation.scaled(time).kraus)
        for after, time in ((0, 0.04), (3, 0.2), (5, 0.04), (9, 0.5))
    ]
    _assert_same_events(events, expected)
    zz = NoiseModel().add_timed(
        CoherentError("ZZ", 0.05),
        durations=durations,
        reference=1.0,
        coupling=[(0, 1), (1, 2)],
        time_unit="us",
    )
    noise.rules += zz.rules
    value = _hsmpo(circuit).noisy_expectation(observable=OBSERVABLE_3, noise=noise)
    assert value == pytest.approx(_exact(noise, circuit, OBSERVABLE_3), abs=1e-10)


# -- 4. A single-qubit error on one qubit of a pair --------------------------------


def test_error_on_one_qubit_of_a_pair():
    circuit = Circuit(3)
    circuit.add(gates.RX(0, theta=0.4))
    circuit.add(gates.RY(1, theta=0.3))
    circuit.add(gates.CZ(0, 1))
    circuit.add(gates.CZ(1, 0))  # the pair in the other order
    circuit.add(gates.CZ(0, 2))  # touches qubit 0, another pair
    circuit.add(gates.RX(2, theta=0.5))
    noise = NoiseModel().add(CoherentError("Z", 0.1), gates.CZ, qubits=(0, 1), on=0)
    assert [(e.after_gate, e.generator) for e in noise.events(circuit)] == [
        (2, "ZII"),
        (3, "ZII"),
    ]
    # A joint error follows the order of on=, not the gate's.
    joint = NoiseModel().add(
        CoherentError("XZ", 0.2), gates.CZ, qubits=(0, 1), on=(1, 0)
    )
    assert [e.generator for e in joint.events(circuit)] == ["ZXI", "ZXI"]
    # With qubits= alone, a single-qubit error follows every CZ on qubit 0.
    loose = NoiseModel().add(CoherentError("Z", 0.1), gates.CZ, qubits=0)
    assert len(loose.events(circuit)) == 3

    noise.add(PauliError({"X": 0.02}), gates.CZ, qubits=(1, 0), on=1)
    noise.rules += joint.rules
    value = _hsmpo(circuit).noisy_expectation(observable=OBSERVABLE_3, noise=noise)
    assert value == pytest.approx(_exact(noise, circuit, OBSERVABLE_3), abs=1e-10)

    with pytest.raises(ValueError, match="needs qubits"):
        NoiseModel().add(CoherentError("Z", 0.1), gates.CZ, on=0)
    with pytest.raises(ValueError, match="among qubits"):
        NoiseModel().add(CoherentError("Z", 0.1), gates.CZ, qubits=(0, 1), on=2)
    with pytest.raises(ValueError, match="not after a gate"):
        NoiseModel().add(ReadoutError(0.01), qubits=(0, 1), on=0)


# -- 5. Rule parameters and their gradients ------------------------------------------


def _fit_circuit():
    circuit = Circuit(4)
    for q in range(4):
        circuit.add(gates.RX(q, theta=0.3 + 0.1 * q))
    circuit.add(gates.I(0, 1, 2, 3))
    circuit.add(gates.CZ(0, 1))
    circuit.add(gates.CZ(2, 3))
    circuit.add(gates.I(0, 1, 2, 3))
    circuit.add(gates.CZ(2, 1))
    circuit.add(gates.I(0, 1, 2, 3))
    for q in range(4):
        circuit.add(gates.RY(q, theta=0.5 - 0.1 * q))
    for q in range(4):
        circuit.add(gates.Align(q, delay=300))
    return circuit


FIT_DURATIONS = {gates.RX: 40, gates.RY: 40, (gates.RY, 2): 48, gates.CZ: 200}


def _fit_model():
    """Every kind of parameter; four relaxation rules share one scale."""
    noise = NoiseModel()
    noise.add(StatePreparationError(0.01), parameter="prep")
    noise.add(CoherentError("Z", 0.05), gates.CZ, qubits=(0, 1), on=0, parameter="z0")
    noise.add(DepolarizingError(0.02), gates.CZ, parameter="p")
    noise.add(
        PauliError({"X": 0.003, "Z": 0.004}),
        gates.RX,
        parameter={"X": "px", "Z": "pz"},
    )
    noise.add_crosstalk(CoherentError("ZZ", 0.03), CHAIN, gates.CZ, parameter="phi")
    noise.add_timed(
        CoherentError("ZZ", np.pi * 1e-4),
        durations=FIT_DURATIONS,
        reference=1.0,
        coupling=CHAIN,
        spacing={gates.CZ: 20},
        parameter="xi",
    )
    for q, (t1, t2) in enumerate(
        [(30e3, 20e3), (40e3, 50e3), (35e3, 70e3), (25e3, 30e3)]
    ):
        noise.add_timed(
            ThermalRelaxationError(t1=t1, t2=t2, time=1.0, excited_population=0.02 * q),
            durations=FIT_DURATIONS,
            reference=1.0,
            qubits=q,
            spacing={gates.CZ: 20},
            parameter="relax",
        )
    noise.add(AmplitudeDampingError(0.01), gates.RY, parameter="gamma")
    noise.add_idle(PauliError({"Y": 0.002}), parameter="py_idle")
    return noise


def test_rule_derivatives_match_finite_differences():
    circuit = _fit_circuit()
    noise = _fit_model()
    hsmpo = _hsmpo(circuit)
    gradient = hsmpo.noisy_gradient(observable=OBSERVABLE, noise=noise)
    assert gradient.mean == pytest.approx(_exact(noise, circuit, OBSERVABLE), abs=1e-9)
    parameters = noise.parameters()
    assert list(gradient.parameter_derivatives) == list(parameters)
    for name, derivative in gradient.parameter_derivatives.items():
        finite_difference = _parameter_finite_difference(
            hsmpo, OBSERVABLE, noise, name, derivative
        )
        assert derivative == pytest.approx(finite_difference, rel=1e-5, abs=1e-7), name
    # The shared scale is the sum over its rules; each rule has its own entry.
    relax_rules = [i for i, r in enumerate(noise.rules) if r.kind == "timed"][1:]
    assert len(relax_rules) == 4
    assert gradient.parameter_derivatives["relax"] == pytest.approx(
        sum(gradient.rule_derivatives[i] for i in relax_rules), rel=1e-12
    )
    assert gradient.rule_derivatives[3] == {
        "X": gradient.parameter_derivatives["px"],
        "Z": gradient.parameter_derivatives["pz"],
    }


def test_rule_derivatives_of_unnamed_rules():
    circuit = _fit_circuit()
    noise = NoiseModel()
    noise.add(CoherentError("ZZ", 0.04), gates.CZ)
    noise.add(PauliError({"X": 0.0, "Z": 0.01}), gates.RX)
    noise.add(DepolarizingError(0.0), gates.RY)
    noise.add(KrausError([np.diag([1, np.sqrt(0.9)]), np.diag([0, np.sqrt(0.1)])]))
    noise.add(ReadoutError(0.02))
    hsmpo = _hsmpo(circuit)
    gradient = hsmpo.noisy_gradient(observable=OBSERVABLE, noise=noise)
    # Without named parameters, nothing changes: zero probabilities are not
    # compiled, so their rules or labels have no derivative.
    events = noise.events(circuit)
    (reference,) = noise_gradient(
        compile_noise(hsmpo, events),
        [noise.readout_observable(OBSERVABLE, 4)[1]],
    )
    assert gradient.event_derivatives == reference.event_derivatives
    assert gradient.parameter_derivatives == {}
    assert set(gradient.rule_derivatives) == {0, 1}
    assert set(gradient.rule_derivatives[1]) == {"Z"}
    step = 1e-5
    plus, minus = (
        hsmpo.noisy_expectation(
            observable=OBSERVABLE,
            noise=NoiseModel(
                [noise.rules[0].scaled((0.04 + shift) / 0.04)] + noise.rules[1:]
            ),
        )
        for shift in (step, -step)
    )
    assert gradient.rule_derivatives[0] == pytest.approx(
        (plus - minus) / (2 * step), rel=1e-6
    )


def test_named_parameters_at_zero():
    circuit = _fit_circuit()
    hsmpo = _hsmpo(circuit)
    noise = NoiseModel().add(DepolarizingError(0.0), gates.CZ, parameter="p")
    noise.add(PauliError({"Z": 0.0}), gates.RX, parameter="pz")
    gradient = hsmpo.noisy_gradient(observable=OBSERVABLE, noise=noise)
    for name in ("p", "pz"):
        # Second-order forward differences: the probabilities cannot go below 0.
        step = 1e-4
        values = [
            hsmpo.noisy_expectation(
                observable=OBSERVABLE, noise=noise.with_parameters({name: k * step})
            )
            for k in range(3)
        ]
        forward = (-3 * values[0] + 4 * values[1] - values[2]) / (2 * step)
        assert gradient.parameter_derivatives[name] == pytest.approx(forward, rel=1e-5)
        assert abs(gradient.parameter_derivatives[name]) > 1e-2
    relaxation = NoiseModel().add(
        ThermalRelaxationError(t1=1e3, t2=1e3, time=10.0), gates.RX, parameter="relax"
    )
    with pytest.raises(ValueError, match="zero strength"):
        hsmpo.noisy_gradient(
            observable=OBSERVABLE, noise=relaxation.with_parameters({"relax": 0.0})
        )


def test_parameters_and_with_parameters():
    noise = _fit_model()
    parameters = noise.parameters()
    assert parameters["relax"] == 1.0 and parameters["px"] == 0.003
    assert noise.with_parameters(parameters).to_dict() == noise.to_dict()
    changed = noise.with_parameters({"relax": 1.5, "z0": -0.02, "px": 0.01})
    assert changed.parameters() == {**parameters, "relax": 1.5, "z0": -0.02, "px": 0.01}
    # The scale is set, not multiplied: the relaxation times are 1.5x the
    # originals, whatever the model it is set on.
    again = changed.with_parameters({"relax": 1.5})
    circuit = _fit_circuit()
    for event, original in zip(again.events(circuit), changed.events(circuit)):
        if isinstance(event, KrausChannel):
            assert all(np.allclose(a, b) for a, b in zip(event.kraus, original.kraus))
    assert noise.parameters() == parameters  # the original is unchanged
    with pytest.raises(ValueError, match="No rule has the parameters"):
        noise.with_parameters({"nope": 1.0})
    with pytest.raises(ValueError, match="outside"):
        noise.with_parameters({"p": 2.0})
    with pytest.raises(ValueError, match="same value"):
        NoiseModel().add(CoherentError("Z", 0.1), parameter="a").add(
            CoherentError("X", 0.2), parameter="a"
        )
    with pytest.raises(ValueError, match="one parameter per label"):
        NoiseModel().add(PauliError({"X": 0.1, "Z": 0.1}), parameter="p")
    with pytest.raises(ValueError, match="no parameter"):
        NoiseModel().add(ReadoutError(0.01), parameter="m")
    with pytest.raises(TypeError, match="dict names the labels"):
        NoiseModel().add(CoherentError("Z", 0.1), parameter={"Z": "a"})


def test_relaxation_process_matrix_derivative():
    """The closed form of d chi against central differences of KrausChannel.chi."""
    # Each error, and the same error with its time or gamma moved by h.
    cases = [
        lambda h: ThermalRelaxationError(
            t1=3.0, t2=2.5, time=0.7 + h, excited_population=0.1
        ),
        lambda h: ThermalRelaxationError(t1=3.0, t2=6.0, time=0.7 + h),  # t2 = 2 t1
        lambda h: AmplitudeDampingError(0.3 + h),
    ]
    step = 1e-6
    for build in cases:
        analytic = _relaxation_chi_derivative(build(0.0))
        chi_plus, chi_minus = (
            KrausChannel(0, (0,), build(shift).kraus).chi for shift in (step, -step)
        )
        for key, value in analytic.items():
            pair = (key, key) if isinstance(key, str) else key
            numeric = (chi_plus.get(pair, 0) - chi_minus.get(pair, 0)) / (2 * step)
            assert value == pytest.approx(numeric, abs=1e-8), key


# -- 6. Serialization ----------------------------------------------------------------


def test_serialization_round_trip():
    circuit = _fit_circuit()
    noise = _fit_model().with_parameters({"relax": 1.3})
    noise.add(
        KrausError([np.diag([1, np.sqrt(0.9)]), np.diag([0, np.sqrt(0.1)])]), gates.RX
    )
    noise.add(ReadoutError(0.01, 0.03), qubits=[0, 2])
    noise.add(
        DepolarizingError.from_average_gate_fidelity(fidelity=0.99, nqubits=2), gates.CZ
    )
    noise.add_idle(
        CoherentError("ZZ", 0.01),
        coupling=[(0, 1)],
        durations={
            gates.RX: 40.0,
            gates.RY: 40.0,
            gates.CZ: 200.0,
            gates.I: 0.0,
            gates.Align: 0.0,
        },
    )
    noise.add_timed(
        PauliError({"ZZ": 1e-5}),
        durations={**FIT_DURATIONS, (gates.CZ, (1, 2)): 250},
        reference=1.0,
        coupling=CHAIN,
        skip_own_gate=False,
        time_unit="ns",
    )
    data = noise.to_dict()
    stored = NoiseModel.from_dict(json.loads(json.dumps(data)))
    assert stored.to_dict() == data
    assert stored.parameters() == noise.parameters()
    _assert_same_events(stored.events(circuit), noise.events(circuit))
    assert stored.readout_maps(4)[0] == pytest.approx(noise.readout_maps(4)[0])
    assert _exact(stored, circuit, OBSERVABLE) == pytest.approx(
        _exact(noise, circuit, OBSERVABLE), abs=1e-14
    )

    class MyGate(gates.CZ):
        pass

    with pytest.raises(ValueError, match="not a class of qibo.gates"):
        NoiseModel().add(DepolarizingError(0.01), MyGate).to_dict()
    with pytest.raises(ValueError, match="Unknown error type"):
        NoiseModel.from_dict(
            {"rules": [{**data["rules"][0], "error": {"type": "Oops"}}]}
        )


# -- The whole device model, with rules only ----------------------------------------


def _layered_kicked_ising(n_steps=2):
    """4-qubit kicked Ising queued layer by layer, with barriers between layers."""
    circuit = Circuit(4)

    def barrier():
        circuit.add(gates.I(0, 1, 2, 3))

    for step in range(n_steps):
        for q in range(4):
            circuit.add(gates.RX(q, theta=0.7 + 0.05 * q + 0.1 * step))
        barrier()
        for q in range(4):
            circuit.add(gates.RZ(q, theta=0.3 - 0.07 * q))  # virtual
        circuit.add(gates.CZ(0, 1))
        circuit.add(gates.CZ(3, 2))
        barrier()
        circuit.add(gates.CZ(2, 1))
        barrier()
    for q in range(4):
        circuit.add(gates.RY(q, theta=0.4 * (q % 2)))
    barrier()
    for q in range(4):
        circuit.add(gates.Align(q, delay=500))  # the wait before the readout
    return circuit


# Device parameters, times in ns.
PULSE = [40.0, 44.0, 48.0, 52.0]
CZ_TIME = {(0, 1): 200.0, (1, 2): 250.0, (2, 3): 230.0}
CZ_SPACING = 20.0
T1 = [30e3, 45e3, 38e3, 52e3]
T2 = [25e3, 50e3, 40e3, 60e3]
Z_A = {(0, 1): 0.03, (1, 2): -0.02, (2, 3): 0.015}
Z_B = {(0, 1): -0.01, (1, 2): 0.025, (2, 3): -0.03}
ZETA = {(0, 1): 0.02, (1, 2): -0.015, (2, 3): 0.01}
DEPOLARIZING = {(0, 1): 0.012, (1, 2): 0.02, (2, 3): 0.009}
PHI = {(0, 1): 0.006, (1, 2): -0.004, (2, 3): 0.005}
XI = {(0, 1): 40e3, (1, 2): 65e3, (2, 3): 30e3}  # static ZZ, Hz
RELAX = 1.2


def _device_model_from_rules():
    durations = {gates.RZ: 0.0, gates.RX: PULSE[0], gates.RY: PULSE[0]}
    for q in range(4):
        durations[(gates.RX, q)] = PULSE[q]
        durations[(gates.RY, q)] = PULSE[q]
    for edge, time in CZ_TIME.items():
        durations[(gates.CZ, edge)] = time
    spacing = {gates.CZ: CZ_SPACING}
    noise = NoiseModel()
    for edge in CHAIN:
        a, b = edge
        noise.add(
            CoherentError("Z", Z_A[edge]),
            gates.CZ,
            qubits=edge,
            on=a,
            parameter=f"z_a{a}{b}",
        )
        noise.add(
            CoherentError("Z", Z_B[edge]),
            gates.CZ,
            qubits=edge,
            on=b,
            parameter=f"z_b{a}{b}",
        )
        noise.add(
            CoherentError("ZZ", ZETA[edge]),
            gates.CZ,
            qubits=edge,
            parameter=f"zeta{a}{b}",
        )
        noise.add(
            DepolarizingError(DEPOLARIZING[edge]),
            gates.CZ,
            qubits=edge,
            parameter=f"p{a}{b}",
        )
    for edge in CHAIN:
        noise.add_crosstalk(
            CoherentError("ZZ", PHI[edge]),
            coupling=[edge],
            gate=gates.CZ,
            parameter=f"phi{edge[0]}{edge[1]}",
        )
    for edge in CHAIN:
        # exp(-i pi xi t ZZ / 2): pi xi per ns.
        noise.add_timed(
            CoherentError("ZZ", np.pi * XI[edge] * 1e-9),
            durations=durations,
            reference=1.0,
            coupling=[edge],
            spacing=spacing,
            parameter=f"xi{edge[0]}{edge[1]}",
        )
    for q in range(4):
        noise.add_timed(
            ThermalRelaxationError(t1=T1[q], t2=T2[q], time=1.0),
            durations=durations,
            reference=1.0,
            qubits=q,
            spacing=spacing,
            parameter="relax",
        )
    return noise.with_parameters({"relax": RELAX})


def _device_events_by_hand(circuit, zz_during_wait=True):
    """The events in the order of the device description, layer by layer."""
    n = circuit.nqubits
    queue = circuit.queue

    def label(*letters):
        labels = ["I"] * n
        for q, p in letters:
            labels[q] = p
        return "".join(labels)

    def relaxation(after, q, time):
        error = ThermalRelaxationError(t1=T1[q], t2=T2[q], time=RELAX * time)
        return KrausChannel(after, (q,), error.kraus)

    # The layers, from the barriers; virtual RZ take no time.
    layers, current = [], []
    for index, gate in enumerate(queue):
        if isinstance(gate, gates.I):
            layers.append(current)
            current = []
        elif not isinstance(gate, gates.RZ):
            current.append(index)
    layers.append(current)
    # The pulse layers and the wait: one moment each.
    events = []
    for layer in layers:
        played = [queue[i] for i in layer]
        czs = {
            tuple(sorted(g.qubits)): i
            for i, g in zip(layer, played)
            if isinstance(g, gates.CZ)
        }
        for edge, index in czs.items():
            a, b = edge
            events += [
                CoherentRotation(index, label((a, "Z")), Z_A[edge]),
                CoherentRotation(index, label((b, "Z")), Z_B[edge]),
                CoherentRotation(index, label((a, "Z"), (b, "Z")), ZETA[edge]),
                DepolarizingError(DEPOLARIZING[edge])._event(
                    index, tuple(queue[index].qubits), n
                ),
            ]
            for f in CHAIN:
                if len(set(f) & set(edge)) == 1:
                    shared = (set(f) & set(edge)).pop()
                    spectator = (set(f) - set(edge)).pop()
                    events.append(
                        CoherentRotation(
                            index, label((shared, "Z"), (spectator, "Z")), PHI[f]
                        )
                    )
        if czs:
            length = max(CZ_TIME[edge] for edge in czs) + CZ_SPACING
        elif isinstance(played[0], gates.Align):
            length = played[0].init_kwargs["delay"]
        else:
            length = max(PULSE[g.qubits[0]] for g in played)
        end = layer[-1]
        if zz_during_wait or not isinstance(played[0], gates.Align):
            for f in CHAIN:
                if f not in czs:
                    angle = np.pi * XI[f] * 1e-9 * length
                    events.append(
                        CoherentRotation(end, label((f[0], "Z"), (f[1], "Z")), angle)
                    )
        events += [relaxation(end, q, length) for q in range(n)]
    return events


def test_device_model_from_rules_matches_hand_placed_events():
    circuit = _layered_kicked_ising()
    noise = _device_model_from_rules()
    by_hand = _device_events_by_hand(circuit)
    events = noise.events(circuit)
    # The rules list their events rule by rule; at each gate they act in the
    # order of the description: CZ errors, crosstalk, the always-on ZZ,
    # relaxation.
    _assert_same_events(
        sorted(events, key=lambda e: e.after_gate),
        sorted(by_hand, key=lambda e: e.after_gate),
    )
    assert len(events) == len(by_hand)  # no extra events
    observables = [OBSERVABLE, {"ZZZZ": 1.0, "IZIZ": 0.5}]
    hsmpo = _hsmpo(circuit)
    for observable in observables:
        exact = _exact_events(circuit, by_hand, observable)
        assert _exact(noise, circuit, observable) == pytest.approx(exact, abs=1e-13)
        # The MPO passes are exact to ~1e-9 here, as in the other noise tests.
        assert hsmpo.noisy_expectation(
            observable=observable, noise=noise
        ) == pytest.approx(exact, abs=1e-8)
    # The ZZ during the wait commutes with a Z readout: without it, as in a
    # model with relaxation alone after the last layer, Z values are the same.
    z_only = observables[1]
    assert _exact_events(
        circuit, _device_events_by_hand(circuit, zz_during_wait=False), z_only
    ) == pytest.approx(_exact_events(circuit, by_hand, z_only), abs=1e-13)
    # A fit can run on the rule parameters directly.
    gradient = hsmpo.noisy_gradient(observable=OBSERVABLE, noise=noise)
    assert list(gradient.parameter_derivatives) == list(noise.parameters())
    for name in ("relax", "xi12", "z_a01", "p23"):
        derivative = gradient.parameter_derivatives[name]
        finite_difference = _parameter_finite_difference(
            hsmpo, OBSERVABLE, noise, name, derivative
        )
        assert derivative == pytest.approx(finite_difference, rel=1e-5, abs=1e-7), name


# -- Documentation examples -----------------------------------------------------------


def _method_examples():
    blocks = []
    for method in (
        NoiseModel.add,
        NoiseModel.add_timed,
        NoiseModel.parameters,
        NoiseModel.to_dict,
    ):
        lines = (inspect.getdoc(method) or "").splitlines()
        for i, line in enumerate(lines):
            if not line.rstrip().endswith("::"):
                continue
            body = []
            for following in lines[i + 1 :]:
                if following.strip() and not following.startswith(" "):
                    break
                body.append(following)
            blocks.append(
                pytest.param(textwrap.dedent("\n".join(body)), id=method.__name__)
            )
    return blocks


@pytest.mark.parametrize("code", _method_examples())
def test_method_docstring_examples_run(code):
    exec(compile(code, "<docstring>", "exec"), {})
