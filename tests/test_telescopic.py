import numpy as np
import pytest
from qibo import Circuit, gates

from mpstab.evolutors.hqsmpo import HQSMPO
from mpstab.models.ansatze import HardwareEfficientBrickwork, RampedKickedIsing
from mpstab.pauli import pauli_matrix


def _exact(circuit, observable):
    state = circuit().state()
    matrix = pauli_matrix(observable)
    return float(np.real(np.vdot(state, matrix @ state)))


def _twelve_qubits(tail_angle):
    """A hard head (random +-pi/4 RZ behind CNOT bricks) and a small-angle tail."""
    rng = np.random.default_rng(1)
    nqubits = 12
    circuit = Circuit(nqubits)
    for qubit in range(nqubits):
        circuit.add(gates.H(qubit))
    for layer in range(4):
        for qubit in range(nqubits):
            circuit.add(gates.RZ(qubit, np.pi / 4 * rng.choice([-1, 1])))
        for qubit in range(layer % 2, nqubits - 1, 2):
            circuit.add(gates.CNOT(qubit, qubit + 1))
    for _ in range(2):
        for qubit in range(nqubits - 1):
            circuit.add(gates.CNOT(qubit, qubit + 1))
            circuit.add(gates.RZ(qubit + 1, tail_angle))
            circuit.add(gates.CNOT(qubit, qubit + 1))
        for qubit in range(nqubits):
            circuit.add(gates.RX(qubit, 0.9 * tail_angle))
    return circuit, "IIIIIIXZIIII"


def _model(circuit, max_bond_dimension):
    return HQSMPO(
        circuit,
        max_bond_dimension=max_bond_dimension,
        progress=False,
        light_cone=True,
        head_synthesis="extraction",
    )


def test_untruncated_scan_is_exact_at_every_cut():
    np.random.seed(0)
    circuit = HardwareEfficientBrickwork(nqubits=6, nlayers=2).circuit
    observable = "IIIZII"
    scan = _model(circuit, 64).telescopic_scan(observable)
    assert not scan.head_truncated.any() and not scan.tail_truncated.any()
    assert np.allclose(scan.values, _exact(circuit, observable), atol=1e-12)
    assert scan.best_error == 0.0
    assert scan.first_exact_cut == 0


def test_signed_estimate_misses_by_the_same_amount_at_every_cut():
    # v_{s-1} + t_{s-1} = v_s + h_s at every step (both sides contract the same
    # exact step), so v_m plus the signed estimate is one number at every cut,
    # and the estimate misses the error of every split by the same residual.
    np.random.seed(0)
    circuit = HardwareEfficientBrickwork(nqubits=6, nlayers=2).circuit
    observable = "IIIZII"
    scan = _model(circuit, 2).telescopic_scan(observable)
    assert scan.head_truncated.any() and scan.tail_truncated.any()
    errors = _exact(circuit, observable) - scan.values
    residual = scan.signed_errors - errors
    assert np.abs(errors).max() > 1e-2
    assert np.ptp(residual) < 1e-12
    assert abs(residual[0]) < 1e-3


def test_checkpoint_gives_the_same_scan():
    circuit, observable = _twelve_qubits(0.3)
    model = _model(circuit, 4)
    full = model.telescopic_scan(observable)
    for checkpoint in (1, 3, 7):
        light = model.telescopic_scan(observable, checkpoint=checkpoint)
        for name in ("values", "head_jumps", "tail_jumps", "head_fidelity"):
            assert np.array_equal(getattr(full, name), getattr(light, name))


def test_cut_positions_round_trip():
    circuit, observable = _twelve_qubits(0.3)
    scan = _model(circuit, 4).telescopic_scan(observable)
    for position in range(len(scan.light_cone) + 1):
        assert scan.position(scan.cut(position)) == position
    per_cut = scan.at_cuts(np.arange(len(scan.light_cone) + 1))
    assert len(per_cut) == scan.n_rotations + 1
    assert per_cut[0] == 0 and per_cut[-1] == len(scan.light_cone)


def test_recipe_telescopic_finds_internal_split():
    # The forward check misses <O> by 0.07 at k = K and sends the circuit to a
    # device; the split at an interior cut is exact at chi = 4.
    circuit, observable = _twelve_qubits(0.01)
    model = _model(circuit, 4)
    exact = _exact(circuit, observable)
    forward = model.recipe(observable, classical_check="forward")
    assert forward.verdict == "hybrid"
    result = model.recipe(observable)
    assert result.verdict == "classical"
    assert 0 < result.cut < result.n_rotations
    assert abs(result.classical_expectation - exact) <= 0.5 * result.epsilon
    assert abs(result.classical_expectation - exact) < 1e-5
    assert "Telescopic classical check" in result.summary()


def test_recipe_telescopic_is_not_fooled_by_agreeing_runs():
    # HSMPO at chi = 2 and chi = 1 agree to 1e-5 but miss <O> by 0.07: the
    # telescopic estimate sees the error without a fidelity threshold.
    circuit = RampedKickedIsing(
        nqubits=8, n_steps=8, delta_h=0.4, delta_h_last=0.02, disorder=0.2, seed=0
    ).circuit
    observable = "IIIIZIII"
    result = _model(circuit, 2).recipe(observable, epsilon=0.03)
    assert result.verdict != "classical"
    assert result.classical_error > 0.5 * result.epsilon
    assert abs(result.classical_expectation - _exact(circuit, observable)) > 0.03


def test_recipe_tail_bias_opens_earlier_cuts():
    circuit = RampedKickedIsing(
        nqubits=8, n_steps=8, delta_h=0.4, delta_h_last=0.02, disorder=0.2, seed=0
    ).circuit
    observable = "IIIIZIII"
    model = _model(circuit, 2)
    exact_tails = model.recipe(observable, epsilon=0.03, max_shots=None, n_cuts=None)
    assert all(score.tail_bias == 0 for score in exact_tails.scores)
    assert exact_tails.scores[0].cut == exact_tails.first_exact_cut
    biased = model.recipe(
        observable, epsilon=0.03, max_shots=None, n_cuts=None, tail_bias=0.5
    )
    assert biased.tail_bias_budget == pytest.approx(0.015)
    assert biased.scores[0].cut <= exact_tails.first_exact_cut
    assert all(score.tail_bias <= 0.015 for score in biased.scores)
    # Same cut, same tail: the bias only shrinks the statistical budget.
    by_cut = {score.cut: score for score in exact_tails.scores}
    for score in biased.scores:
        if score.cut in by_cut:
            assert score.log_shots == pytest.approx(by_cut[score.cut].log_shots)


def test_recipe_tail_bias_needs_telescopic():
    circuit, observable = _twelve_qubits(0.01)
    model = _model(circuit, 4)
    with pytest.raises(ValueError, match="telescopic"):
        model.recipe(observable, tail_bias=0.5, classical_check="forward")
    with pytest.raises(ValueError, match="tail_bias"):
        model.recipe(observable, tail_bias=1.0)


def test_recipe_tightens_the_threshold_where_both_sides_truncate():
    # The best split truncates head and tail, with an estimate of 1.6e-3: within
    # 0.5 * epsilon but not within 0.25 * epsilon; every split that truncates
    # one side only is above 0.5 * epsilon.
    circuit, observable = _twelve_qubits(0.15)
    model = _model(circuit, 4)
    options = dict(epsilon=3.5e-3, max_shots=None, n_cuts=2)
    assert model.recipe(observable, **options).verdict != "classical"
    loose = model.recipe(observable, classical_safety_both=0.5, **options)
    assert loose.verdict == "classical"
    assert loose.certified is False
    assert "estimate, not a certificate" in loose.reason
    assert "(estimated)" in loose.summary()


def test_recipe_certifies_a_split_that_truncates_nothing():
    np.random.seed(0)
    circuit = HardwareEfficientBrickwork(nqubits=6, nlayers=2).circuit
    observable = "IIIZII"
    exact = _model(circuit, 64).recipe(observable)
    assert exact.verdict == "classical" and exact.certified is True
    assert "(certified)" in exact.summary()
    estimated = _model(circuit, 2).recipe(observable)
    assert estimated.verdict == "classical" and estimated.certified is False


def test_recipe_device_verdicts_say_whether_the_tail_is_exact():
    circuit = RampedKickedIsing(
        nqubits=8, n_steps=8, delta_h=0.4, delta_h_last=0.02, disorder=0.2, seed=0
    ).circuit
    observable = "IIIIZIII"
    model = _model(circuit, 2)
    result = model.recipe(observable, epsilon=0.03, max_shots=None)
    assert result.verdict in ("frame", "hybrid")
    assert result.certified is True
    with pytest.raises(ValueError, match="classical_safety_both"):
        model.recipe(observable, classical_safety_both=0.6)
