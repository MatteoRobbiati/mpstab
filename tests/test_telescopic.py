import numpy as np
import pytest
from qibo import Circuit, gates
from qibo.hamiltonians import SymbolicHamiltonian
from qibo.symbols import X, Y, Z

from mpstab.evolutors import contraction
from mpstab.evolutors.hqsmpo import HQSMPO
from mpstab.evolutors.telescopic import rotated_expectation, telescopic_scan
from mpstab.hamiltonians import pauli_terms
from mpstab.models.ansatze import (
    HardwareEfficientBrickwork,
    RampedKickedIsing,
    TrotterIsing,
)
from mpstab.pauli import pauli_matrix


@pytest.fixture(autouse=True)
def _no_exact_contraction(monkeypatch):
    """These circuits stand for ones too wide to contract: no light cone fits,
    not even one that simplifies to a scalar. The recipe's exact contraction
    (step 2c) is tested on its own, with its budget restored."""
    monkeypatch.setattr(contraction, "EXACT_CONTRACTION_FLOP_BUDGET", -1.0)


def _exact(circuit, observable):
    state = circuit().state()
    matrix = pauli_matrix(observable)
    return float(np.real(np.vdot(state, matrix @ state)))


def _exact_observable(circuit, observable, nqubits):
    constant, terms = pauli_terms(observable, nqubits)
    return constant + sum(
        coefficient * _exact(circuit, pauli) for pauli, coefficient in terms.items()
    )


def _hamiltonian(nqubits):
    """Terms with different light cones, a Y, and a constant."""
    return SymbolicHamiltonian(
        0.7
        + Z(0) * Z(1)
        - 0.5 * X(nqubits // 2)
        + 0.3 * Y(nqubits - 2) * Z(nqubits - 1)
    )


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


@pytest.mark.parametrize("generator", ["IXYZI", "YIIYI", "ZZIIY", "XXXXX", "IIZII"])
@pytest.mark.parametrize("angle", [0.3, -1.1, np.pi])
def test_rotated_expectation_is_the_exact_step(generator, angle):
    # A truncated (unnormalised) head and a capped tail with Y's in it: the
    # expansion equals the exact step, built at twice the bond of the head.
    np.random.seed(1)
    circuit = HardwareEfficientBrickwork(nqubits=5, nlayers=3).circuit
    model = _model(circuit, 2)
    engine = model.tn_engine
    rotations = list(model._dressed_rotations())
    state = model.initial_mps()
    engine.pauli_rots(state, rotations[:12], 2)
    operator = engine.conjugate_operator_many(
        engine.pauli_mpo("IYZXI"), rotations[12:], 2
    )
    exact_state = engine.copy_state(state)
    engine.pauli_rots(exact_state, [(generator, angle)], None)
    expected = engine.expval(state_circuit=exact_state, operator=operator)
    value = rotated_expectation(engine, state, operator, (generator, angle))
    assert abs(value.imag) < 1e-12
    assert value.real == pytest.approx(float(np.real(expected)), abs=1e-12)


def test_scan_never_lifts_the_bond_cap():
    # The jumps come from the expansion: no rotation and no fold runs uncapped.
    circuit, observable = _twelve_qubits(0.3)
    model = _model(circuit, 4)
    engine = model.tn_engine
    caps = []
    for name in ("pauli_rots", "conjugate_operator_many"):
        method = getattr(engine, name)

        def capped(*args, method=method):
            caps.append(args[-1])
            return method(*args)

        setattr(engine, name, capped)
    scan = model.telescopic_scan(observable)
    assert scan.head_truncated.any() and scan.tail_truncated.any()
    assert caps and all(cap == 4 for cap in caps)


def test_signed_estimate_misses_by_the_same_amount_at_every_cut():
    # v_{s-1} + t_{s-1} = v_s + h_s at every step (both sides are the same
    # exact step, <phi_{s-1}| R^dag O_s R |phi_{s-1}>), so v_m plus the signed estimate is one number at every cut,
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
    # telescopic estimate sees the error without a fidelity threshold. The
    # raw splits miss by more than epsilon; the corrected value is closer,
    # and the estimate covers it, but it is too large for a verdict.
    circuit = RampedKickedIsing(
        nqubits=8, n_steps=8, delta_h=0.4, delta_h_last=0.02, disorder=0.2, seed=0
    ).circuit
    observable = "IIIIZIII"
    exact = _exact(circuit, observable)
    result = _model(circuit, 2).recipe(observable, epsilon=0.03)
    assert result.verdict != "classical"
    assert result.classical_error > result.epsilon
    assert np.min(np.abs(result.telescopic.values - exact)) > 0.03
    assert abs(result.classical_expectation - exact) <= result.classical_error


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


def test_recipe_verdict_and_summary_give_the_same_best_classical_cut():
    # One reference, robust_errors: the cut of the classical verdict is the
    # scan's best classical cut, with the same estimate, whichever threshold
    # applies; below it there is no classical verdict at all.
    circuit, observable = _twelve_qubits(0.15)
    model = _model(circuit, 4)
    scan = model.telescopic_scan(observable)
    assert not scan.exact_positions.any()
    options = dict(max_shots=None, n_cuts=2, clifford_frame="full")
    epsilon = 1.25 * scan.best_error
    result = model.recipe(observable, epsilon=epsilon, **options)
    assert result.verdict == "classical" and result.certified is False
    assert result.cut == scan.best_cut
    assert result.classical_error == pytest.approx(scan.best_error)
    assert result.classical_expectation == pytest.approx(scan.best_value)
    assert scan.best_value == pytest.approx(
        scan.values[scan.best_position] + scan.signed_errors[scan.best_position]
    )
    assert f"k = {scan.best_cut}" in result.summary()
    assert "estimate, not a certificate" in result.reason
    assert "(estimated)" in result.summary()
    strict = model.recipe(observable, epsilon=0.8 * scan.best_error, **options)
    assert strict.verdict != "classical"
    assert strict.classical_error == pytest.approx(scan.best_error)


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


def test_multi_term_scan_with_an_exact_head_is_exact_with_its_jumps():
    # chi = 64 keeps the head exact; the SVD cutoff still trims ~1e-8 off the
    # tail of the YZ string, and its jump puts it back: with an exact head the
    # telescopic sum is an identity.
    np.random.seed(0)
    circuit = HardwareEfficientBrickwork(nqubits=6, nlayers=2).circuit
    observable = _hamiltonian(6)
    scan = _model(circuit, 64).telescopic_scan(observable)
    assert not scan.head_truncated.any()
    exact = _exact_observable(circuit, observable, 6)
    assert np.allclose(scan.values, exact, atol=1e-6)
    assert np.allclose(scan.values + scan.signed_errors, exact, atol=1e-12)


def test_multi_term_light_cone_is_the_union():
    np.random.seed(0)
    circuit = HardwareEfficientBrickwork(nqubits=6, nlayers=2).circuit
    model = _model(circuit, 64)
    observable = _hamiltonian(6)
    _, terms = pauli_terms(observable, 6)
    union = set()
    for pauli in terms:
        union |= set(model.relevant_rotations(pauli))
    assert model.telescopic_scan(observable).light_cone == tuple(sorted(union))


def test_multi_term_estimate_misses_by_the_same_amount_at_every_cut():
    # The telescoping identity of the single string holds for the sum: each
    # string's tail skips the rotations it cannot see, exactly.
    np.random.seed(0)
    circuit = HardwareEfficientBrickwork(nqubits=6, nlayers=3).circuit
    observable = _hamiltonian(6)
    scan = _model(circuit, 2).telescopic_scan(observable)
    assert scan.head_truncated.any() and scan.tail_truncated.any()
    errors = _exact_observable(circuit, observable, 6) - scan.values
    residual = scan.signed_errors - errors
    assert np.abs(errors).max() > 1e-2
    assert np.ptp(residual) < 1e-10


def test_one_weighted_string_scales_the_scan():
    circuit, observable = _twelve_qubits(0.3)
    model = _model(circuit, 4)
    plain = model.telescopic_scan(observable)
    scaled = model.telescopic_scan({observable: -2.5})
    for name in ("values", "head_jumps", "tail_jumps"):
        assert np.allclose(getattr(scaled, name), -2.5 * getattr(plain, name))
    for name in ("head_truncated", "tail_truncated", "head_fidelity"):
        assert np.array_equal(getattr(scaled, name), getattr(plain, name))
    assert np.allclose(scaled.crossing_errors, 2.5 * plain.crossing_errors)


def test_multi_term_checkpoint_gives_the_same_scan():
    circuit, _ = _twelve_qubits(0.3)
    model = _model(circuit, 4)
    observable = _hamiltonian(12)
    full = model.telescopic_scan(observable)
    light = model.telescopic_scan(observable, checkpoint=5)
    for name in ("values", "head_jumps", "tail_jumps", "head_fidelity"):
        assert np.array_equal(getattr(full, name), getattr(light, name))


def test_on_tail_needs_a_single_string():
    circuit, _ = _twelve_qubits(0.3)
    model = _model(circuit, 4)
    with pytest.raises(ValueError, match="single Pauli string"):
        telescopic_scan(model, _hamiltonian(12), 4, on_tail=lambda *args: None)


@pytest.mark.parametrize("multi_term", [False, True])
def test_untruncated_scan_matches_expectation_at_cut(multi_term):
    # Without truncation the split of the scan is the classical split a user
    # gets from expectation_at_cut at every cut. Under truncation the two
    # differ: the scan evolves only the light-cone head, one rotation at a
    # time, and folds the tail one rotation at a time.
    np.random.seed(0)
    circuit = HardwareEfficientBrickwork(nqubits=6, nlayers=2).circuit
    observable = _hamiltonian(6) if multi_term else "IIIZII"
    model = _model(circuit, 64)
    scan = model.telescopic_scan(observable)
    assert not scan.head_truncated.any()
    per_cut = scan.at_cuts(scan.values)
    for cut in range(scan.n_rotations + 1):
        result = model.expectation_at_cut(observable, cut, method="simulation")
        assert result.value == pytest.approx(per_cut[cut], abs=1e-10)


def test_local_frame_scan_is_exact_when_untruncated():
    # The local frame keeps the two-qubit Cliffords as rotations: a longer
    # chain, the same value at every cut.
    np.random.seed(0)
    circuit = HardwareEfficientBrickwork(nqubits=6, nlayers=2).circuit
    observable = _hamiltonian(6)
    model = _model(circuit, 64)
    full = model.telescopic_scan(observable)
    local = model.telescopic_scan(observable, frame="local")
    assert local.frame == "local" and full.frame == "full"
    assert local.n_rotations > full.n_rotations
    assert not local.head_truncated.any()
    exact = _exact_observable(circuit, observable, 6)
    assert np.allclose(local.values + local.signed_errors, exact, atol=1e-12)


def test_scan_rejects_an_unknown_frame():
    circuit, observable = _twelve_qubits(0.3)
    with pytest.raises(ValueError, match="frame"):
        _model(circuit, 4).telescopic_scan(observable, frame="auto")


def test_recipe_takes_the_better_frame():
    # At chi = 4 the full frame's best classical cut has a robust estimate of
    # 4.0e-2, the local frame's 1.9e-2 (true error of its corrected value
    # 1.7e-4): at epsilon = 2.5e-2 only the local one is within epsilon.
    circuit, observable = _twelve_qubits(0.3)
    model = _model(circuit, 4)
    full = model.recipe(observable, epsilon=2.5e-2, clifford_frame="full")
    assert full.verdict != "classical"
    assert full.telescopic_local is None
    auto = model.recipe(observable, epsilon=2.5e-2)
    assert auto.verdict == "classical" and auto.certified is False
    assert auto.classical_method == "telescopic"
    assert auto.classical_frame == "local"
    assert auto.telescopic_local.n_rotations > auto.n_rotations
    assert auto.telescopic.frame == "full"
    assert abs(auto.classical_expectation - _exact(circuit, observable)) < 5e-3
    assert "local frame" in auto.summary()
    with pytest.raises(ValueError, match="clifford_frame"):
        model.recipe(observable, clifford_frame="local")


def _interleaved(nqubits, layers=6):
    """Head and tail truncations interleave: a head step at s loses weight
    measured against a tail that truncates again between s and the best cut,
    and the first-order estimate misses by ~20x."""
    rng = np.random.default_rng(0)
    circuit = Circuit(nqubits)
    for qubit in range(nqubits):
        circuit.add(gates.H(qubit))
    for layer in range(layers):
        for qubit in range(nqubits):
            circuit.add(gates.RZ(qubit, np.pi / 4 * rng.choice([-1, 1])))
        for qubit in range(layer % 2, nqubits - 1, 2):
            circuit.add(gates.CNOT(qubit, qubit + 1))
    for _ in range(2):
        for qubit in range(nqubits - 1):
            circuit.add(gates.CNOT(qubit, qubit + 1))
            circuit.add(gates.RZ(qubit + 1, 0.3))
            circuit.add(gates.CNOT(qubit, qubit + 1))
        for qubit in range(nqubits):
            circuit.add(gates.RX(qubit, 0.27))
    return circuit, "ZZ" + "I" * (nqubits - 2)


def test_steps_below_the_old_roundoff_count_as_truncations():
    # Steps losing 1e-13..1e-12 of weight move the value by ~1e-9: counted as
    # exact before, the best split claimed an error of 0.
    circuit = TrotterIsing(nqubits=10, n_steps=6).circuit
    observable = "IIIIXZIIII"
    scan = _model(circuit, 4).telescopic_scan(observable)
    errors = np.abs(_exact(circuit, observable) - scan.values)
    assert errors[scan.best_position] > 1e-9
    assert scan.best_error >= errors[scan.best_position]
    assert np.all(errors <= scan.conservative_errors + 1e-12)


def test_crossing_vanishes_without_truncation():
    np.random.seed(0)
    circuit = HardwareEfficientBrickwork(nqubits=6, nlayers=2).circuit
    scan = _model(circuit, 64).telescopic_scan("IIIZII")
    assert np.all(scan.crossing_errors == 0)
    assert np.all(scan.second_order_errors < 1e-12)
    assert np.allclose(scan.robust_errors, scan.conservative_errors, atol=1e-12)
    assert np.allclose(scan.tail_fidelity, 1)


def test_crossing_covers_interleaved_truncations():
    circuit, observable = _interleaved(10)
    scan = _model(circuit, 2).telescopic_scan(observable)
    errors = np.abs(_exact(circuit, observable) - scan.values)
    best = int(np.argmin(scan.conservative_errors))
    # The first-order estimate of its best split misses by more than 10x...
    assert errors[best] > 10 * scan.conservative_errors[best]
    # ...and the crossing term covers it, at every cut.
    assert scan.crossing_errors[best] > 0
    assert np.all(errors <= scan.robust_errors + 1e-12)


def test_multi_term_crossing_covers_every_cut():
    circuit, _ = _twelve_qubits(0.3)
    observable = _hamiltonian(12)
    scan = _model(circuit, 2).telescopic_scan(observable)
    assert scan.tail_fidelity.shape == (3, len(scan.values))
    errors = np.abs(_exact_observable(circuit, observable, 12) - scan.values)
    assert np.all(errors <= scan.robust_errors + 1e-12)


def _exact_head_tail_bias(model, observable, max_bond_dimension):
    """The scan, and at every position the true bias of its truncated tail
    with the exact head a device would prepare: ``|<O> - <psi_m| O_m |psi_m>|``,
    from the statevector of the light-cone rotations."""
    nqubits = model.nqubits
    tails = {}

    def keep(position, operator, bias):
        sites = model.tn_engine.operator_site_arrays(operator)
        tails[position] = [np.array(site) for site in sites]

    scan = telescopic_scan(model, observable, max_bond_dimension, on_tail=keep)
    frame_pauli, sign = model.stab_engine.backpropagate(
        observable=observable, clifford_circuit=model.clifford_circuit
    )
    rotations = model._dressed_rotations()
    state = np.zeros(2**nqubits, dtype=complex)
    state[0] = 1.0
    heads = [state]
    for index in scan.light_cone:
        generator, angle = rotations[index]
        state = np.cos(angle / 2) * state - 1j * np.sin(angle / 2) * (
            pauli_matrix(generator) @ state
        )
        heads.append(state)
    exact = sign * np.real(np.vdot(state, pauli_matrix(frame_pauli) @ state))

    def tail_on(sites, psi):
        # sites are (left, right, out, in); contract them into psi site by site.
        tensor = psi.reshape(1, 1, 2, 2 ** (nqubits - 1))
        for index, site in enumerate(sites):
            tensor = np.einsum("bLiR,bsoi->sLoR", tensor, site)
            bond, done, out, rest = tensor.shape
            if index < nqubits - 1:
                tensor = tensor.reshape(bond, done * out, 2, rest // 2)
        return tensor.reshape(-1)

    true = np.array(
        [
            abs(exact - sign * np.real(np.vdot(psi, tail_on(tails[m], psi))))
            for m, psi in enumerate(heads)
        ]
    )
    return scan, true


def test_robust_tail_bias_is_the_tail_bias_with_an_exact_head():
    np.random.seed(0)
    circuit = HardwareEfficientBrickwork(nqubits=8, nlayers=3).circuit
    model = _model(circuit, 2)
    scan, true = _exact_head_tail_bias(model, "IIIZIIII", 2)
    assert scan.tail_truncated.any()
    assert np.all(scan.robust_tail_bias >= scan.tail_bias)
    assert np.all(true <= scan.robust_tail_bias + 1e-12)


def test_robust_tail_bias_covers_a_truncated_head():
    # Before k*, the tail jumps are measured against a head that lost weight:
    # the first-order tail bias misses the exact head's bias by orders of
    # magnitude, the robust one covers it.
    circuit, _ = _interleaved(10, layers=4)
    observable = "IIIIIZIIII"
    scan, true = _exact_head_tail_bias(_model(circuit, 2), observable, 2)
    before = np.arange(len(true)) < scan.first_exact_position
    assert np.any(true[before] > 10 * scan.tail_bias[before] + 1e-3)
    assert np.all(true <= scan.robust_tail_bias + 1e-12)
    # From k* on the tail is exact, and so is its bias.
    assert np.all(scan.robust_tail_bias[~before] == 0)


def test_recipe_rejects_a_split_whose_crossing_is_too_large():
    # Interleaved truncations: the split with the smallest first-order
    # estimate is far within epsilon by that estimate, and off by more than
    # epsilon. The crossing term keeps the recipe from returning it.
    circuit, observable = _interleaved(10)
    model = _model(circuit, 2)
    scan = model.telescopic_scan(observable)
    exact = _exact(circuit, observable)
    first_order = int(np.argmin(scan.conservative_errors))
    epsilon = 5e-3
    assert scan.conservative_errors[first_order] < 0.25 * epsilon
    assert abs(exact - scan.values[first_order]) > epsilon
    assert scan.robust_errors[first_order] > epsilon
    result = model.recipe(observable, epsilon=epsilon, max_shots=None)
    if result.verdict == "classical":
        assert abs(exact - result.classical_expectation) <= epsilon


def _clifford_t(nqubits, depth, seed):
    rng = np.random.default_rng(seed)
    circuit = Circuit(nqubits)
    for qubit in range(nqubits):
        circuit.add(gates.H(qubit))
    for layer in range(depth):
        for qubit in range(nqubits):
            choice = rng.integers(3)
            if choice == 0:
                circuit.add(gates.H(qubit))
            elif choice == 1:
                circuit.add(gates.S(qubit))
        for qubit in range(layer % 2, nqubits - 1, 2):
            if rng.random() < 0.8:
                circuit.add(gates.CNOT(qubit, qubit + 1))
        for qubit in range(nqubits):
            if rng.random() < 0.2:
                circuit.add(gates.T(qubit))
    return circuit


def test_multi_term_truncated_tail_folds_the_rotations_it_skipped():
    # The head never truncates, so the telescopic sum is an identity. The tail
    # of ZZ on qubits 5, 6 truncates, and a later fold of the chain is outside
    # that string's own light cone: it commutes with the exact tail, not with
    # the truncated one. Skipping it lost 3e-3 that no jump recorded.
    circuit = _clifford_t(10, 24, seed=32)
    observable = SymbolicHamiltonian(
        Z(0) * Z(1) - Z(5) * Z(6) + Z(8) * Z(9) - 0.5 * X(1) - 0.5 * X(6)
    )
    scan = _model(circuit, 16).telescopic_scan(observable)
    assert not scan.head_truncated.any()
    assert scan.tail_truncated.any()
    exact = _exact_observable(circuit, observable, 10)
    assert np.allclose(scan.values + scan.signed_errors, exact, atol=1e-9)


def _near_clifford(nqubits, depth, seed):
    rng = np.random.default_rng(seed)
    circuit = Circuit(nqubits)
    for layer in range(depth):
        for qubit in range(nqubits):
            circuit.add([gates.H, gates.S, gates.I][rng.integers(3)](qubit))
            circuit.add(gates.RZ(qubit, rng.normal(0, 0.25)))
        for qubit in range(layer % 2, nqubits - 1, 2):
            circuit.add(gates.CNOT(qubit, qubit + 1))
    return circuit


def _causal_cone_exact(circuit, pauli):
    """<pauli> from the gates in its backward causal cone, on those qubits."""
    cone = {qubit for qubit, letter in enumerate(pauli) if letter != "I"}
    kept = []
    for gate in reversed(circuit.queue):
        if set(gate.qubits) & cone:
            cone |= set(gate.qubits)
            kept.append(gate)
    order = sorted(cone)
    remap = {qubit: index for index, qubit in enumerate(order)}
    small = Circuit(len(order))
    for gate in reversed(kept):
        small.add(gate.on_qubits(remap))
    return _exact(small, "".join(pauli[qubit] for qubit in order))


def test_robust_errors_cover_a_collapsed_scan():
    # 36 qubits at chi = 2: head and tail each lose a little weight, the
    # split is ~0 at every cut while <O> = 6.7e-3, and at k = 23 the jumps and
    # the crossing term add up to 1e-5. Only the second-order term, head
    # error against tail error at the cut, covers it.
    circuit = _near_clifford(36, 6, seed=61)
    observable = "I" * 17 + "ZXZ" + "I" * 16
    exact = _causal_cone_exact(circuit, observable)
    assert abs(exact) > 5e-3
    scan = _model(circuit, 2).telescopic_scan(observable, frame="full")
    corrected = np.abs(exact - scan.corrected_values)
    assert np.max(corrected) > 5e-3
    assert np.min(scan.conservative_errors + scan.crossing_errors) < 1e-4
    assert np.all(corrected <= scan.robust_errors)
    assert scan.best_error > np.abs(exact - scan.best_value)
