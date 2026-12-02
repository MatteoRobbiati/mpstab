import numpy as np
import pytest
from qibo import Circuit, gates
from qibo.hamiltonians import SymbolicHamiltonian
from qibo.symbols import X, Z
from utils import expectation_with_qibo, small_entangled_circuit

from mpstab.engines import NativeTensorNetworkEngine, QuimbEngine
from mpstab.evolutors.hqsmpo import HQSMPO, CutProfile, SplitProfile, _resynthesize
from mpstab.models.ansatze import (
    QAE,
    QFT,
    QPE,
    CircuitAnsatz,
    Grover,
    HardwareEfficient,
    KickedIsing,
    QFTPhaseKernel,
    TrotterIsing,
)
from mpstab.qpu.measurement.pauli import (
    _real_coefficients,
    allocate_shots_by_variance,
    build_measurement_plan,
)
from mpstab.qpu.measurement.pauli_expansion import mpo_to_pauli_mps
from mpstab.qpu.synthesis import CnotLadderSynthesis


@pytest.mark.parametrize("observable", ["ZZZZ", "XIII", "IZIX", "YYYY"])
@pytest.mark.parametrize("cut_index", [0, 2, 4])
def test_simulation_matches_qibo(observable, cut_index):
    circ = small_entangled_circuit(4)
    ansatz = CircuitAnsatz(qibo_circuit=circ)
    hs = HQSMPO(ansatz)

    simulated = hs.expectation_at_cut(observable, cut_index, method="simulation").value
    reference = expectation_with_qibo(mpstab_ansatz=ansatz, observable_str=observable)

    assert np.allclose(simulated, reference, atol=1e-6), (
        f"[obs={observable}, cut={cut_index}] simulated={simulated:+.6f} "
        f"reference={reference:+.6f}"
    )


@pytest.mark.parametrize("cut_index", [0, 3, 6])
def test_simulation_matches_hsmpo_expectation(cut_index):
    ansatz = HardwareEfficient(nqubits=4, nlayers=2)
    hs = HQSMPO(ansatz)
    observable = "ZIZI"

    base = hs.expectation(observable)
    simulated = hs.expectation_at_cut(observable, cut_index, method="simulation").value

    assert np.allclose(base, simulated, atol=1e-6)


def test_simulation_result_fields():
    ansatz = CircuitAnsatz(qibo_circuit=small_entangled_circuit(4))
    hs = HQSMPO(ansatz)
    result = hs.expectation_at_cut("ZZZZ", 2, method="simulation")
    assert np.isreal(result.value)
    assert 0.0 <= result.state_fidelity <= 1.0 + 1e-6
    assert result.stderr == 0.0
    assert result.n_shots == result.n_settings == 0
    # Untruncated tail: no truncation budget.
    assert result.truncation_l2 == 0.0


def test_simulation_reports_tail_truncation():
    ansatz = HardwareEfficient(nqubits=6, nlayers=2)
    hs = HQSMPO(ansatz)
    result = hs.expectation_at_cut(
        "Z" * 6, 0, method="simulation", max_bond_dimension=1
    )
    assert result.truncation_l2 > 1e-6
    assert result.total_error == pytest.approx(result.truncation_l2)


def _ising_hamiltonian(n):
    from qibo import hamiltonians, symbols

    return hamiltonians.SymbolicHamiltonian(
        sum(symbols.Z(i) * symbols.Z(i + 1) for i in range(n - 1))
        + 0.7 * sum(symbols.X(i) for i in range(n)),
        nqubits=n,
    )


def test_simulation_reports_svd_cutoff_truncation_without_bond_cap():
    # A long tail of small-angle rotations leaves Schmidt values below the
    # default relative cutoff (1e-10): the fold truncates with no bond cap, and
    # truncation_l2 must say so rather than read 0.
    n = 10
    ansatz = TrotterIsing(nqubits=n, n_steps=6, dt=0.2)
    observable = _ising_hamiltonian(n)
    reference = HQSMPO(ansatz)
    reference.set_engines(tn_engine=QuimbEngine(svd_cutoff=0.0))
    exact = float(np.real(reference.expectation(observable)))

    result = HQSMPO(ansatz, max_bond_dimension=None).expectation_at_cut(
        observable, 0, method="simulation"
    )
    error = abs(result.value - exact)
    assert error > 1e-5  # the cutoff really does truncate here
    assert result.truncation_l2 > 0.0
    assert error / 10 <= result.truncation_l2 <= 10 * error


def test_simulation_exact_fold_reports_no_truncation():
    # No cutoff and no bond cap: the fold is exact up to rounding, and its
    # drift (|1 - F| ~ 1e-15) must stay below the noise floor of
    # fold_truncation_l2 instead of reading as ~1e-7.
    n = 6
    ansatz = TrotterIsing(nqubits=n, n_steps=4, dt=0.2)
    hs = HQSMPO(ansatz, max_bond_dimension=None)
    hs.set_engines(tn_engine=QuimbEngine(svd_cutoff=0.0))
    result = hs.expectation_at_cut(_ising_hamiltonian(n), 0, method="simulation")
    assert result.truncation_l2 == 0.0


def test_pauli_skips_hermiticity_check_when_only_the_cutoff_truncates():
    # An aggressive SVD cutoff with no bond cap leaves an anti-Hermitian part
    # far above the check's tolerance: it is truncation, not a bug upstream,
    # so the plan must project it out rather than raise.
    n = 4
    ansatz = TrotterIsing(nqubits=n, n_steps=3, dt=0.2)
    hs = HQSMPO(ansatz, max_bond_dimension=None)
    hs.set_engines(tn_engine=QuimbEngine(svd_cutoff=1e-2))
    result = hs.expectation_at_cut(
        _ising_hamiltonian(n), 0, method="pauli", n_shots=100, seed=1
    )
    assert result.bond_truncation_l2 > 0.0
    assert result.antihermitian_l2 > 1e-8


def test_simulation_matches_hamiltonian_sum():
    ansatz = CircuitAnsatz(qibo_circuit=small_entangled_circuit(4))
    hs = HQSMPO(ansatz)
    terms = {"ZZZZ": 0.5, "XIII": -1.5}
    total = hs.expectation_at_cut(terms, 2, method="simulation").value
    expected = sum(
        coefficient * hs.expectation_at_cut(pauli, 2, method="simulation").value
        for pauli, coefficient in terms.items()
    )
    assert total == pytest.approx(expected, abs=1e-10)


def test_simulation_rejects_shot_budget():
    ansatz = CircuitAnsatz(qibo_circuit=small_entangled_circuit(4))
    hs = HQSMPO(ansatz)
    with pytest.raises(ValueError):
        hs.expectation_at_cut("ZZZZ", 2, method="simulation", n_shots=100)
    with pytest.raises(ValueError):
        hs.expectation_at_cut("ZZZZ", 2, method="simulation", epsilon=0.01)


def test_tail_truncation_lossless_when_untruncated():
    # No bond cap => the folded tail MPO is exact => zero error.
    ansatz = CircuitAnsatz(qibo_circuit=small_entangled_circuit(4))
    hs = HQSMPO(ansatz)  # max_bond_dimension defaults to None
    info = hs.tail_truncation("ZZZZ", cut_index=0, with_expval=True)
    assert info.relative_frobenius_error == pytest.approx(0.0, abs=1e-7)
    assert info.expval_abs_error == pytest.approx(0.0, abs=1e-7)


def test_tail_truncation_skips_expval_by_default():
    ansatz = CircuitAnsatz(qibo_circuit=small_entangled_circuit(4))
    hs = HQSMPO(ansatz)
    info = hs.tail_truncation("ZZZZ", cut_index=0)
    assert info.relative_frobenius_error is not None
    assert info.expval_abs_error is None
    with pytest.raises(ValueError):
        hs.tail_truncation("ZZZZ", cut_index=0, exact=False, with_expval=True)


def test_tail_truncation_max_bond_dimension_overrides_default():
    ansatz = HardwareEfficient(nqubits=6, nlayers=2)
    hs = HQSMPO(ansatz)  # untruncated by default
    assert hs.tail_truncation("Z" * 6, cut_index=0).fidelity_estimate == (
        pytest.approx(1.0)
    )
    info = hs.tail_truncation("Z" * 6, cut_index=0, max_bond_dimension=1)
    assert info.fidelity_estimate < 1.0 - 1e-6
    assert info.relative_frobenius_error > 1e-6


def test_tail_truncation_empty_tail():
    # cut_index == number of dressed rotations => empty tail => exact operator.
    ansatz = CircuitAnsatz(qibo_circuit=small_entangled_circuit(4))
    hs = HQSMPO(ansatz, max_bond_dimension=2)
    n_dressed = len(hs.magic_gates)
    info = hs.tail_truncation("ZZZZ", cut_index=n_dressed)
    assert info.relative_frobenius_error == pytest.approx(0.0, abs=1e-10)


def test_tail_truncation_reports_error_when_truncated():
    # Aggressive bond cap on a full tail => nonzero operator error; the exact
    # (untruncated) tail fold still reproduces the true expectation, since with
    # cut_index=0 the state is exactly |0...0>.
    ansatz = HardwareEfficient(nqubits=6, nlayers=2)
    hs = HQSMPO(ansatz, max_bond_dimension=1)
    info = hs.tail_truncation(
        "Z" * 6, cut_index=0, reference_max_bond=None, with_expval=True
    )
    assert info.relative_frobenius_error >= 0.0
    assert info.expval_abs_error >= 0.0

    reference_operator, sign = hs.build_post_head_mpo(
        "Z" * 6, cut_index=0, max_bond_dimension=None
    )
    state_mps = hs._head_state_mps([])
    reference_expval = (
        np.real(
            hs.tn_engine.expval(state_circuit=state_mps, operator=reference_operator)
        )
        * sign
    )
    exact = expectation_with_qibo(mpstab_ansatz=ansatz, observable_str="Z" * 6)
    assert np.allclose(reference_expval, exact, atol=1e-6)


@pytest.mark.parametrize(
    "observable", ["ZZZZZZ", "IXIYIZ", {"ZZIIII": 0.7, "IXIYIZ": -1.2, "XIIIIX": 0.4}]
)
def test_split_scan_matches_simulation(observable):
    # A tight bond cap makes every cut different; the incremental scan must
    # still reproduce the single-cut simulation at each one, all fields.
    hs = HQSMPO(HardwareEfficient(nqubits=6, nlayers=2), max_bond_dimension=2)
    scan = hs.split_scan(observable)
    assert [point.cut_index for point in scan] == list(
        range(len(hs._dressed_rotations()) + 1)
    )

    for point in scan:
        reference = hs.expectation_at_cut(
            observable, point.cut_index, method="simulation"
        )
        assert point.result.value == pytest.approx(reference.value, abs=1e-10)
        assert point.result.state_fidelity == pytest.approx(
            reference.state_fidelity, abs=1e-10
        )
        # sqrt(1 - fidelity) turns ~1e-15 rounding in the fold's norm into
        # ~1e-8, and the scan folds the tail in segments, so it rounds
        # differently from a single fold: compare at that scale.
        assert point.result.truncation_l2 == pytest.approx(
            reference.truncation_l2, abs=1e-6
        )


def test_split_scan_light_cone_matches_simulation():
    # With light_cone the tail skips the rotations each term cannot see; the
    # backward pass must skip the same ones.
    observable = {"ZZIIII": 0.7, "IXIYIZ": -1.2}
    hs = HQSMPO(
        HardwareEfficient(nqubits=6, nlayers=2), max_bond_dimension=2, light_cone=True
    )
    for point in hs.split_scan(observable):
        reference = hs.expectation_at_cut(
            observable, point.cut_index, method="simulation"
        )
        assert point.result.value == pytest.approx(reference.value, abs=1e-10)


def test_split_scan_light_cone_override():
    # light_cone=True on the scan alone matches an instance built with it, and
    # untruncated it changes nothing: the skipped rotations cancel exactly.
    observable = {"ZZIIII": 0.7, "IXIYIZ": -1.2}
    ansatz = HardwareEfficient(nqubits=6, nlayers=2)
    on = HQSMPO(ansatz, max_bond_dimension=2, light_cone=True).split_scan(observable)
    override = HQSMPO(ansatz, max_bond_dimension=2).split_scan(
        observable, light_cone=True
    )
    for a, b in zip(on, override):
        assert a.result.value == pytest.approx(b.result.value, abs=1e-12)

    exact = HQSMPO(ansatz)
    for a, b in zip(
        exact.split_scan(observable, light_cone=True),
        exact.split_scan(observable, light_cone=False),
    ):
        assert a.result.value == pytest.approx(b.result.value, abs=1e-10)
    assert exact.best_split(observable, light_cone=True).cut_index in range(
        len(exact._dressed_rotations()) + 1
    )


def test_split_scan_hamiltonian_constant_and_l1():
    hs = HQSMPO(CircuitAnsatz(qibo_circuit=small_entangled_circuit(4)))
    hamiltonian = SymbolicHamiltonian(
        form=2.0 + 0.5 * Z(0) * Z(1) - 1.5 * X(2), nqubits=4
    )
    for point in hs.split_scan(hamiltonian, cuts=[0, 3]):
        reference = hs.expectation_at_cut(
            hamiltonian, point.cut_index, method="simulation"
        )
        assert point.result.value == pytest.approx(reference.value, abs=1e-10)
        # The identity offset carries no truncation, so it is left out.
        assert point.coefficient_l1 == pytest.approx(2.0)


def test_split_scan_untruncated_is_exact():
    ansatz = CircuitAnsatz(qibo_circuit=small_entangled_circuit(4))
    hs = HQSMPO(ansatz)
    reference = expectation_with_qibo(mpstab_ansatz=ansatz, observable_str="IZIX")
    for point in hs.split_scan("IZIX"):
        assert point.result.value == pytest.approx(reference, abs=1e-6)
        assert point.truncation_score == pytest.approx(0.0, abs=1e-6)


def test_split_scan_max_bond_dimension_overrides_default():
    hs = HQSMPO(HardwareEfficient(nqubits=6, nlayers=2))  # untruncated
    scan = hs.split_scan("Z" * 6, cuts=[0], max_bond_dimension=1)
    reference = hs.expectation_at_cut(
        "Z" * 6, 0, method="simulation", max_bond_dimension=1
    )
    assert scan[0].result.truncation_l2 > 1e-6
    assert scan[0].result.truncation_l2 == pytest.approx(reference.truncation_l2)


def test_split_candidate_truncation_score():
    hs = HQSMPO(HardwareEfficient(nqubits=6, nlayers=2), max_bond_dimension=2)
    for point in hs.split_scan({"ZZIIII": 0.7, "IXIYIZ": -1.2}):
        result = point.result
        expected = result.truncation_l2 + 1.9 * np.sqrt(
            max(0.0, 1.0 - result.state_fidelity)
        )
        assert point.truncation_score == pytest.approx(expected)


def test_split_scan_cuts_sorted_and_deduplicated():
    hs = HQSMPO(CircuitAnsatz(qibo_circuit=small_entangled_circuit(4)))
    n_rotations = len(hs._dressed_rotations())
    scan = hs.split_scan("ZZZZ", cuts=[n_rotations, 0, 2, 2])
    assert [point.cut_index for point in scan] == [0, 2, n_rotations]


def test_split_scan_accepts_range_and_numpy_cuts():
    hs = HQSMPO(CircuitAnsatz(qibo_circuit=small_entangled_circuit(4)))
    n_rotations = len(hs._dressed_rotations())
    expected = hs.split_scan("ZZZZ", cuts=list(range(0, n_rotations + 1, 2)))
    for cuts in (range(0, n_rotations + 1, 2), np.arange(0, n_rotations + 1, 2)):
        scan = hs.split_scan("ZZZZ", cuts=cuts)
        assert scan == expected
        assert all(type(point.cut_index) is int for point in scan)


def test_split_scan_without_rotations():
    # A Clifford-only circuit has K = 0: the only cut is 0, the whole circuit
    # sits in the Clifford part, and the split is exact.
    circuit = Circuit(4)
    for q in range(4):
        circuit.add(gates.H(q))
    for q in range(3):
        circuit.add(gates.CZ(q, q + 1))
    circuit.add(gates.S(1))
    ansatz = CircuitAnsatz(qibo_circuit=circuit)
    hs = HQSMPO(ansatz)
    assert len(hs._dressed_rotations()) == 0

    scan = hs.split_scan("IZXZ")
    reference = expectation_with_qibo(mpstab_ansatz=ansatz, observable_str="IZXZ")
    assert [point.cut_index for point in scan] == [0]
    assert scan[0].result.value == pytest.approx(reference, abs=1e-6)
    assert hs.best_split("IZXZ").cut_index == 0


def test_split_scan_rejects_bad_cuts():
    hs = HQSMPO(CircuitAnsatz(qibo_circuit=small_entangled_circuit(4)))
    n_rotations = len(hs._dressed_rotations())
    for bad_cuts in ([0, -1], [0, n_rotations + 1], []):
        with pytest.raises(ValueError):
            hs.split_scan("ZZZZ", cuts=bad_cuts)


def test_split_scan_native_engine_not_supported():
    hs = HQSMPO(CircuitAnsatz(qibo_circuit=small_entangled_circuit(4)))
    hs.set_engines(tn_engine=NativeTensorNetworkEngine())
    with pytest.raises(NotImplementedError):
        hs.split_scan("ZZZZ")


def test_best_split_minimises_truncation_score():
    hs = HQSMPO(HardwareEfficient(nqubits=6, nlayers=2), max_bond_dimension=2)
    scan = hs.split_scan("ZZZZZZ")
    best = hs.best_split(scan=scan)
    assert best.truncation_score == min(point.truncation_score for point in scan)
    assert best == hs.best_split("ZZZZZZ")  # same result without a cached scan


def test_best_split_forwards_max_bond_dimension():
    # The object is untruncated, so any tail truncation must come from the
    # forwarded cap: picking the most truncated cut exposes it.
    hs = HQSMPO(HardwareEfficient(nqubits=6, nlayers=2))
    most_truncated = hs.best_split(
        "Z" * 6, key=lambda point: -point.result.truncation_l2, max_bond_dimension=1
    )
    assert most_truncated.result.truncation_l2 > 1e-6


def test_best_split_ties_go_to_shorter_head():
    # A constant key ties every cut, so the shortest head wins.
    hs = HQSMPO(CircuitAnsatz(qibo_circuit=small_entangled_circuit(4)))
    assert hs.best_split("ZZZZ", key=lambda point: 0.0).cut_index == 0
    assert hs.best_split("ZZZZ", cuts=[3, 1, 2], key=lambda point: 0.0).cut_index == 1


def test_best_split_custom_key():
    hs = HQSMPO(CircuitAnsatz(qibo_circuit=small_entangled_circuit(4)))
    n_rotations = len(hs._dressed_rotations())
    best = hs.best_split("ZZZZ", key=lambda point: -point.cut_index)
    assert best.cut_index == n_rotations


def test_best_split_needs_observable_or_scan():
    hs = HQSMPO(CircuitAnsatz(qibo_circuit=small_entangled_circuit(4)))
    with pytest.raises(ValueError):
        hs.best_split()
    with pytest.raises(ValueError):
        hs.best_split(scan=[])


def test_reference_scan_matches_looser_instance():
    # The reference is the scan an instance at twice the bond and the lower
    # cutoff gives; building it must leave this instance untouched.
    observable = {"ZZIIII": 0.7, "IXIYIZ": -1.2}
    ansatz = HardwareEfficient(nqubits=6, nlayers=2)
    hs = HQSMPO(ansatz, max_bond_dimension=2)
    engine, mps = hs.tn_engine, hs.original_circuit_mps
    reference = hs.reference_scan(observable, svd_cutoff=1e-13)

    looser = HQSMPO(
        ansatz, max_bond_dimension=4, tn_engine=QuimbEngine(svd_cutoff=1e-13)
    )
    for a, b in zip(reference, looser.split_scan(observable)):
        assert a.cut_index == b.cut_index
        assert a.result.value == pytest.approx(b.result.value, abs=1e-12)
    assert hs.max_bond_dimension == 2
    assert hs.tn_engine is engine and engine.svd_cutoff is None
    assert hs.original_circuit_mps is mps


def test_reference_scan_scales_tail_override_and_keeps_uncapped():
    hs = HQSMPO(HardwareEfficient(nqubits=6, nlayers=2))  # untruncated
    scan = hs.reference_scan("Z" * 6, cuts=[0], max_bond_dimension=1)
    direct = hs.split_scan("Z" * 6, cuts=[0], max_bond_dimension=2)
    assert scan[0].result.value == pytest.approx(direct[0].result.value, abs=1e-8)
    with pytest.raises(ValueError):
        hs.reference_scan("Z" * 6, bond_factor=0)


def test_best_split_reference_minimises_distance():
    observable = {"ZZIIII": 0.7, "IXIYIZ": -1.2}
    hs = HQSMPO(HardwareEfficient(nqubits=6, nlayers=2), max_bond_dimension=2)
    scan = hs.split_scan(observable)
    reference = hs.reference_scan(observable)
    distance = {
        a.cut_index: abs(a.result.value - b.result.value)
        for a, b in zip(scan, reference)
    }
    expected = min(distance, key=lambda k: (distance[k], k))

    assert hs.best_split(observable, reference=True).cut_index == expected
    assert hs.best_split(scan=scan, reference=reference).cut_index == expected


def test_best_split_reference_errors():
    observable = "ZZZZZZ"
    hs = HQSMPO(HardwareEfficient(nqubits=6, nlayers=2), max_bond_dimension=2)
    scan = hs.split_scan(observable)
    with pytest.raises(ValueError, match="not both"):
        hs.best_split(observable, key=lambda p: 0.0, reference=True)
    with pytest.raises(ValueError, match="misses"):
        hs.best_split(scan=scan, reference=hs.reference_scan(observable, cuts=[0]))
    with pytest.raises(ValueError, match="observable"):
        hs.best_split(scan=scan, reference=True)


def test_resynthesize_head_is_qibo_circuit():
    pytest.importorskip("rustiq")
    ansatz = CircuitAnsatz(qibo_circuit=small_entangled_circuit(4))
    hs = HQSMPO(ansatz)
    n_dressed = len(hs.magic_gates)

    resynth = hs.resynthesize_head(n_dressed)
    assert isinstance(resynth.circuit, Circuit)
    assert resynth.circuit.nqubits == hs.nqubits
    assert resynth.method == "rustiq"
    assert resynth.cut_index == n_dressed


def test_resynthesize_head_gate_counts_full_cut():
    pytest.importorskip("rustiq")

    ansatz = CircuitAnsatz(qibo_circuit=small_entangled_circuit(4))
    hs = HQSMPO(ansatz)
    n_dressed = len(hs.magic_gates)

    resynth = hs.resynthesize_head(n_dressed)
    assert resynth.n_gates >= resynth.n_two_qubit_gates >= 0


def test_resynthesize_head_is_cached():
    # Same cut, same rotations: the second call is served by the cache.
    _resynthesize.cache_clear()
    hs = HQSMPO(CircuitAnsatz(qibo_circuit=small_entangled_circuit(4)))
    first = hs.resynthesize_head(2)
    second = hs.resynthesize_head(2)
    assert _resynthesize.cache_info().hits == 1
    assert second.circuit.get_parameters() == first.circuit.get_parameters()
    assert second.residual_gates == first.residual_gates
    hs.resynthesize_head(3)
    assert _resynthesize.cache_info().misses == 2


def test_resynthesize_head_cache_follows_parameters():
    # New parameters give new dressed angles, hence a new key: no stale head.
    _resynthesize.cache_clear()
    hs = HQSMPO(
        CircuitAnsatz(qibo_circuit=small_entangled_circuit(4)),
        head_synthesis="cnot_ladder",
    )
    first = hs.resynthesize_head(2)
    hs.set_parameters([(theta + 0.1,) for (theta,) in hs.get_parameters()])
    second = hs.resynthesize_head(2)
    assert _resynthesize.cache_info().misses == 2
    assert second.circuit.get_parameters() != first.circuit.get_parameters()


def test_mutating_a_plan_circuit_leaves_the_cached_head_intact():
    # Plan circuits are head + basis measurement, and qibo's circuit addition
    # shares gate objects: changing a plan circuit must not reach the cache.
    hs = HQSMPO(
        CircuitAnsatz(qibo_circuit=small_entangled_circuit(4)),
        head_synthesis="cnot_ladder",
    )
    original = hs.resynthesize_head(2).circuit.get_parameters()
    assert original

    plan = hs.plan("ZZZZ", 2, method="pauli", n_shots=200, seed=0, out_folder=False)
    circuit = plan.circuits[0]
    circuit.set_parameters([(0.9,) for _ in circuit.get_parameters()])

    assert hs.resynthesize_head(2).circuit.get_parameters() == original


def test_resynthesize_head_returns_independent_objects():
    hs = HQSMPO(
        CircuitAnsatz(qibo_circuit=small_entangled_circuit(4)),
        head_synthesis="cnot_ladder",
    )
    first, second = hs.resynthesize_head(2), hs.resynthesize_head(2)
    assert first.circuit is not second.circuit
    assert first.residual_circuit is not second.residual_circuit
    assert hs.stab_engine.clifford_images(
        first.residual_circuit
    ) == hs.stab_engine.clifford_images(second.residual_circuit)


def test_resynthesize_head_cnot_ladder_fallback_has_identity_tail():
    ansatz = CircuitAnsatz(qibo_circuit=small_entangled_circuit(4))
    hs = HQSMPO(ansatz)
    n_dressed = len(hs.magic_gates)
    dressed = hs._dressed_rotations()

    head, residual_gates = CnotLadderSynthesis().synthesize(
        [p for p, _ in dressed], [a for _, a in dressed]
    )
    assert residual_gates == []
    assert len(head) > 0
    assert n_dressed > 0


# ---------------------------------------------------------------------------
# Broad coverage over the circuit-library ansatze
# ---------------------------------------------------------------------------
def _observables(n):
    """A spread of Pauli observables of length n, including Y-heavy ones."""
    return [
        "Z" * n,
        "X" * n,
        "Y" * n,  # odd/even #Y -- exercises the expval convention
        ("XYZ" * n)[:n],
        ("IY" * n)[:n],
        "Y" + "I" * (n - 1),  # single Y on qubit 0 (was the bug trigger)
        "I" * (n - 1) + "Y",
    ]


_LIBRARY_ANSATZE = [
    ("QFT", lambda: QFT(nqubits=4)),
    ("QFTPhaseKernel", lambda: QFTPhaseKernel(nqubits=4)),
    ("Grover", lambda: Grover(nqubits=3)),
    ("QPE", lambda: QPE(n_counting=3)),
    ("QAE", lambda: QAE(n_counting=3)),
    ("TrotterIsing", lambda: TrotterIsing(nqubits=4, n_steps=2)),
]


@pytest.mark.parametrize(
    "label,factory", _LIBRARY_ANSATZE, ids=[a[0] for a in _LIBRARY_ANSATZE]
)
def test_library_ansatze_simulation_matches_qibo(label, factory):
    ansatz = factory()
    hs = HQSMPO(ansatz)
    n = ansatz.nqubits
    n_dressed = len(hs.magic_gates)
    cuts = sorted({0, 1, n_dressed // 2, n_dressed - 1, n_dressed})

    for observable in _observables(n):
        reference = expectation_with_qibo(
            mpstab_ansatz=ansatz, observable_str=observable
        )
        # base HSMPO and every cut must agree with the statevector.
        assert np.allclose(
            hs.expectation(observable), reference, atol=1e-6
        ), f"[{label} base / {observable}]"
        for cut in cuts:
            simulated = hs.expectation_at_cut(
                observable, cut, method="simulation"
            ).value
            assert np.allclose(simulated, reference, atol=1e-6), (
                f"[{label} / {observable} / cut={cut}] "
                f"simulated={simulated:+.6f} reference={reference:+.6f}"
            )


@pytest.mark.parametrize("observable", ["XIX", "YIX"])
def test_long_clifford_t_tail_fold_is_exact(observable):
    # Folding the whole circuit (cut=0) meets exactly degenerate Gram spectra,
    # on which LAPACK's MRRR eigensolver returned non-orthogonal eigenvectors:
    # the fold then lost canonical form and the default SVD cutoff dropped
    # real weight (XIX gave -0.1222 instead of -0.125).
    ansatz = Grover(nqubits=3, marked_state=0, n_iterations=2)
    reference = expectation_with_qibo(mpstab_ansatz=ansatz, observable_str=observable)
    simulated = HQSMPO(ansatz).expectation_at_cut(observable, 0, method="simulation")
    assert np.allclose(simulated.value, reference, atol=1e-6)


@pytest.mark.parametrize("nqubits", [6, 8, 10])
def test_simulation_matches_qibo_more_qubits(nqubits):
    # Larger systems (statevector still tractable). We sweep cuts with modest
    # tails (cut_index >= n_dressed // 2): with no bond cap those folds are
    # analytically exact and cheap. The opposite extreme (cut=0, the *entire*
    # scrambled observable folded into a single MPO) needs exponentially large
    # bond and is the intended approximation regime -- it is exercised exactly at
    # small n by test_library_ansatze_simulation_matches_qibo instead.
    ansatz = TrotterIsing(nqubits=nqubits, n_steps=2)
    hs = HQSMPO(ansatz)
    n_dressed = len(hs.magic_gates)
    cuts = sorted({n_dressed // 2, n_dressed - 3, n_dressed - 1, n_dressed})

    for observable in ["Z" * nqubits, "Y" * nqubits, ("XYZ" * nqubits)[:nqubits]]:
        reference = expectation_with_qibo(
            mpstab_ansatz=ansatz, observable_str=observable
        )
        for cut in cuts:
            simulated = hs.expectation_at_cut(
                observable, cut, method="simulation"
            ).value
            assert np.allclose(simulated, reference, atol=1e-6), (
                f"[n={nqubits} / {observable} / cut={cut}] "
                f"simulated={simulated:+.6f} reference={reference:+.6f}"
            )


# ---------------------------------------------------------------------------
# Shot budget exactness (plan.allocate_shots_by_variance)
# ---------------------------------------------------------------------------


def _multi_group_coefficients():
    """
    Pauli strings chosen to QWC-group into several distinct settings (each
    pair below disagrees on a shared qubit, so none of them merge), with
    unequal weights so the Neyman allocation isn't trivially uniform.
    """
    return {"XIII": 3.0, "ZIII": 1.0, "IXII": 2.0, "IZII": 0.5, "IIXI": 1.5}


def test_allocate_shots_by_variance_respects_the_budget_exactly():
    plan = build_measurement_plan(_multi_group_coefficients())
    n_groups = len(plan.groups)
    assert n_groups > 1, "fixture must actually produce multiple QWC groups"

    for n_shots in (n_groups, n_groups + 1, n_groups + 7, 10_000, 10_007):
        shots = allocate_shots_by_variance(plan, n_shots)
        assert sum(shots) == n_shots, (n_shots, shots)
        assert all(s >= 1 for s in shots), shots


def test_allocate_shots_by_variance_raises_below_group_count():
    plan = build_measurement_plan(_multi_group_coefficients())
    n_groups = len(plan.groups)
    with pytest.raises(ValueError):
        allocate_shots_by_variance(plan, n_groups - 1)


def test_expectation_at_cut_pauli_respects_shot_budget():
    ansatz = HardwareEfficient(nqubits=4, nlayers=2)
    hs = HQSMPO(ansatz)
    cut_index = len(hs.magic_gates) // 2

    result = hs.expectation_at_cut(
        "XZIZ", cut_index, method="pauli", n_shots=257, seed=3, n_string_samples=50
    )
    assert result.n_shots == 257


# ---------------------------------------------------------------------------
# _real_coefficients (PauliSampling.build_plan's Hermiticity guard)
# ---------------------------------------------------------------------------


def test_real_coefficients_passes_through_real_values():
    pooled = {"XI": 1.5, "ZZ": -0.25 + 1e-12j}  # negligible float noise
    real = _real_coefficients(pooled)
    assert real == pytest.approx({"XI": 1.5, "ZZ": -0.25})
    assert all(isinstance(v, float) for v in real.values())


def test_real_coefficients_raises_on_non_negligible_imaginary_part():
    pooled = {"XI": 1.0, "ZZ": 0.5 + 0.3j}
    with pytest.raises(ValueError, match="ZZ"):
        _real_coefficients(pooled)


def test_real_coefficients_projects_when_truncated():
    pooled = {"XY": 0.5 - 2e-4j, "ZZ": -0.25 + 0j}
    real = _real_coefficients(pooled, check=False)
    assert real == {"XY": 0.5, "ZZ": -0.25}


def test_split_scan_light_cone_drops_unseen_rotations_from_the_head():
    """Rotations entangling qubits the observable never sees cancel exactly: with
    the light cone the head skips them and stays exact at bond 1, without it
    the head truncates their entanglement."""
    circuit = Circuit(4)
    circuit.add(gates.RX(0, theta=0.3))
    circuit.add(gates.H(2))
    circuit.add(gates.RY(2, theta=0.7))
    circuit.add(gates.CNOT(2, 3))
    circuit.add(gates.RX(3, theta=0.4))
    circuit.add(gates.RY(2, theta=-0.9))
    ansatz = CircuitAnsatz(qibo_circuit=circuit)
    hs = HQSMPO(ansatz, max_bond_dimension=1)
    exact = np.cos(0.3)
    assert hs.relevant_rotations("ZIII") == (0,)

    with_cone = hs.split_scan("ZIII", light_cone=True, max_bond_dimension=None)
    assert all(p.result.value == pytest.approx(exact, abs=1e-10) for p in with_cone)
    assert all(p.result.state_fidelity == pytest.approx(1.0) for p in with_cone)

    without = hs.split_scan("ZIII", light_cone=False, max_bond_dimension=None)
    assert without[-1].result.state_fidelity < 1 - 1e-3
    single = hs.expectation_at_cut(
        "ZIII", 4, method="simulation", max_bond_dimension=None
    )
    assert single.value == pytest.approx(without[-1].result.value, abs=1e-12)
    hs.light_cone = True
    single = hs.expectation_at_cut(
        "ZIII", 4, method="simulation", max_bond_dimension=None
    )
    assert single.value == pytest.approx(exact, abs=1e-10)


# --- split_profile -----------------------------------------------------------


def _dense_pauli_coefficients(arrays) -> np.ndarray:
    """All ``4**n`` Pauli coefficients of an exported MPO, labels ``IXYZ`` per
    site, qubit 0 the most significant digit."""
    train = mpo_to_pauli_mps(arrays)
    vector = train[0][:, 0, :]  # (4, right)
    for site in train[1:]:
        vector = np.einsum("ar,irs->ais", vector, site).reshape(-1, site.shape[2])
    return vector[:, 0]


def _log2_bond(arrays) -> float:
    return float(np.log2(max(max(a.shape[0], a.shape[1]) for a in arrays)))


@pytest.mark.parametrize("light_cone", [False, True])
@pytest.mark.parametrize(
    "ansatz",
    [HardwareEfficient(nqubits=6, nlayers=2), KickedIsing(nqubits=8, n_steps=3)],
    ids=["hardware_efficient", "kicked_ising"],
)
def test_split_profile_bounds_the_bonds_reached(ansatz, light_cone):
    # Untruncated, the head MPS and the tail MPO of every cut stay within the
    # profile's bounds.
    hs = HQSMPO(ansatz, light_cone=light_cone)
    n = hs.nqubits
    observable = "I" * (n // 2) + "Z" + "I" * (n - n // 2 - 1)
    rotations = hs._dressed_rotations()
    cone = set(hs.relevant_rotations(observable))
    for point in hs.split_profile(observable).cuts:
        head = [
            rotations[j] for j in range(point.cut_index) if not light_cone or j in cone
        ]
        mps = hs.initial_mps()
        hs._apply_rotations(mps, head)
        assert np.log2(hs.tn_engine.bond_dimension(mps)) <= point.head_bits
        operator, _ = hs.build_post_head_mpo(observable, point.cut_index, None)
        arrays = hs.tn_engine.operator_site_arrays(operator)
        assert _log2_bond(arrays) <= point.tail_bits


def test_split_profile_bounds_l1_and_weight_of_the_fold():
    observable = {"ZZII": 0.7, "IXIY": -1.2}
    hs = HQSMPO(CircuitAnsatz(qibo_circuit=small_entangled_circuit(4)))
    profile = hs.split_profile(observable)
    labels = np.array(np.meshgrid(*[range(4)] * 4, indexing="ij")).reshape(4, -1)
    weights = (labels != 0).sum(axis=0)
    for point in profile.cuts:
        l1, weight = 0.0, 0
        for pauli, coefficient in observable.items():
            operator, _ = hs.build_post_head_mpo(pauli, point.cut_index, None)
            c = _dense_pauli_coefficients(hs.tn_engine.operator_site_arrays(operator))
            l1 += abs(coefficient) * np.abs(c).sum()
            weight = max(weight, int(weights[np.abs(c) > 1e-10].max()))
        assert l1 <= point.tail_l1 + 1e-9
        assert weight <= point.tail_weight


def test_split_profile_single_t_gate():
    # One T-like rotation about Z, observable X: it anticommutes, so folding it
    # turns X into cos X + sin Y and the l1 norm grows by |cos| + |sin| = sqrt 2.
    circuit = Circuit(1)
    circuit.add(gates.RZ(0, theta=np.pi / 4))
    hs = HQSMPO(CircuitAnsatz(qibo_circuit=circuit))
    profile = hs.split_profile("X")
    first, last = profile.cuts
    assert first.tail_l1 == pytest.approx(np.sqrt(2))
    assert last.tail_l1 == pytest.approx(1.0)
    assert (first.tail_weight, last.tail_weight) == (1, 1)
    assert all(point.head_bits == point.tail_bits == 0 for point in profile.cuts)


def test_split_profile_endpoints():
    # cut K is an HSMPO: empty tail, the observable's own l1 norm. Cut 0 has an
    # empty head.
    observable = {"ZZIIII": 0.7, "IXIYIZ": -1.2, "XIIIIX": 0.4}
    hs = HQSMPO(HardwareEfficient(nqubits=6, nlayers=2))
    profile = hs.split_profile(observable)
    first, last = profile.cuts[0], profile.cuts[-1]
    assert first.cut_index == 0 and first.head_bits == 0
    assert last.cut_index == len(hs._dressed_rotations())
    assert last.tail_bits == 0
    assert last.tail_l1 == pytest.approx(2.3)
    assert first.tail_l1 >= last.tail_l1


def test_split_profile_constant_only_observable():
    hs = HQSMPO(CircuitAnsatz(qibo_circuit=small_entangled_circuit(4)))
    hamiltonian = SymbolicHamiltonian(2.0 + 0 * Z(0), nqubits=4)
    for point in hs.split_profile(hamiltonian).cuts:
        assert (point.tail_bits, point.tail_l1, point.tail_weight) == (0, 0.0, 0)


def test_split_profile_cuts_and_cap():
    hs = HQSMPO(HardwareEfficient(nqubits=6, nlayers=2), max_bond_dimension=8)
    profile = hs.split_profile("ZZZZZZ", cuts=[5, 0, 5, 3])
    assert [point.cut_index for point in profile.cuts] == [0, 3, 5]
    assert profile.cap_bits == pytest.approx(3.0)
    assert hs.split_profile("ZZZZZZ", max_bond_dimension=None).cap_bits is None
    assert hs.split_profile("ZZZZZZ", max_bond_dimension=2).cap_bits == 1.0
    with pytest.raises(ValueError):
        hs.split_profile("ZZZZZZ", cuts=[])
    with pytest.raises(ValueError):
        hs.split_profile("ZZZZZZ", cuts=[len(hs._dressed_rotations()) + 1])


def _point(k, head, tail):
    return CutProfile(
        cut_index=k, head_bits=head, tail_bits=tail, tail_l1=1.0, tail_weight=1
    )


def test_split_profile_window():
    # head grows, tail shrinks; they cross at 4 bits, above a 3-bit cap, while
    # the tail alone fits the cap from cut 2 on.
    points = (_point(0, 0, 8), _point(1, 2, 6), _point(2, 4, 3), _point(3, 5, 0))
    profile = SplitProfile(cuts=points, cap_bits=3.0)
    assert profile.classical_bits == 4
    assert profile.best_classical.cut_index == 2
    assert not profile.classically_exact
    assert tuple(point.cut_index for point in profile.hqsmpo_window) == (2, 3)


def test_split_profile_no_window_when_classically_exact():
    points = (_point(0, 0, 4), _point(1, 2, 2), _point(2, 4, 0))
    assert SplitProfile(cuts=points, cap_bits=2.0).classically_exact
    assert SplitProfile(cuts=points, cap_bits=2.0).hqsmpo_window == ()
    assert SplitProfile(cuts=points, cap_bits=None).hqsmpo_window == ()
    # ties go to the shorter head
    tied = (_point(0, 0, 2), _point(1, 2, 2))
    assert SplitProfile(cuts=tied, cap_bits=None).best_classical.cut_index == 0


def _mixed_clifford_circuit():
    """CNOT, SWAP and CZ, which the local frame splits, around magic gates."""
    circuit = Circuit(4)
    circuit.add(gates.H(0))
    circuit.add(gates.T(0))
    circuit.add(gates.CNOT(0, 1))
    circuit.add(gates.RX(1, theta=0.3))
    circuit.add(gates.CNOT(2, 1))
    circuit.add(gates.SWAP(2, 3))
    circuit.add(gates.T(3))
    circuit.add(gates.CZ(0, 3))
    circuit.add(gates.RY(2, theta=-0.7))
    circuit.add(gates.S(1))
    return circuit


_POSITION_ANSATZE = [
    lambda: CircuitAnsatz(qibo_circuit=_mixed_clifford_circuit()),
    lambda: HardwareEfficient(nqubits=4, nlayers=2),
    lambda: KickedIsing(nqubits=4, n_steps=2),
]


def _frame_prefix(partition, position):
    """The gates of ``partition`` with a position below ``position``, in circuit
    order: each magic gate goes right before the Clifford gate at its
    breakpoint."""
    circuit = Circuit(partition.clifford_circuit.nqubits)
    magic = list(zip(partition.magic_gates, partition.rotation_positions))
    queue = partition.clifford_circuit.queue
    k = 0
    for index in range(len(queue) + 1):
        while k < len(magic) and magic[k][0][0] == index:
            (_, gate), gate_position = magic[k]
            if gate_position < position:
                circuit.add(gate)
            k += 1
        if index < len(queue) and partition.clifford_positions[index] < position:
            circuit.add(queue[index])
    return circuit


@pytest.mark.parametrize("frame", ["full", "local"])
@pytest.mark.parametrize("make_ansatz", _POSITION_ANSATZE)
def test_frame_positions_cut_the_circuit_in_the_same_place(make_ansatz, frame):
    """In either frame, the gates before a position make the same state as the
    circuit's first gates, up to a global phase."""
    np.random.seed(3)
    ansatz = make_ansatz()
    hs = HQSMPO(ansatz)
    partition = hs._frame_partition(frame)
    queue = ansatz.circuit.queue
    assert partition.n_positions == len(queue)
    for position in range(len(queue) + 1):
        reference = Circuit(ansatz.nqubits)
        for gate in queue[:position]:
            reference.add(gate)
        expected = np.asarray(reference().state())
        got = np.asarray(_frame_prefix(partition, position)().state())
        assert abs(np.vdot(expected, got)) == pytest.approx(1.0, abs=1e-10), position


@pytest.mark.parametrize("make_ansatz", _POSITION_ANSATZE)
def test_cut_at_and_position_range_agree(make_ansatz):
    np.random.seed(5)
    hs = HQSMPO(make_ansatz())
    assert hs.cut_positions() == hs.cut_positions("full")
    assert len(hs.cut_positions("full")) == len(hs._dressed_rotations())
    assert hs.cut_positions("full") == tuple(
        breakpoint_index + j for j, (breakpoint_index, _) in enumerate(hs.magic_gates)
    )
    for frame in ("full", "local"):
        positions = hs.cut_positions(frame)
        n_positions = hs._frame_partition(frame).n_positions
        assert list(positions) == sorted(positions)
        assert hs.cut_at(0, frame) == 0
        assert hs.cut_at(n_positions, frame) == len(positions)
        for cut_index in sorted({hs.cut_at(p, frame) for p in range(n_positions + 1)}):
            first, last = hs.position_range(cut_index, frame)
            assert all(hs.cut_at(p, frame) == cut_index for p in range(first, last + 1))
            assert first == 0 or hs.cut_at(first - 1, frame) < cut_index
            assert last == n_positions or hs.cut_at(last + 1, frame) > cut_index


def test_local_frame_has_more_cuts_at_the_same_places():
    hs = HQSMPO(CircuitAnsatz(qibo_circuit=_mixed_clifford_circuit()))
    # 4 magic gates; each CNOT adds one RZZ, the SWAP three, the CZ one.
    assert len(hs.cut_positions("full")) == 4
    assert len(hs.cut_positions("local")) == 4 + 1 + 1 + 3 + 1
    # The SWAP is gate 5: its three rotations share that position.
    assert hs.cut_positions("local").count(5) == 3
    swap_first = hs.cut_positions("local").index(5)
    assert hs.position_range(swap_first, "local") == (5, 5)
    with pytest.raises(ValueError, match="same position"):
        hs.position_range(swap_first + 1, "local")
    # Before and after the SWAP, the two frames cut in the same places.
    assert hs.cut_at(5, "full") == hs.cut_at(6, "full") == 2


def test_local_instance_positions_match_a_full_instance():
    ansatz = CircuitAnsatz(qibo_circuit=_mixed_clifford_circuit())
    full, local = HQSMPO(ansatz), HQSMPO(ansatz, clifford_frame="local")
    assert local.cut_positions() == full.cut_positions("local")
    assert local.cut_positions("full") == full.cut_positions()
    assert local._frame_partition("local").magic_gates is local.magic_gates
    assert full._frame_partition("full").magic_gates is full.magic_gates
    assert len(local._dressed_rotations()) == len(local.cut_positions())


@pytest.mark.parametrize("position", [0, 3, 5, 6, 10])
def test_cuts_at_one_position_agree_across_frames(position):
    ansatz = CircuitAnsatz(qibo_circuit=_mixed_clifford_circuit())
    reference = expectation_with_qibo(mpstab_ansatz=ansatz, observable_str="ZXYZ")
    for frame in ("full", "local"):
        hs = HQSMPO(ansatz, clifford_frame=frame)
        value = hs.expectation_at_cut(
            "ZXYZ", hs.cut_at(position), method="simulation"
        ).value
        assert value == pytest.approx(reference, abs=1e-8)


def test_cut_positions_reject_bad_input():
    hs = HQSMPO(CircuitAnsatz(qibo_circuit=_mixed_clifford_circuit()))
    with pytest.raises(ValueError, match="Unknown frame"):
        hs.cut_positions("auto")
    with pytest.raises(ValueError, match="position must lie"):
        hs.cut_at(11)
    with pytest.raises(ValueError, match="position must lie"):
        hs.cut_at(-1)
    with pytest.raises(ValueError, match="cut_index must lie"):
        hs.position_range(5, "full")


def _scan_values(scan):
    return {(point.frame, point.cut_index): point.result for point in scan}


def test_split_scan_auto_scans_each_frame_on_its_own():
    ansatz = CircuitAnsatz(qibo_circuit=_mixed_clifford_circuit())
    hs = HQSMPO(ansatz)
    reference = expectation_with_qibo(mpstab_ansatz=ansatz, observable_str="ZXYZ")
    scan = hs.split_scan("ZXYZ", frame="auto")
    assert [point.frame for point in scan] == ["full"] * 5 + ["local"] * 11
    assert [point.cut_index for point in scan] == list(range(5)) + list(range(11))
    for point in scan:
        assert point.result.value == pytest.approx(reference, abs=1e-8)


@pytest.mark.parametrize("light_cone", [False, True])
def test_split_scan_in_the_other_frame_matches_an_instance_in_it(light_cone):
    np.random.seed(11)
    ansatz = HardwareEfficient(nqubits=6, nlayers=3)
    observable = "ZZIIXI"
    full = HQSMPO(ansatz, max_bond_dimension=4)
    local = HQSMPO(ansatz, max_bond_dimension=4, clifford_frame="local")
    for frame, mine, other in (("local", full, local), ("full", local, full)):
        got = _scan_values(
            mine.split_scan(
                observable, max_bond_dimension=4, light_cone=light_cone, frame=frame
            )
        )
        expected = _scan_values(
            other.split_scan(observable, max_bond_dimension=4, light_cone=light_cone)
        )
        assert got.keys() == expected.keys()
        for key, result in got.items():
            assert result.value == pytest.approx(expected[key].value, abs=1e-10)
            assert result.state_fidelity == pytest.approx(
                expected[key].state_fidelity, abs=1e-10
            )
            assert result.truncation_l2 == pytest.approx(
                expected[key].truncation_l2, abs=1e-10
            )


def test_split_scan_frame_defaults_to_clifford_frame():
    ansatz = CircuitAnsatz(qibo_circuit=_mixed_clifford_circuit())
    frames = lambda hs: {point.frame for point in hs.split_scan("ZIIZ")}  # noqa: E731
    assert frames(HQSMPO(ansatz)) == {"full"}
    assert frames(HQSMPO(ansatz, clifford_frame="local")) == {"local"}
    assert frames(HQSMPO(ansatz, clifford_frame="auto")) == {"full", "local"}


def test_split_scan_cuts_per_frame():
    hs = HQSMPO(CircuitAnsatz(qibo_circuit=_mixed_clifford_circuit()))
    scan = hs.split_scan("ZIIZ", cuts={"local": [7, 2, 2]}, frame="auto")
    assert [(point.frame, point.cut_index) for point in scan] == [
        ("local", 2),
        ("local", 7),
    ]
    scan = hs.split_scan("ZIIZ", cuts={"full": [1], "local": [3]}, frame="auto")
    assert [(point.frame, point.cut_index) for point in scan] == [
        ("full", 1),
        ("local", 3),
    ]
    with pytest.raises(ValueError, match="one frame"):
        hs.split_scan("ZIIZ", cuts=[1, 2], frame="auto")
    with pytest.raises(ValueError, match="covers"):
        hs.split_scan("ZIIZ", cuts={"local": [1]}, frame="full")
    with pytest.raises(ValueError, match="names no frame"):
        hs.split_scan("ZIIZ", cuts={}, frame="auto")
    with pytest.raises(ValueError, match="Unknown frame"):
        hs.split_scan("ZIIZ", frame="mixed")
    with pytest.raises(ValueError, match=r"cuts must lie in \[0, 10\]"):
        hs.split_scan("ZIIZ", cuts={"local": [11]}, frame="auto")


@pytest.mark.parametrize("reference", [False, True])
def test_best_split_auto_takes_the_best_over_both_frames(reference):
    np.random.seed(13)
    ansatz = HardwareEfficient(nqubits=6, nlayers=3)
    observable = "ZZIIXI"
    hs = HQSMPO(ansatz, max_bond_dimension=2)
    best = hs.best_split(observable, frame="auto", reference=reference)
    per_frame = [
        hs.best_split(observable, frame=frame, reference=reference)
        for frame in ("full", "local")
    ]
    if reference:
        references = {
            frame: _scan_values(hs.reference_scan(observable, frame=frame))
            for frame in ("full", "local")
        }
        key = lambda point: abs(  # noqa: E731
            point.result.value
            - references[point.frame][(point.frame, point.cut_index)].value
        )
    else:
        key = lambda point: point.truncation_score  # noqa: E731
    expected = min(
        per_frame,
        key=lambda point: (key(point), point.cut_index, point.frame != "full"),
    )
    assert (best.frame, best.cut_index) == (expected.frame, expected.cut_index)
    assert best.result.value == pytest.approx(expected.result.value, abs=1e-10)


def test_best_split_reference_must_cover_every_frame():
    hs = HQSMPO(CircuitAnsatz(qibo_circuit=_mixed_clifford_circuit()))
    scan = hs.split_scan("ZIIZ", frame="auto")
    with pytest.raises(ValueError, match="misses"):
        hs.best_split(scan=scan, reference=hs.reference_scan("ZIIZ", frame="full"))


def test_split_scan_other_frame_follows_new_parameters_and_settings():
    np.random.seed(17)
    ansatz = HardwareEfficient(nqubits=5, nlayers=2)
    hs = HQSMPO(ansatz, max_bond_dimension=2)
    hs.split_scan("ZIIIZ", frame="local")
    hs.set_parameters(np.random.uniform(-np.pi, np.pi, hs.nparams))
    hs.max_bond_dimension = 4
    got = _scan_values(hs.split_scan("ZIIIZ", frame="local"))
    expected = _scan_values(
        HQSMPO(ansatz, max_bond_dimension=4, clifford_frame="local").split_scan("ZIIIZ")
    )
    for key, result in got.items():
        assert result.value == pytest.approx(expected[key].value, abs=1e-10)


def _hardware_efficient_pair(bond=4):
    np.random.seed(19)
    ansatz = HardwareEfficient(nqubits=6, nlayers=3)
    return (
        HQSMPO(ansatz, max_bond_dimension=bond),
        HQSMPO(ansatz, max_bond_dimension=bond, clifford_frame="local"),
    )


def test_cut_methods_in_the_other_frame_match_an_instance_in_it():
    full, local = _hardware_efficient_pair()
    observable = "ZZIIXI"
    for frame, mine, other in (("local", full, local), ("full", local, full)):
        cut = len(other._dressed_rotations()) // 2
        assert mine.relevant_rotations(observable, frame=frame) == (
            other.relevant_rotations(observable)
        )
        got = mine.expectation_at_cut(observable, cut, method="simulation", frame=frame)
        expected = other.expectation_at_cut(observable, cut, method="simulation")
        assert got.value == pytest.approx(expected.value, abs=1e-10)
        assert got.state_fidelity == pytest.approx(expected.state_fidelity, abs=1e-10)

        truncation = mine.tail_truncation(observable, cut, frame=frame)
        expected_truncation = other.tail_truncation(observable, cut)
        assert truncation.fidelity_estimate == pytest.approx(
            expected_truncation.fidelity_estimate, abs=1e-10
        )
        assert truncation.relative_frobenius_error == pytest.approx(
            expected_truncation.relative_frobenius_error, abs=1e-10
        )

        head = mine.resynthesize_head(cut, synthesis="cnot_ladder", frame=frame)
        expected_head = other.resynthesize_head(cut, synthesis="cnot_ladder")
        assert head.frame == expected_head.frame == frame
        assert head.n_two_qubit_gates == expected_head.n_two_qubit_gates
        assert head.residual_gates == expected_head.residual_gates

        # The default simulator's shots are not seeded: compare the plans.
        plan = mine.plan(
            observable, cut, n_shots=2000, seed=5, out_folder=False, frame=frame
        )
        expected_plan = other.plan(
            observable, cut, n_shots=2000, seed=5, out_folder=False
        )
        assert len(plan.circuits) == len(expected_plan.circuits)
        for circuit, expected_circuit in zip(plan.circuits, expected_plan.circuits):
            assert np.allclose(circuit.unitary(), expected_circuit.unitary())
        assert plan.shots == expected_plan.shots
        assert plan.truncation_l2 == pytest.approx(expected_plan.truncation_l2)


def test_a_best_split_runs_in_its_own_frame():
    ansatz = CircuitAnsatz(qibo_circuit=_mixed_clifford_circuit())
    hs = HQSMPO(ansatz, clifford_frame="auto")
    reference = expectation_with_qibo(mpstab_ansatz=ansatz, observable_str="ZXYZ")
    for point in hs.split_scan("ZXYZ"):
        result = hs.expectation_at_cut(
            "ZXYZ",
            point.cut_index,
            method="pauli",
            n_shots=20000,
            seed=3,
            frame=point.frame,
        )
        assert result.value == pytest.approx(reference, abs=5 * result.stderr + 1e-9)


def test_cut_methods_reject_auto_frame():
    hs = HQSMPO(CircuitAnsatz(qibo_circuit=_mixed_clifford_circuit()))
    with pytest.raises(ValueError, match="for one cut"):
        hs.expectation_at_cut("ZIIZ", 1, method="simulation", frame="auto")
    with pytest.raises(ValueError, match="for one cut"):
        hs.resynthesize_head(1, frame="auto")


def test_split_profile_auto_profiles_each_frame_on_its_own():
    full, local = _hardware_efficient_pair(bond=2)
    observable = "ZZIIXI"
    profile = full.split_profile(observable, frame="auto")
    per_frame = {
        "full": full.split_profile(observable),
        "local": local.split_profile(observable),
    }
    assert profile.cuts == per_frame["full"].cuts + per_frame["local"].cuts
    assert {point.frame for point in per_frame["local"].cuts} == {"local"}
    assert profile.classical_bits == min(p.classical_bits for p in per_frame.values())
    assert profile.cap_bits == 1.0
    if not profile.classically_exact:
        assert profile.hqsmpo_window == tuple(
            point for point in profile.cuts if point.tail_bits <= 1.0
        )
    assert local.split_profile(observable, frame="full").cuts == (
        per_frame["full"].cuts
    )
    subset = full.split_profile(observable, cuts={"local": [0, 3]}, frame="auto")
    assert [(p.frame, p.cut_index) for p in subset.cuts] == [
        ("local", 0),
        ("local", 3),
    ]


def test_split_profile_best_classical_compares_frames():
    points = (
        CutProfile(0, 0, 6, 1.0, 2, frame="full"),
        CutProfile(1, 4, 4, 1.0, 2, frame="full"),
        CutProfile(0, 0, 6, 1.0, 2, frame="local"),
        CutProfile(2, 3, 2, 1.0, 2, frame="local"),
    )
    profile = SplitProfile(cuts=points, cap_bits=2.0)
    assert (profile.best_classical.frame, profile.best_classical.cut_index) == (
        "local",
        2,
    )
    assert profile.classical_bits == 3
    assert profile.hqsmpo_window == (points[3],)
