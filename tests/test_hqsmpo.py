import numpy as np
import pytest
from qibo import Circuit
from utils import expectation_with_qibo, small_entangled_circuit

from mpstab.engines import QuimbEngine
from mpstab.evolutors.hqsmpo import HQSMPO, _resynthesize
from mpstab.models.ansatze import (
    QAE,
    QFT,
    QPE,
    CircuitAnsatz,
    Grover,
    HardwareEfficient,
    HardwareEfficientBrickwork,
    QFTPhaseKernel,
    TrotterIsing,
)
from mpstab.qpu.measurement.pauli import (
    _real_coefficients,
    allocate_shots_by_variance,
    build_measurement_plan,
)
from mpstab.qpu.synthesis import CnotLadderSynthesis, head_to_qibo_circuit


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
    # An aggressive SVD cutoff with no bond cap truncates the fold: the plan
    # must not run the Hermiticity check there, which is meant for exact folds.
    # Each conjugation is truncated once, on R^dag O R itself, so the
    # anti-Hermitian part the truncation leaves stays at rounding level here
    # (degenerate singular values can still leave one, which the plan projects
    # out, see test_real_coefficients_projects_when_truncated).
    n = 4
    ansatz = TrotterIsing(nqubits=n, n_steps=3, dt=0.2)
    hs = HQSMPO(ansatz, max_bond_dimension=None)
    hs.set_engines(tn_engine=QuimbEngine(svd_cutoff=1e-2))
    result = hs.expectation_at_cut(
        _ising_hamiltonian(n), 0, method="pauli", n_shots=100, seed=1
    )
    assert result.bond_truncation_l2 > 0.0
    assert result.antihermitian_l2 < 1e-8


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


def test_resynthesize_head_is_qibo_circuit():
    pytest.importorskip("rustiq")
    ansatz = CircuitAnsatz(qibo_circuit=small_entangled_circuit(4))
    hs = HQSMPO(ansatz, head_synthesis="rustiq", original_prefix=False)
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


@pytest.mark.parametrize("synthesis", ["cnot_ladder", "extraction", "rustiq"])
def test_resynthesize_head_cache_follows_parameters(synthesis):
    # New parameters keep the structure: the head is reused, at the new angles,
    # and is exact there.
    if synthesis == "rustiq":
        pytest.importorskip("rustiq")
    _resynthesize.cache_clear()
    hs = HQSMPO(
        CircuitAnsatz(qibo_circuit=small_entangled_circuit(4)),
        head_synthesis=synthesis,
    )
    cut = len(hs.magic_gates)
    first = hs.resynthesize_head(cut)
    hs.set_parameters([(theta + 0.1,) for (theta,) in hs.get_parameters()])
    second = hs.resynthesize_head(cut)
    assert _resynthesize.cache_info().misses == 1
    assert _resynthesize.cache_info().hits == 1
    assert second.circuit.get_parameters() != first.circuit.get_parameters()

    dressed = hs._dressed_rotations()
    exact, _ = CnotLadderSynthesis().synthesize(
        [pauli for pauli, _ in dressed], [angle for _, angle in dressed], 4
    )
    state = (second.circuit + second.residual_circuit)().state()
    reference = head_to_qibo_circuit(exact, 4)().state()
    assert abs(np.vdot(reference, state)) == pytest.approx(1.0, abs=1e-9)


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


def _light_cone_model(max_bond_dimension, light_cone):
    np.random.seed(0)
    circuit = HardwareEfficientBrickwork(nqubits=6, nlayers=2).circuit
    return HQSMPO(
        circuit,
        max_bond_dimension=max_bond_dimension,
        progress=False,
        light_cone=light_cone,
    )


@pytest.mark.parametrize("observable", ["IIIZII", {"ZZIIII": 1.0, "IIIIXY": -0.4}])
def test_simulation_head_follows_the_light_cone(observable):
    # With light_cone the classical head skips the rotations no term can see,
    # as each term's tail does: exact without truncation, and under truncation
    # it spares their truncation only.
    model = _light_cone_model(2, light_cone=True)
    full = _light_cone_model(2, light_cone=False)
    cone = model.relevant_rotations(observable)
    assert len(cone) < len(model._dressed_rotations())
    rotations = model._dressed_rotations()
    for cut in (10, 25, 40):
        result = model.expectation_at_cut(observable, cut, method="simulation")
        head = model._head_state_mps([rotations[i] for i in cone if i < cut])
        assert result.state_fidelity == pytest.approx(
            float(np.real(model.tn_engine.squared_norm(head))), abs=1e-12
        )
        assert result.state_fidelity >= (
            full.expectation_at_cut(observable, cut, method="simulation").state_fidelity
            - 1e-12
        )
    for cut in (10, 25, 40):
        exact = _light_cone_model(64, light_cone=True).expectation_at_cut(
            observable, cut, method="simulation"
        )
        reference = _light_cone_model(64, light_cone=False).expectation_at_cut(
            observable, cut, method="simulation"
        )
        assert exact.value == pytest.approx(reference.value, abs=1e-10)
