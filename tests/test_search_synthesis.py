"""
Tests for the search side of head synthesis: suffix resynthesis and the
reproducible search (:mod:`mpstab.qpu.synthesis.search`), two-qubit block
consolidation (:mod:`mpstab.qpu.synthesis.blocks`), the single-qubit clean-up
(:func:`~mpstab.qpu.synthesis.optimize.push_single_qubit_cliffords`), the
structural cache of :class:`~mpstab.evolutors.hqsmpo.HQSMPO` heads and the
original-prefix heads under a light cone.

Every head is checked the same way: head then residual on ``|0...0>`` must
prepare the state of the rotations.
"""

import warnings

import numpy as np
import pytest
from qibo import gates
from utils import tv_fermion_rotations

from mpstab.evolutors.hqsmpo import HQSMPO, _resynthesize
from mpstab.gates import gate_matrix
from mpstab.models.ansatze import HardwareEfficient
from mpstab.pauli import pauli_light_cone
from mpstab.qpu.synthesis import (
    CnotLadderSynthesis,
    ExtractionSynthesis,
    SearchSynthesis,
    count_two_qubit_gates,
    head_to_qibo_circuit,
)
from mpstab.qpu.synthesis.blocks import consolidate_blocks, minimum_cnots
from mpstab.qpu.synthesis.extraction import merge_rotations
from mpstab.qpu.synthesis.optimize import (
    merge_diagonal_blocks,
    optimize_head,
    push_single_qubit_cliffords,
    push_trailing_cliffords,
)
from mpstab.qpu.synthesis.search import improve, resynthesize_suffix, rotation_cuts
from mpstab.qpu.synthesis.utils import SymbolicAngle, decisions_hold, record_decisions


def _random_rotations(nqubits, n_rotations, seed):
    rng = np.random.default_rng(seed)
    paulis = []
    while len(paulis) < n_rotations:
        pauli = "".join(rng.choice(list("IXYZ"), size=nqubits, p=[0.4, 0.2, 0.2, 0.2]))
        if pauli != "I" * nqubits:
            paulis.append(pauli)
    return paulis, [float(a) for a in rng.uniform(-np.pi, np.pi, size=n_rotations)]


def _state(gate_list, nqubits):
    return np.asarray(head_to_qibo_circuit(gate_list, nqubits)().state())


def _exact(paulis, angles, nqubits):
    head, residual = CnotLadderSynthesis().synthesize(paulis, angles, nqubits)
    return _state(head + residual, nqubits)


def _overlap(paulis, angles, head, residual, nqubits):
    return abs(
        np.vdot(_exact(paulis, angles, nqubits), _state(head + residual, nqubits))
    )


def _unitary(gate_list, nqubits):
    return np.asarray(head_to_qibo_circuit(gate_list, nqubits).unitary())


def _same_unitary(first, second):
    """Equal up to a global phase."""
    overlap = abs(np.trace(first.conj().T @ second)) / first.shape[0]
    return overlap == pytest.approx(1.0, abs=1e-9)


@pytest.mark.parametrize("seed", range(4))
def test_every_suffix_resynthesis_is_exact(seed):
    paulis, angles = _random_rotations(5, 14, seed)
    head, residual = ExtractionSynthesis(restarts=1).synthesize(paulis, angles)
    for start in rotation_cuts(head) + [len(head) // 2, len(head)]:
        new_head, new_residual = resynthesize_suffix(
            head, residual, start, 5, restarts=0, seed=seed
        )
        assert _overlap(paulis, angles, new_head, new_residual, 5) == pytest.approx(
            1.0, abs=1e-9
        )


@pytest.mark.parametrize("seed", range(3))
def test_search_is_exact_and_never_worse_than_extraction(seed):
    paulis, angles = _random_rotations(5, 16, seed)
    search = SearchSynthesis(iterations=20, beam_width=2, restarts=2, seed=seed)
    head, residual = search.synthesize(paulis, angles)
    assert _overlap(paulis, angles, head, residual, 5) == pytest.approx(1.0, abs=1e-9)
    plain, _ = ExtractionSynthesis(restarts=2, seed=seed).synthesize(paulis, angles)
    assert count_two_qubit_gates(head) <= count_two_qubit_gates(plain)


def test_beam_search_is_exact():
    paulis, angles = _random_rotations(5, 14, seed=11)
    head, residual = ExtractionSynthesis(beam_width=3, restarts=0).synthesize(
        paulis, angles
    )
    assert _overlap(paulis, angles, head, residual, 5) == pytest.approx(1.0, abs=1e-9)


def test_minimum_cnots():
    def unitary(gate_list):
        return np.asarray(head_to_qibo_circuit(gate_list, 2).unitary())

    assert minimum_cnots(unitary([("H", [0]), ("RZ", [1], 0.3)])) == 0
    assert minimum_cnots(unitary([("CNOT", [0, 1]), ("RX", [0], 0.2)])) == 1
    rzz = [("CNOT", [0, 1]), ("RZ", [1], 0.4), ("CNOT", [0, 1])]
    assert minimum_cnots(unitary(rzz)) == 2
    # a Haar-random two-qubit unitary needs three
    rng = np.random.default_rng(0)
    q, r = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))
    assert minimum_cnots(q * (np.diag(r) / np.abs(np.diag(r)))) == 3


def test_minimum_cnots_of_swap_like_blocks():
    # gamma(SWAP) is a multiple of the identity, but not +-1: three CNOTs
    swap = [("CNOT", [0, 1]), ("CNOT", [1, 0]), ("CNOT", [0, 1])]
    unitary = np.asarray(head_to_qibo_circuit(swap, 2).unitary())
    assert minimum_cnots(unitary) == 3
    assert minimum_cnots(1j * unitary) == 3
    local = np.kron(gate_matrix(gates.H(0)), gate_matrix(gates.RX(0, 0.3)))
    assert minimum_cnots(local @ unitary @ local) == 3
    assert minimum_cnots(1j * local) == 0


def test_consolidate_blocks_is_exact_and_shorter():
    rng = np.random.default_rng(0)
    head = []
    for _ in range(4):  # six CNOTs on (0, 1): a unitary needing at most three
        head += [("CNOT", [0, 1]), ("RY", [0], float(rng.uniform(-3, 3)))]
        head += [("RZ", [1], float(rng.uniform(-3, 3))), ("CNOT", [1, 0])]
        head += [("RX", [2], 0.3), ("CNOT", [2, 3])]
    new = consolidate_blocks(head)
    before = _state(head, 4)
    assert abs(np.vdot(before, _state(new, 4))) == pytest.approx(1.0, abs=1e-9)
    assert count_two_qubit_gates(new) < count_two_qubit_gates(head)


def test_push_single_qubit_cliffords_is_exact():
    paulis, angles = _random_rotations(4, 10, seed=5)
    head, residual = CnotLadderSynthesis().synthesize(paulis, angles)
    pushed, new_residual = push_single_qubit_cliffords(head, residual)
    assert _overlap(paulis, angles, pushed, new_residual, 4) == pytest.approx(
        1.0, abs=1e-9
    )
    single = [g for g in pushed if len(g) == 2 and len(g[1]) == 1]
    assert len(single) < sum(1 for g in head if len(g) == 2 and len(g[1]) == 1)


@pytest.mark.parametrize(
    "middle",
    [[], [("S", [1])], [("Z", [1])], [("Sd", [1])], [("S", [1]), ("Z", [1])]],
)
def test_merge_diagonal_blocks_keeps_the_unitary(middle):
    def unitary(gate_list):
        return np.asarray(head_to_qibo_circuit(gate_list, 3).unitary())

    head = [("H", [0]), ("RY", [1], 0.4), ("CNOT", [0, 1]), *middle]
    head += [("RZ", [0], 0.3), ("RX", [2], 0.2), ("CNOT", [0, 1]), ("RX", [1], 0.7)]
    merged = merge_diagonal_blocks(head)
    before, after = unitary(head), unitary(merged)
    phase = np.vdot(after.ravel(), before.ravel()) / 8
    assert abs(phase) == pytest.approx(1.0, abs=1e-12)
    assert np.allclose(after * phase, before, atol=1e-12)
    assert count_two_qubit_gates(merged) == (
        1 if sum({"S": 1, "Z": 2, "Sd": 3}[g[0]] for g in middle) % 2 else 0
    )


def test_trailing_cliffords_leave_a_commuting_layer_to_the_light_cone():
    """
    A kicked-Ising chain whose only rotations near the end are on the last two
    qubits: of the layer of ZZ bonds, written as CNOT, Sd, CNOT, only the bond
    touching them stays, as one CZ.
    """
    n = 6
    head = [g for q in (4, 5) for g in (("H", [q]), ("RZ", [q], 0.4), ("H", [q]))]
    for q in range(n - 1):
        head += [("CNOT", [q, q + 1]), ("Sd", [q + 1]), ("CNOT", [q, q + 1])]
    head += [("H", [5]), ("RZ", [5], 0.3), ("H", [5])]
    new_head, residual = optimize_head(head, [])
    assert count_two_qubit_gates(new_head) == 1
    assert abs(
        np.vdot(_state(head, n), _state(new_head + residual, n))
    ) == pytest.approx(1.0, abs=1e-9)


def test_push_trailing_cliffords_passes_commuting_gates():
    head = [("H", [q]) for q in range(4)]
    head += [("CZ", [0, 1]), ("CZ", [1, 2]), ("CZ", [2, 3]), ("RX", [3], 0.4)]
    kept, residual = push_trailing_cliffords(head, [])
    assert [g[0] for g in kept if len(g[1]) == 2] == ["CZ"]
    assert abs(np.vdot(_state(head, 4), _state(kept + residual, 4))) == pytest.approx(
        1.0, abs=1e-9
    )


def test_decisions_on_symbolic_angles():
    """Opposite angles about one axis cancel only while they stay opposite."""
    symbolic = [SymbolicAngle(0.3, ((0, 1),)), SymbolicAngle(-0.3, ((1, 1),))]
    with record_decisions() as decisions:
        codes, _, _ = merge_rotations(["XZ", "XZ"], symbolic, 2)
    assert len(codes) == 0
    assert decisions_hold(decisions, [0.5, -0.5])
    assert not decisions_hold(decisions, [0.5, -0.4])


def test_structural_cache_follows_tied_angles():
    """
    Opposite angles about one axis cancel, and the head built then has no
    rotation for them; it is not reused once new parameters break the tie.
    """
    from qibo import Circuit

    circuit = Circuit(2)
    circuit.add(gates.H(0))
    circuit.add(gates.CNOT(0, 1))
    circuit.add(gates.RZ(1, theta=0.3))
    circuit.add(gates.RX(0, theta=0.9))
    circuit.add(gates.RZ(1, theta=-0.3))
    _resynthesize.cache_clear()
    hs = HQSMPO(circuit, head_synthesis="extraction")
    cut = len(hs.magic_gates)
    hs.resynthesize_head(cut)
    hs.set_parameters([(0.3,), (0.9,), (-0.2,)])
    head = hs.resynthesize_head(cut)
    assert _resynthesize.cache_info().misses == 2
    dressed = hs._dressed_rotations()
    exact = _exact([p for p, _ in dressed], [a for _, a in dressed], 2)
    state = np.asarray((head.circuit + head.residual_circuit)().state())
    assert abs(np.vdot(exact, state)) == pytest.approx(1.0, abs=1e-9)
    hs.set_parameters([(0.5,), (0.1,), (-0.5,)])  # the tie again: reused
    hs.resynthesize_head(cut)
    assert _resynthesize.cache_info().hits == 1


@pytest.mark.parametrize("observable", ["ZIII", "IXZI"])
def test_light_cone_heads_with_the_original_prefix_are_exact(observable):
    np.random.seed(2)
    hs = HQSMPO(HardwareEfficient(nqubits=4, nlayers=3), light_cone=True)
    cut = len(hs.magic_gates)
    head = hs.resynthesize_head(cut, observable=observable)
    folded, sign = hs.build_post_head_mpo(
        observable, cut, None, residual=head.residual_circuit
    )
    state = np.asarray(head.circuit().state())
    value = sign * float(np.real(state.conj() @ (folded.to_dense() @ state)))
    assert value == pytest.approx(hs.expectation(observable), abs=1e-9)


def test_search_heads_through_hqsmpo_are_exact_and_cached():
    _resynthesize.cache_clear()
    np.random.seed(4)
    hs = HQSMPO(
        HardwareEfficient(nqubits=4, nlayers=3),
        head_synthesis=SearchSynthesis(iterations=10, beam_width=2, restarts=1),
    )
    cut = len(hs.magic_gates)
    for _ in range(2):
        head = hs.resynthesize_head(cut)
        dressed = hs._dressed_rotations()
        exact = _exact([p for p, _ in dressed], [a for _, a in dressed], 4)
        state = np.asarray((head.circuit + head.residual_circuit)().state())
        assert abs(np.vdot(exact, state)) == pytest.approx(1.0, abs=1e-9)
        assert head.n_two_qubit_gates == sum(
            len(g.qubits) == 2 for g in head.circuit.queue
        )
        hs.set_parameters([(t + 0.2,) for (t,) in hs.get_parameters()])
    assert _resynthesize.cache_info().hits == 1


def test_rzz_magic_gates_in_the_original_prefix():
    """An original prefix with RZZ magic gates (written as CNOT RZ CNOT)."""
    from qibo import Circuit

    circuit = Circuit(3)
    for q in range(3):
        circuit.add(gates.H(q))
    circuit.add(gates.RZZ(0, 1, theta=0.37))
    circuit.add(gates.CNOT(1, 2))
    circuit.add(gates.RZZ(1, 2, theta=-0.61))
    circuit.add(gates.RX(0, theta=0.8))
    hs = HQSMPO(circuit)
    cut = len(hs.magic_gates)
    head = hs.resynthesize_head(cut)
    dressed = hs._dressed_rotations()
    exact = _exact([p for p, _ in dressed], [a for _, a in dressed], 3)
    state = np.asarray((head.circuit + head.residual_circuit)().state())
    assert abs(np.vdot(exact, state)) == pytest.approx(1.0, abs=1e-9)


# ---------------------------------------------------------------------------
# Unknown input state, reproducible search, trials, zero-cost removal
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "synthesis",
    [
        ExtractionSynthesis(state_aware=False),
        ExtractionSynthesis(state_aware=False, beam_width=2),
        SearchSynthesis(iterations=10, beam_width=2, restarts=1, state_aware=False),
    ],
)
@pytest.mark.parametrize("seed", range(3))
def test_unaware_heads_keep_the_unitary(synthesis, seed):
    # With nothing known of the input, head then residual is the unitary of
    # the rotations, so the head is valid on any input state.
    paulis, angles = _random_rotations(4, 12, seed)
    head, residual = synthesis.synthesize(paulis, angles)
    exact_head, exact_residual = CnotLadderSynthesis().synthesize(paulis, angles, 4)
    assert _same_unitary(
        _unitary(exact_head + exact_residual, 4), _unitary(head + residual, 4)
    )


def test_unaware_original_prefix_heads_keep_the_unitary():
    _resynthesize.cache_clear()
    np.random.seed(2)
    hs = HQSMPO(
        HardwareEfficient(nqubits=4, nlayers=2),
        head_synthesis=ExtractionSynthesis(state_aware=False),
    )
    dressed = hs._dressed_rotations()
    for cut in (len(dressed) // 2, len(dressed)):
        head = hs.resynthesize_head(cut)
        exact_head, exact_residual = CnotLadderSynthesis().synthesize(
            [p for p, _ in dressed[:cut]], [a for _, a in dressed[:cut]], 4
        )
        assert _same_unitary(
            _unitary(exact_head + exact_residual, 4),
            np.asarray((head.circuit + head.residual_circuit).unitary()),
        )


def test_state_aware_heads_are_never_longer():
    paulis, angles = _random_rotations(6, 30, seed=5)
    aware, _ = ExtractionSynthesis().synthesize(paulis, angles)
    unaware, _ = ExtractionSynthesis(state_aware=False).synthesize(paulis, angles)
    assert count_two_qubit_gates(aware) <= count_two_qubit_gates(unaware)


def test_search_is_reproducible():
    paulis, angles = _random_rotations(6, 30, seed=7)
    search = SearchSynthesis(iterations=15, beam_width=2, restarts=2, seed=3)
    first = search.synthesize(paulis, angles)
    second = search.synthesize(paulis, angles)
    assert first == second


def test_search_time_budget_warns():
    paulis, angles = _random_rotations(6, 30, seed=7)
    head, residual = ExtractionSynthesis(restarts=0).synthesize(paulis, angles)
    with pytest.warns(UserWarning, match="not reproducible"):
        improve(head, residual, 6, iterations=10**6, time_budget=0.05)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        improve(head, residual, 6, iterations=2, time_budget=60)


def test_search_trials_report_their_spread():
    _resynthesize.cache_clear()
    np.random.seed(3)
    hs = HQSMPO(
        HardwareEfficient(nqubits=5, nlayers=3),
        head_synthesis=SearchSynthesis(
            iterations=8, beam_width=0, restarts=1, trials=3
        ),
        original_prefix=False,
    )
    head = hs.resynthesize_head(len(hs.magic_gates))
    assert len(head.trials) == 3
    low, middle, high = head.spread
    assert low == min(head.trials) and high == max(head.trials) and low <= middle
    one = SearchSynthesis(iterations=8, beam_width=0, restarts=1, trials=1)
    assert len(hs.resynthesize_head(len(hs.magic_gates), synthesis=one).trials) == 1
    plain = hs.resynthesize_head(len(hs.magic_gates), synthesis="extraction")
    assert plain.trials == (plain.n_two_qubit_gates,)


def test_removing_a_free_rotation_moves_the_head_little():
    # Regression guard on the greedy's instability. A rotation of weight one
    # costs no two-qubit gate, yet removing it changes the rest of the
    # extraction. On t-V fermions 3x3, three steps (98 two-qubit gates), the
    # thirteen removals cost 0 to 8 more gates on 2026-12-11, never fewer.
    rotations, observable, n = tv_fermion_rotations(3, 3)
    keep = pauli_light_cone([p for p, _ in rotations], [observable], n)
    cone = [rotations[int(k)] for k in keep]

    def gates_of(chain):
        keep = pauli_light_cone([p for p, _ in chain], [observable], n)
        chain = [chain[int(k)] for k in keep]
        head, _ = ExtractionSynthesis().synthesize(
            [p for p, _ in chain], [a for _, a in chain], n
        )
        return count_two_qubit_gates(head)

    full = gates_of(cone)
    weight_one = [j for j, (p, _) in enumerate(cone) if len(p.replace("I", "")) == 1]
    changes = [gates_of(cone[:j] + cone[j + 1 :]) - full for j in weight_one]
    assert len(changes) == 13
    assert max(abs(change) for change in changes) <= 8
