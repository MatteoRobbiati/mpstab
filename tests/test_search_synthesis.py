"""
Tests for the search side of head synthesis: suffix resynthesis and the
time-budgeted search (:mod:`mpstab.qpu.synthesis.search`), two-qubit block
consolidation (:mod:`mpstab.qpu.synthesis.blocks`), the single-qubit clean-up
(:func:`~mpstab.qpu.synthesis.optimize.push_single_qubit_cliffords`), the
structural cache of :class:`~mpstab.evolutors.hqsmpo.HQSMPO` heads and the
original-prefix heads under a light cone.

Every head is checked the same way: head then residual on ``|0...0>`` must
prepare the state of the rotations.
"""

import numpy as np
import pytest
from qibo import gates

from mpstab.evolutors.hqsmpo import HQSMPO, _resynthesize
from mpstab.models.ansatze import HardwareEfficient
from mpstab.qpu.synthesis import (
    CnotLadderSynthesis,
    ExtractionSynthesis,
    OriginalSynthesis,
    SearchSynthesis,
    count_two_qubit_gates,
    head_to_qibo_circuit,
)
from mpstab.qpu.synthesis.blocks import consolidate_blocks, minimum_cnots
from mpstab.qpu.synthesis.extraction import merge_rotations
from mpstab.qpu.synthesis.optimize import push_single_qubit_cliffords
from mpstab.qpu.synthesis.search import resynthesize_suffix, rotation_cuts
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
    search = SearchSynthesis(time_budget=0.5, beam_width=2, restarts=2, seed=seed)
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
        head_synthesis=SearchSynthesis(time_budget=0.3, beam_width=2, restarts=1),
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


@pytest.mark.parametrize("absorb", [True, False])
def test_original_heads_are_exact_at_every_cut(absorb):
    np.random.seed(5)
    hs = HQSMPO(
        HardwareEfficient(nqubits=4, nlayers=3),
        head_synthesis=OriginalSynthesis(absorb=absorb),
    )
    dressed = hs._dressed_rotations()
    for cut in (0, 3, len(hs.magic_gates) // 2, len(hs.magic_gates)):
        head = hs.resynthesize_head(cut)
        assert head.method == "original"
        exact = _exact([p for p, _ in dressed[:cut]], [a for _, a in dressed[:cut]], 4)
        state = np.asarray((head.circuit + head.residual_circuit)().state())
        assert abs(np.vdot(exact, state)) == pytest.approx(1.0, abs=1e-9)


def test_original_head_runs_the_circuit_gates_unless_absorbed():
    np.random.seed(6)
    ansatz = HardwareEfficient(nqubits=4, nlayers=2)
    cut = None
    heads = {}
    for absorb in (False, True):
        hs = HQSMPO(ansatz, head_synthesis=OriginalSynthesis(absorb=absorb))
        cut = len(hs.magic_gates)
        heads[absorb] = hs.resynthesize_head(cut)
    # Without absorb: the circuit's own two-qubit gates up to the last magic gate.
    position, two_qubit = 0, 0
    for breakpoint, _ in hs.magic_gates[:cut]:
        two_qubit += sum(
            len(g.qubits) == 2 for g in hs.clifford_circuit.queue[position:breakpoint]
        )
        position = max(position, breakpoint)
    assert heads[False].n_two_qubit_gates == two_qubit
    assert heads[True].n_two_qubit_gates <= heads[False].n_two_qubit_gates
    assert len(heads[True].circuit.queue) <= len(heads[False].circuit.queue)


@pytest.mark.parametrize("observable", ["ZIII", "IXZI"])
def test_light_cone_original_heads_are_exact(observable):
    np.random.seed(2)
    hs = HQSMPO(
        HardwareEfficient(nqubits=4, nlayers=3),
        head_synthesis="original",
        light_cone=True,
    )
    cut = len(hs.magic_gates)
    head = hs.resynthesize_head(cut, observable=observable)
    assert head.method == "original"
    folded, sign = hs.build_post_head_mpo(
        observable, cut, None, residual=head.residual_circuit
    )
    state = np.asarray(head.circuit().state())
    value = sign * float(np.real(state.conj() @ (folded.to_dense() @ state)))
    assert value == pytest.approx(hs.expectation(observable), abs=1e-9)


def test_original_head_is_forced_and_competes_in_a_list():
    np.random.seed(3)
    ansatz = HardwareEfficient(nqubits=4, nlayers=3)
    cut = None
    hs = HQSMPO(ansatz)
    cut = len(hs.magic_gates)
    original = hs.resynthesize_head(cut, synthesis="original")
    extraction = hs.resynthesize_head(cut, synthesis="extraction")
    both = hs.resynthesize_head(cut, synthesis=["original", "extraction"])
    assert original.method == "original"
    assert both.n_two_qubit_gates == min(
        original.n_two_qubit_gates, extraction.n_two_qubit_gates
    )


def test_original_synthesis_needs_the_circuit():
    with pytest.raises(TypeError, match="needs the circuit"):
        OriginalSynthesis().synthesize(["XZ"], [0.3], 2)
