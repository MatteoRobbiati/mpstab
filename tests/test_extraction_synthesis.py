"""
Tests for the Clifford-extraction head synthesis
(:class:`mpstab.qpu.synthesis.extraction.ExtractionSynthesis`).

The head and its residual must together be the product of the rotations, on
random Pauli strings and for every strategy and connectivity; and the
expectation values measured from an extraction head must agree with the
classical contraction of the same split, as they do for the other syntheses.
"""

import networkx as nx
import numpy as np
import pytest
from qibo import gates

from mpstab.evolutors.hqsmpo import HQSMPO
from mpstab.models.ansatze import HardwareEfficient, ParametricKickedIsing
from mpstab.pauli import pauli_matrix
from mpstab.qpu.synthesis import (
    CnotLadderSynthesis,
    ExtractionSynthesis,
    SearchSynthesis,
    count_two_qubit_gates,
    head_to_qibo_circuit,
)
from mpstab.qpu.synthesis import utils as utils_module
from mpstab.qpu.synthesis.extraction import (
    connectivity_distances,
    connectivity_edges,
    extract,
    merge_rotations,
)
from mpstab.qpu.synthesis.utils import (
    CLIFFORD_GATES,
    PauliImage,
    SymbolicAngle,
    evaluate_angle,
)


def _random_rotations(nqubits, n_rotations, seed):
    rng = np.random.default_rng(seed)
    paulis = []
    while len(paulis) < n_rotations:
        pauli = "".join(rng.choice(list("IXYZ"), size=nqubits, p=[0.4, 0.2, 0.2, 0.2]))
        if pauli != "I" * nqubits:
            paulis.append(pauli)
    return paulis, [float(a) for a in rng.uniform(-np.pi, np.pi, size=n_rotations)]


def _state(gates, nqubits):
    return np.asarray(head_to_qibo_circuit(gates, nqubits)().state())


def _overlap_with_rotations(paulis, angles, head, residual_gates):
    """|<exact product of the rotations | residual . head>| on |0...0>."""
    nqubits = len(paulis[0])
    exact, exact_residual = CnotLadderSynthesis().synthesize(paulis, angles)
    return abs(
        np.vdot(
            _state(exact + exact_residual, nqubits),
            _state(head + residual_gates, nqubits),
        )
    )


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize(
    "connectivity",
    [
        None,
        "line",
        [(0, 1), (1, 2), (2, 3), (3, 4), (4, 0), (2, 5)],
        nx.star_graph(5),
        nx.convert_node_labels_to_integers(nx.grid_2d_graph(2, 3)),
        {0: [1, 2], 1: [3], 2: [4], 4: [5]},
    ],
)
def test_head_and_residual_are_the_rotations(seed, connectivity):
    paulis, angles = _random_rotations(6, 14, seed)
    head, residual = ExtractionSynthesis(connectivity=connectivity).synthesize(
        paulis, angles
    )
    assert _overlap_with_rotations(paulis, angles, head, residual) == pytest.approx(
        1.0, abs=1e-9
    )


@pytest.mark.parametrize("seed", range(6))
@pytest.mark.parametrize("restarts", [0, 3])
def test_exact_with_clifford_angles_and_repeated_axes(seed, restarts):
    """Clifford angles go to the residual, repeated axes merge: still exact."""
    paulis, angles = _random_rotations(5, 16, seed)
    rng = np.random.default_rng(seed)
    for i in range(1, len(paulis), 3):
        paulis[i] = paulis[i - 1]
    for i in range(0, len(paulis), 4):
        angles[i] = float(rng.integers(-4, 5)) * np.pi / 2
    head, residual = ExtractionSynthesis(restarts=restarts, seed=seed).synthesize(
        paulis, angles
    )
    assert _overlap_with_rotations(paulis, angles, head, residual) == pytest.approx(
        1.0, abs=1e-9
    )


def test_merge_rotations():
    codes, angles, turns = merge_rotations(
        ["XZ", "IZ", "XZ", "IX", "XZ"], [0.1, 0.2, 0.3, 0.4, 0.5], 2
    )
    # the second XZ meets the first past IZ, which commutes with it; the third
    # is blocked by IX, which does not
    assert codes.tolist() == [[1, 2], [0, 2], [0, 1], [1, 2]]
    assert np.allclose(angles, [0.4, 0.2, 0.4, 0.5])
    assert turns == [None] * 4
    # two quarter turns make a Pauli, four the identity: a global phase
    codes, angles, turns = merge_rotations(["XX", "XX"], [np.pi / 2, np.pi / 2], 2)
    assert turns == [2]
    codes, angles, turns = merge_rotations(["XX", "XX"], [np.pi, np.pi], 2)
    assert len(codes) == 0


def test_symbolic_angles_evaluate_to_the_head_at_other_angles():
    """A head built on symbolic angles is the head of any other generic angles."""
    paulis, angles = _random_rotations(5, 14, seed=4)
    symbolic = [SymbolicAngle(a, ((i, 1),)) for i, a in enumerate(angles)]
    head, residual = ExtractionSynthesis(restarts=2).synthesize(paulis, symbolic)
    other = [a + 0.37 * (i % 3 - 1) for i, a in enumerate(angles)]
    evaluated = [
        (g[0], g[1], evaluate_angle(g[2], other)) if len(g) == 3 else g for g in head
    ]
    assert _overlap_with_rotations(paulis, other, evaluated, residual) == pytest.approx(
        1.0, abs=1e-9
    )


def test_rotations_on_zero_cost_nothing():
    """Z strings on |0...0> are phases; one X string needs no CNOT on |0...0>."""
    head, _ = ExtractionSynthesis().synthesize(["ZZZ", "XXX"], [0.3, 0.7])
    assert count_two_qubit_gates(head) == 0
    assert [gate[0] for gate in head if len(gate) == 3] == ["RX"]


def test_a_path_of_xx_rotations_on_zero_is_free():
    paulis = ["XXII", "IXXI", "IIXX"]
    head, residual = ExtractionSynthesis().synthesize(paulis, [0.3, 0.5, 0.7])
    assert count_two_qubit_gates(head) == 0
    assert _overlap_with_rotations(paulis, [0.3, 0.5, 0.7], head, residual) == (
        pytest.approx(1.0, abs=1e-9)
    )


def test_one_rotation_per_pauli_and_fewer_cnots_than_the_ladder():
    paulis, angles = _random_rotations(6, 20, seed=3)
    head, _ = ExtractionSynthesis().synthesize(paulis, angles)
    ladder, _ = CnotLadderSynthesis().synthesize(paulis, angles)
    assert sum(1 for gate in head if len(gate) == 3) <= len(paulis)
    # w - 1 CNOTs per weight-w rotation instead of 2 * (w - 1)
    assert count_two_qubit_gates(head) <= count_two_qubit_gates(ladder) // 2


def test_synthesis_is_deterministic():
    paulis, angles = _random_rotations(6, 14, seed=1)
    first = ExtractionSynthesis(connectivity="line").synthesize(paulis, angles)
    second = ExtractionSynthesis(connectivity="line").synthesize(paulis, angles)
    assert first == second


def test_empty_head():
    assert ExtractionSynthesis().synthesize([], []) == ([], [])


def test_connectivity_distances():
    assert connectivity_distances(None, 3) is None
    assert connectivity_distances("line", 4)[0].tolist() == [0, 1, 2, 3]
    assert connectivity_distances([(0, 1), (1, 2), (2, 0)], 3)[0].tolist() == [0, 1, 1]
    with pytest.raises(ValueError, match="not connected"):
        connectivity_distances([(0, 1)], 3)
    with pytest.raises(ValueError, match="Unknown connectivity"):
        connectivity_distances("ring", 3)


def test_connectivity_as_a_graph():
    edges = [(0, 1), (1, 2), (2, 3), (3, 0), (1, 4)]
    reference = connectivity_distances(edges, 5).tolist()
    adjacency = {0: [1, 3], 1: [0, 2, 4], 2: [1, 3], 3: [2, 0], 4: [1]}
    for graph in (nx.Graph(edges), nx.DiGraph(edges), adjacency):
        assert connectivity_distances(graph, 5).tolist() == reference
        # one topology, one synthesiser: they share the resynthesis cache
        for synthesis in (ExtractionSynthesis, SearchSynthesis):
            assert synthesis(connectivity=graph) == synthesis(connectivity=edges)
            assert hash(synthesis(connectivity=graph)) == hash(
                synthesis(connectivity=edges)
            )
    assert connectivity_edges([(1, 0), (0, 1), (2, 2), [2, 1]]) == ((0, 1), (1, 2))


def test_connectivity_of_a_larger_device():
    # the circuit sits on qubits 0 and 1, joined only through qubit 2
    assert connectivity_distances([(0, 2), (2, 1)], 2).tolist() == [[0, 2], [2, 0]]
    ring = nx.cycle_graph(6)
    assert connectivity_distances(ring, 4)[0].tolist() == [0, 1, 2, 3]
    paulis, angles = _random_rotations(4, 10, 0)
    head, residual = ExtractionSynthesis(connectivity=ring).synthesize(paulis, angles)
    assert _overlap_with_rotations(paulis, angles, head, residual) == pytest.approx(
        1.0, abs=1e-9
    )


def test_connectivity_with_invalid_nodes():
    with pytest.raises(TypeError, match="not a qubit index"):
        connectivity_distances(nx.grid_2d_graph(2, 2), 4)
    with pytest.raises(TypeError, match="not a qubit index"):
        connectivity_distances([("a", "b")], 2)
    with pytest.raises(ValueError, match="pair of qubits"):
        connectivity_distances([(0, 1, 2)], 3)


def _routed_cost(circuit):
    """Two-qubit gates on a line: a CNOT at distance d costs d - 1 SWAPs more."""
    return sum(
        1 + 3 * (abs(g.qubits[0] - g.qubits[1]) - 1)
        for g in circuit.queue
        if len(g.qubits) == 2
    )


def test_line_connectivity_never_costs_more_on_the_line():
    # the strategies tried without a connectivity are also tried with one
    hs = HQSMPO.rotations_only(ParametricKickedIsing(nqubits=8, n_steps=4, delta_h=0.3))
    cut_index = len(hs.magic_gates)
    local = hs.resynthesize_head(
        cut_index, synthesis=ExtractionSynthesis(connectivity="line")
    )
    free = hs.resynthesize_head(cut_index, synthesis="extraction")
    assert local.method == "extraction"
    assert _routed_cost(local.circuit) <= _routed_cost(free.circuit)


def test_resynthesize_head_method_selection():
    np.random.seed(0)
    hs = HQSMPO(
        ansatz=HardwareEfficient(nqubits=4, nlayers=2),
        head_synthesis="extraction",
        original_prefix=False,
    )
    cut_index = len(hs.magic_gates)
    assert hs.resynthesize_head(cut_index).method == "extraction"
    assert (
        hs.resynthesize_head(cut_index, synthesis="cnot_ladder").method == "cnot_ladder"
    )
    first, second = hs.resynthesize_head(cut_index), hs.resynthesize_head(cut_index)
    assert second.circuit.get_parameters() == first.circuit.get_parameters()
    assert hs.stab_engine.clifford_images(
        second.residual_circuit
    ) == hs.stab_engine.clifford_images(first.residual_circuit)
    with pytest.raises(ValueError, match="Unknown head synthesis"):
        hs.resynthesize_head(cut_index, synthesis="magic")


def test_a_list_of_syntheses_keeps_the_cheapest_head():
    hs = HQSMPO.rotations_only(ParametricKickedIsing(nqubits=8, n_steps=4, delta_h=0.3))
    cut_index = len(hs.magic_gates)
    chosen = hs.resynthesize_head(
        cut_index, synthesis=[CnotLadderSynthesis(), "extraction"]
    )
    alone = hs.resynthesize_head(cut_index, synthesis="extraction")
    assert chosen.method == "extraction"
    assert chosen.n_two_qubit_gates == alone.n_two_qubit_gates
    with pytest.raises(ValueError, match="empty list"):
        hs.resynthesize_head(cut_index, synthesis=[])


# ---------------------------------------------------------------------------
# Expectation values from an extraction head
# ---------------------------------------------------------------------------


def _dense_expval(circuit, operator, sign):
    state = np.asarray(circuit().state())
    return sign * float(np.real(state.conj() @ (operator.to_dense() @ state)))


@pytest.mark.parametrize("connectivity", [None, "line"])
@pytest.mark.parametrize("cut_fraction", [0.3, 0.6, 1.0])
@pytest.mark.parametrize("observable", ["XZIZ", "ZZII", "IYYI"])
def test_folded_observable_on_the_head_is_exact(connectivity, cut_fraction, observable):
    """No shots: <head| folded tail-and-residual observable |head> is the exact value."""
    np.random.seed(0)
    hs = HQSMPO(
        ansatz=HardwareEfficient(nqubits=4, nlayers=3),
        head_synthesis=ExtractionSynthesis(connectivity=connectivity),
    )
    cut_index = int(round(cut_fraction * len(hs.magic_gates)))
    head = hs.resynthesize_head(cut_index)
    exact = hs.expectation(observable)
    folded, sign = hs.build_post_head_mpo(
        observable, cut_index, None, residual=head.residual_circuit
    )
    assert _dense_expval(head.circuit, folded, sign) == pytest.approx(exact, abs=1e-9)


@pytest.mark.parametrize("delta_h", [0.0, 0.2])
def test_folded_observable_is_exact_on_a_floquet_circuit(delta_h):
    hs = HQSMPO(
        ansatz=ParametricKickedIsing(
            nqubits=5, n_steps=3, delta_h=delta_h, delta_z=0.3
        ),
        head_synthesis=ExtractionSynthesis(connectivity="line"),
    )
    cut_index = len(hs.magic_gates) // 2
    head = hs.resynthesize_head(cut_index)
    for observable in ("IIZII", "ZZIII", "XIIZI"):
        folded, sign = hs.build_post_head_mpo(
            observable, cut_index, None, residual=head.residual_circuit
        )
        assert _dense_expval(head.circuit, folded, sign) == pytest.approx(
            hs.expectation(observable), abs=1e-9
        )


@pytest.mark.parametrize("cut_fraction", [0.5, 1.0])
def test_measured_expectation_matches_simulation(cut_fraction):
    """The whole hardware path, with shots, from an extraction head."""
    np.random.seed(0)
    hs = HQSMPO(
        ansatz=HardwareEfficient(nqubits=4, nlayers=2),
        head_synthesis=ExtractionSynthesis(connectivity="line"),
    )
    cut_index = int(round(cut_fraction * len(hs.magic_gates)))
    exact = hs.expectation_at_cut("XZIZ", cut_index, method="simulation").value
    pauli = hs.expectation_at_cut(
        "XZIZ", cut_index, method="pauli", n_shots=150000, seed=1
    )
    shadows = hs.expectation_at_cut(
        "XZIZ",
        cut_index,
        method="shadows",
        n_shots=30000,
        seed=2,
        tail_handling="append_to_head_circuit",
    )
    assert abs(pauli.value - exact) <= 4 * pauli.total_error + 1e-6, pauli
    assert abs(shadows.value - exact) <= 4 * shadows.total_error + 1e-6, shadows


# ---------------------------------------------------------------------------
# Light cone: the rotations the observable cannot see
# ---------------------------------------------------------------------------


def _floquet(light_cone, nqubits=8, n_steps=2, **options):
    return HQSMPO(
        ansatz=ParametricKickedIsing(
            nqubits=nqubits, n_steps=n_steps, delta_h=0.2, delta_z=0.3
        ),
        head_synthesis=ExtractionSynthesis(connectivity="line"),
        light_cone=light_cone,
        **options,
    )


def test_relevant_rotations_are_a_strict_subset_for_a_local_observable():
    hs = _floquet(True)
    n_rotations = len(hs.magic_gates)
    local = hs.relevant_rotations("IIIZIIII")
    assert 0 < len(local) < n_rotations
    assert list(local) == sorted(local)
    # several terms: the union of the terms' light cones
    both = hs.relevant_rotations({"IIIZIIII": 1.0, "ZIIIIIII": 0.5})
    assert set(local) <= set(both)
    assert set(hs.relevant_rotations("ZIIIIIII")) <= set(both)


@pytest.mark.parametrize("cut_fraction", [0.4, 0.7, 1.0])
@pytest.mark.parametrize("observable", ["IIIZIIII", "ZZIIIIII", "IIXIIZII"])
def test_light_cone_head_gives_the_exact_value(cut_fraction, observable):
    """Dropping the rotations outside the light cone changes nothing, with fewer gates."""
    pruned, full = _floquet(True), _floquet(False)
    cut_index = int(round(cut_fraction * len(full.magic_gates)))
    head = pruned.resynthesize_head(cut_index, observable=observable)
    whole = full.resynthesize_head(cut_index)
    rotations = lambda circuit: sum(
        1 for g in circuit.queue if g.name == "rz"
    )  # noqa: E731
    assert rotations(head.circuit) <= rotations(whole.circuit)

    folded, sign = pruned.build_post_head_mpo(
        observable, cut_index, None, residual=head.residual_circuit
    )
    assert _dense_expval(head.circuit, folded, sign) == pytest.approx(
        full.expectation(observable), abs=1e-9
    )


def test_light_cone_removes_rotations_from_a_shallow_local_head():
    pruned, full = _floquet(True), _floquet(False)
    cut_index = len(full.magic_gates)
    head = pruned.resynthesize_head(cut_index, observable="IIIZIIII")
    whole = full.resynthesize_head(cut_index)
    assert head.n_two_qubit_gates < whole.n_two_qubit_gates


def test_light_cone_measured_expectation_matches_simulation():
    """The hardware routes with the light cone on, for a sum of local terms."""
    hs = _floquet(True, nqubits=5)
    observable = {"IIZII": 1.0, "ZZIII": -0.5}
    cut_index = len(hs.magic_gates) // 2
    exact = hs.expectation(observable)
    assert hs.expectation_at_cut(
        observable, cut_index, method="simulation"
    ).value == pytest.approx(exact, abs=1e-9)
    pauli = hs.expectation_at_cut(
        observable, cut_index, method="pauli", n_shots=150000, seed=1
    )
    assert abs(pauli.value - exact) <= 4 * pauli.total_error + 1e-6, pauli


@pytest.mark.parametrize("name", sorted(CLIFFORD_GATES))
def test_pauli_image_tracks_the_gate_unitary(name):
    """``PauliImage.after`` is ``U P U^dag`` on every 3-qubit Pauli string."""
    width = 2 if name in ("CNOT", "CZ") else 1
    qubits = [2, 0][:width]
    circuit = head_to_qibo_circuit([(name, qubits)], 3)
    unitary = circuit.unitary()
    for pauli in ("XYZ", "ZIX", "YYI", "IZY", "XXX"):
        image = PauliImage(pauli)
        image.after(name, qubits)
        np.testing.assert_allclose(
            image.sign * pauli_matrix(str(image)),
            unitary @ pauli_matrix(pauli) @ unitary.conj().T,
            atol=1e-12,
        )
        assert image.weight == sum(label != "I" for label in str(image))


def test_conjugation_tables_cover_every_gate_width():
    """Tables follow the gate's own width, so a new two-qubit gate needs no edit."""
    table = utils_module._conjugation_table
    assert len(table(gates.H)) == 4
    assert len(table(gates.SWAP)) == 16
    assert table(gates.SWAP)["XZ"] == ("ZX", 1)


def test_skipped_original_prefix_warns():
    from qibo import Circuit, gates

    circuit = Circuit(3)
    circuit.add(gates.GPI2(0, 0.0))  # Clifford, but with no gate-list form
    circuit.add(gates.CNOT(0, 1))
    circuit.add(gates.RZ(1, 0.3))
    circuit.add(gates.CNOT(1, 2))
    circuit.add(gates.RX(2, 0.2))
    hs = HQSMPO(circuit)
    with pytest.warns(UserWarning, match="original_prefix is skipped"):
        hs.resynthesize_head(len(hs.magic_gates), synthesis="extraction")


def test_beam_search_is_reproducible():
    # ties in the beam were broken by id(), i.e. by memory address
    paulis, angles = _random_rotations(6, 20, seed=1)
    heads = {
        str(extract(paulis, angles, 6, None, 2, 1, beam_width=3)[0]) for _ in range(5)
    }
    assert len(heads) == 1
