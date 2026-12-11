import numpy as np
import pytest
from qibo import Circuit, gates
from scipy.linalg import expm
from utils import expectation_with_qibo, surface_code_trotter

from mpstab.evolutors import recipe as recipe_module
from mpstab.evolutors.hqsmpo import HQSMPO
from mpstab.evolutors.recipe import cut_bounds
from mpstab.models.ansatze import (
    CircuitAnsatz,
    HardwareEfficientBrickwork,
    RampedKickedIsing,
)
from mpstab.models.noise import DepolarizingError, NoiseModel
from mpstab.pauli import pauli_matrix
from mpstab.qpu import ClassicalShadows, PauliSampling

OBSERVABLE = "IIZIII"


@pytest.fixture
def hard_head_easy_tail():
    """
    The circuit family of the paper, on six qubits: T-like rotations and CNOT
    bricks (the hard head), then two small-angle Trotter steps (the tail).
    """
    rng = np.random.default_rng(0)
    nqubits = 6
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
            circuit.add(gates.RZ(qubit + 1, 0.04))
            circuit.add(gates.CNOT(qubit, qubit + 1))
        for qubit in range(nqubits):
            circuit.add(gates.RX(qubit, 0.036))
    return circuit


def _twelve_qubits(tail_angle):
    """
    A hard head on twelve qubits, four layers of random +-pi/4 RZ and CNOT
    bricks from ``|+...+>``, then two Trotter steps at a small angle, and an
    observable with a value far from zero, which truncation changes.
    """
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
    return circuit, "IIIIIXXIIIII"


def _model(circuit, max_bond_dimension):
    return HQSMPO(
        circuit,
        max_bond_dimension=max_bond_dimension,
        progress=False,
        head_synthesis="extraction",
    )


def _full(pauli):
    matrix = np.ones((1, 1))
    for letter in pauli:
        matrix = np.kron(matrix, pauli_matrix(letter))
    return matrix


def _rank(matrix):
    singular_values = np.linalg.svd(matrix, compute_uv=False)
    return int(np.sum(singular_values > 1e-9 * singular_values[0]))


def test_cut_bounds_example():
    head, tail = cut_bounds(["XXI", "IXX", "ZZZ"], 3)
    assert head.tolist() == [0, 1, 1, 1]
    assert tail.tolist() == [2, 2, 1, 0]


@pytest.mark.parametrize("seed", range(5))
def test_cut_bounds_bound_exact_ranks(seed):
    rng = np.random.default_rng(seed)
    for _ in range(20):
        nqubits, n_rotations = int(rng.integers(2, 5)), int(rng.integers(1, 6))
        generators = [
            (
                "X" + "".join(rng.choice(list("IXYZ"), nqubits - 1))
                if rng.random() < 0.3
                else "".join(rng.choice(list("IXYZ"), nqubits))
            )
            for _ in range(n_rotations)
        ]
        generators = [g if set(g) != {"I"} else "Z" + g[1:] for g in generators]
        rotations = [
            expm(-0.5j * rng.uniform(-np.pi, np.pi) * _full(g)) for g in generators
        ]
        observable = _full("".join(rng.choice(list("XYZ"), nqubits)))
        head, tail = cut_bounds(generators, nqubits)
        for k in range(n_rotations + 1):
            state = np.zeros(2**nqubits, dtype=complex)
            state[0] = 1
            for rotation in rotations[:k]:
                state = rotation @ state
            operator = observable
            for rotation in reversed(rotations[k:]):
                operator = rotation.conj().T @ operator @ rotation
            for b in range(nqubits - 1):
                left, right = 2 ** (b + 1), 2 ** (nqubits - b - 1)
                assert _rank(state.reshape(left, right)) <= 2 ** head[k]
                reshaped = (
                    operator.reshape(left, right, left, right)
                    .transpose(0, 2, 1, 3)
                    .reshape(left**2, right**2)
                )
                assert _rank(reshaped) <= 2 ** tail[k]


def test_cut_bounds_monotone(hard_head_easy_tail):
    model = _model(hard_head_easy_tail, 4)
    generators = [generator for generator, _ in model._dressed_rotations()]
    head, tail = cut_bounds(generators, model.nqubits)
    assert np.all(np.diff(head) >= 0) and np.all(np.diff(tail) <= 0)
    assert head[0] == 0 and tail[-1] == 0


def test_recipe_classical_when_bounds_fit(hard_head_easy_tail):
    result = _model(hard_head_easy_tail, 16).recipe(OBSERVABLE)
    assert result.verdict == "classical"
    assert result.classical_log2_bond <= 4
    assert any(first <= result.cut <= last for first, last in result.optimal_cuts)
    assert result.scores == () and result.first_exact_cut is None


def test_recipe_hybrid(hard_head_easy_tail):
    # HSMPO at chi = 2 is within 1e-4 of the exact value, which the forward
    # check would call classical: the bounds alone exercise the split.
    model = _model(hard_head_easy_tail, 2)
    result = model.recipe(OBSERVABLE, variance="pauli", classical_check="bounds")
    # The fewest shots compile the whole chain in the frame, nothing folded.
    assert result.verdict == "frame"
    first_exact = result.first_exact_cut
    assert 0 < first_exact <= result.cut <= result.n_rotations
    assert any(first <= result.cut <= last for first, last in result.optimal_cuts)
    profitable = {
        cut for first, last in result.profitable_cuts for cut in range(first, last + 1)
    }
    for first, last in result.optimal_cuts:
        assert set(range(first, last + 1)) <= profitable
    best = min(score.shot_ratio for score in result.scores)
    assert best < 1 and result.scores[-1].tail_variance == 1.0
    assert result.scores[0].cut == first_exact
    assert result.scores[-1].last_equivalent_cut == result.n_rotations
    # k* is the first cut whose tail folds exactly at the budget.
    exact = model.tail_truncation(OBSERVABLE, first_exact, max_bond_dimension=2)
    before = model.tail_truncation(OBSERVABLE, first_exact - 1, max_bond_dimension=2)
    assert exact.relative_frobenius_error < 1e-10
    assert before.relative_frobenius_error > 1e-10
    assert "Verdict: frame" in result.summary()


def test_recipe_prices_each_cut_with_the_cheaper_measurement():
    # Biased shadows never lose to uniform ones, and "best" takes the
    # measurement with the fewest shots at each cut.
    np.random.seed(0)
    circuit = HardwareEfficientBrickwork(nqubits=6, nlayers=2).circuit
    model = _model(circuit, 2)
    options = dict(classical_check="bounds", max_shots=None)
    single = ("pauli", "shadows", "biased_shadows")
    results = {
        variance: model.recipe("IIIZII", variance=variance, **options)
        for variance in single + ("best",)
    }
    for *each, best in zip(*(r.scores for r in results.values())):
        assert [score.measurement for score in each] == list(single)
        assert each[2].log_shots <= each[1].log_shots
        cheapest = min(each, key=lambda score: score.log_shots)
        assert best.log_shots == cheapest.log_shots
    assert model.recipe("IIIZII", **options).scores == results["best"].scores


def test_shadows_pay_for_the_residual(hard_head_easy_tail):
    # The device either runs the residual after the head (its gates count) or
    # measures the tail with the residual folded in (its variance counts): the
    # recipe prices the plan ClassicalShadows builds either way, and takes the
    # cheaper.
    model = HQSMPO(
        hard_head_easy_tail,
        max_bond_dimension=2,
        progress=False,
        head_synthesis="extraction",
        light_cone=True,
    )
    result = model.recipe(OBSERVABLE, variance="shadows", classical_check="bounds")
    assert result.scores
    for score in result.scores:
        head = model.resynthesize_head(score.cut, observable=OBSERVABLE)
        residual = sum(len(gate[1]) == 2 for gate in head.residual_gates)
        plan = model.plan(
            OBSERVABLE,
            score.cut,
            method=ClassicalShadows(tail_handling=score.tail_handling),
            epsilon=1e-3,
            seed=0,
            out_folder=False,
        )
        assert score.tail_variance == pytest.approx(sum(plan.shots) * 1e-6, rel=1e-4)
        appended = score.tail_handling == "append_to_head_circuit"
        assert score.n_two_qubit_gates == head.n_two_qubit_gates + appended * residual
    assert {score.tail_handling for score in result.scores} >= {"fold"}


def test_recipe_samples_pauli_strings_until_their_bias_fits():
    # PauliSampling's default 200 strings leave out too much of the first
    # tails of this brickwork; the recipe samples more, prices the weight left
    # out as a bias, and says how many, so the plan it priced can be built.
    np.random.seed(0)
    circuit = HardwareEfficientBrickwork(nqubits=8, nlayers=4).circuit
    observable = "IIIIZIII"
    model = HQSMPO(
        circuit,
        max_bond_dimension=4,
        progress=False,
        head_synthesis="extraction",
        light_cone=True,
    )
    result = model.recipe(
        observable, variance="pauli", classical_check="bounds", max_shots=None
    )
    resampled = [score for score in result.scores if (score.string_samples or 0) > 200]
    assert resampled
    for score in resampled:
        plan = model.plan(
            observable,
            score.cut,
            method=PauliSampling(n_string_samples=score.string_samples),
            epsilon=1e-3,
            seed=0,
            out_folder=False,
        )
        assert score.string_bias == pytest.approx(plan.truncation_l2)
        budget = result.epsilon - score.tail_bias
        if score.string_bias > budget / 4:
            # the most strings the recipe samples: Pauli sampling, the only
            # measurement asked for, is priced with its bias
            assert score.string_samples == 12800
            assert score.log_shots == np.inf or score.string_bias < budget
        assert score.tail_variance == pytest.approx(sum(plan.shots) * 1e-6, rel=1e-4)


def test_recipe_quantum_without_noise(hard_head_easy_tail):
    # With gamma = 0 a shorter head saves nothing, and a tail never needs fewer
    # shots than the single string of the original circuit.
    result = _model(hard_head_easy_tail, 2).recipe(
        OBSERVABLE, gamma=0.0, classical_check="bounds"
    )
    assert result.verdict == "quantum"
    assert result.cut is None and result.optimal_cuts == ()
    assert min(score.shot_ratio for score in result.scores) >= 1


def test_recipe_classical_from_sweep(hard_head_easy_tail, monkeypatch):
    # Bounds that certify no classical cut; at chi = 64 every operator on six
    # qubits fits, so the backward fold reaches k = 0 untruncated.
    def loose_bounds(generators, nqubits, zero_state=True):
        head = np.full(len(generators) + 1, 2 * nqubits)
        head[0] = 0
        return head, head[::-1].copy()

    monkeypatch.setattr(recipe_module, "cut_bounds", loose_bounds)
    result = _model(hard_head_easy_tail, 64).recipe(
        OBSERVABLE, classical_check="bounds"
    )
    assert result.verdict == "classical"
    assert result.first_exact_cut == 0 and result.cut == 0


def test_recipe_shot_budget(hard_head_easy_tail):
    model = _model(hard_head_easy_tail, 2)

    def recipe(**kwargs):
        return model.recipe(OBSERVABLE, classical_check="bounds", **kwargs)

    assert recipe(max_shots=1e12).within_shot_budget is True
    assert recipe(max_shots=10).within_shot_budget is False
    assert recipe(max_shots=10).verdict == "infeasible"
    assert recipe(max_shots=None).within_shot_budget is None


def test_recipe_rejects_bad_inputs(hard_head_easy_tail):
    model = _model(hard_head_easy_tail, 2)
    with pytest.raises(ValueError, match="single Pauli string"):
        model.recipe({"IIZIII": 1.0, "IIIZII": 1.0})
    with pytest.raises(ValueError, match="finite classical budget"):
        model.recipe(OBSERVABLE, max_bond_dimension=None)
    with pytest.raises(ValueError, match="Unknown variance"):
        model.recipe(OBSERVABLE, variance="exact")
    with pytest.raises(ValueError, match="Unknown classical_check"):
        model.recipe(OBSERVABLE, classical_check="exact")
    with pytest.raises(ValueError, match="classical_min_fidelity"):
        model.recipe(OBSERVABLE, classical_min_fidelity=0)


def test_recipe_forward_check_beats_loose_bounds():
    # The bounds certify no classical cut at chi = 64, but HSMPO at chi = 64
    # is exact on this observable, so no device is needed.
    circuit, observable = surface_code_trotter(distance=5, steps=4)
    result = _model(circuit, 64).recipe(observable)
    assert result.classical_log2_bond > 6
    assert result.verdict == "classical"
    assert result.classical_error <= 0.5 * result.epsilon
    assert result.classical_fidelity > 0.999
    assert result.classical_seconds > 0
    assert "classical check" in result.summary()


def test_recipe_forward_check_needs_fidelity():
    # HSMPO at chi = 2 and chi = 1 agree to 1e-5 but both miss <O> by 0.07:
    # the truncation fidelity 0.93 says the agreement is a coincidence.
    circuit = RampedKickedIsing(
        nqubits=8, n_steps=8, delta_h=0.4, delta_h_last=0.02, disorder=0.2, seed=0
    ).circuit
    observable = "IIIIZIII"
    state = circuit().state()
    exact = np.real(np.conj(state) @ _full(observable) @ state)
    model = _model(circuit, 2)
    result = model.recipe(observable, epsilon=0.03, classical_check="forward")
    assert result.classical_error <= 0.5 * result.epsilon
    assert abs(result.classical_expectation - exact) > result.epsilon
    assert result.classical_fidelity < 0.99
    assert result.verdict != "classical"
    loose = model.recipe(
        observable,
        epsilon=0.03,
        classical_check="forward",
        classical_min_fidelity=0.9,
    )
    assert loose.verdict == "classical"


def test_recipe_hard_head_stays_hybrid():
    # Forward check only: the telescopic check finds an exact classical split
    # inside the chain (test_recipe_telescopic_finds_internal_split).
    circuit, observable = _twelve_qubits(tail_angle=0.01)
    result = _model(circuit, 4).recipe(observable, classical_check="forward")
    assert result.classical_error > 0.5 * result.epsilon
    assert result.verdict == "hybrid"
    assert result.first_exact_cut <= result.cut < result.n_rotations
    assert result.within_shot_budget is True


def test_recipe_frame():
    # At tail angle 0.02 the plan of the last tail measures its two strings
    # in one group, at variance 1, and one gate fewer makes that cut hybrid;
    # at 0.05 the tail costs more than the gate it saves.
    circuit, observable = _twelve_qubits(tail_angle=0.05)
    result = _model(circuit, 2).recipe(observable, classical_check="forward")
    assert result.verdict == "frame"
    best = min(result.scores, key=lambda score: score.log_shots)
    assert best.last_equivalent_cut == result.n_rotations
    assert best.shot_ratio < 1


def test_recipe_infeasible():
    circuit, observable = _twelve_qubits(tail_angle=0.01)
    model = _model(circuit, 4)
    result = model.recipe(observable, gamma=2.0, classical_check="forward")
    assert result.verdict == "infeasible"
    assert result.within_shot_budget is False
    assert min(score.log_shots for score in result.scores) > np.log(1e8)
    forward = model.recipe(
        observable, gamma=2.0, max_shots=None, classical_check="forward"
    )
    assert forward.verdict == "hybrid"


def test_recipe_prices_the_causal_cone():
    # A CNOT on qubits the observable never reaches is not paid for.
    circuit, observable = _twelve_qubits(tail_angle=0.01)
    circuit.add(gates.CNOT(0, 1))
    result = _model(circuit, 4).recipe(observable)
    assert result.original_two_qubit_gates < result.original_two_qubit_gates_total


def _pauli_rotation(circuit, pauli, angle):
    """``exp(-i angle / 2 pauli)`` as a basis change, a CNOT ladder and an RZ."""
    support = [qubit for qubit, letter in enumerate(pauli) if letter != "I"]
    basis = []
    for qubit in support:
        if pauli[qubit] == "X":
            basis.append(gates.H(qubit))
        elif pauli[qubit] == "Y":
            basis += [gates.SDG(qubit), gates.H(qubit)]
    ladder = list(zip(support, support[1:]))
    circuit.add(basis)
    circuit.add([gates.CNOT(a, b) for a, b in ladder])
    circuit.add(gates.RZ(support[-1], angle))
    circuit.add([gates.CNOT(a, b) for a, b in reversed(ladder)])
    circuit.add([gate.dagger() for gate in reversed(basis)])


def test_recipe_classical_exact_split():
    # HSMPO at chi = 2 is off by more than epsilon, but at k* = 3 both the head
    # MPS and the tail MPO fit in chi = 2: the split is exact on a laptop.
    circuit = Circuit(4)
    circuit.add(gates.H(qubit) for qubit in range(4))
    for pauli in ("IXXZ", "ZYII", "IYYY", "YIXY"):
        _pauli_rotation(circuit, pauli, 1.0)
    observable = "YZXZ"
    model = _model(circuit, 2)
    result = model.recipe(observable, classical_check="forward")
    assert result.classical_error > 0.5 * result.epsilon
    assert result.verdict == "classical"
    assert result.cut == result.first_exact_cut == 3
    exact = np.real(np.vdot(circuit().state(), _full(observable) @ circuit().state()))
    split = model.expectation_at_cut(
        observable, result.cut, method="simulation", max_bond_dimension=2
    )
    assert split.value == pytest.approx(exact, abs=1e-12)
    assert abs(result.classical_expectation - exact) > 0.5 * result.epsilon


def test_small_angle_tail_folds_to_the_end():
    # At the engine's default SVD cutoff (1e-10 per SVD) roundoff stopped the
    # sweep after 7 of the 37 light-cone rotations of this circuit; the recipe
    # folds at a strict cutoff and leaves the engine's own as it was.
    circuit, observable = _twelve_qubits(tail_angle=0.05)
    model = _model(circuit, 16)
    model.tn_engine.svd_cutoff = 1e-10
    result = model.recipe(observable, classical_check="bounds")
    assert len(result.light_cone) == 37
    assert result.first_exact_cut == 0
    assert result.verdict == "classical"
    assert model.tn_engine.svd_cutoff == 1e-10


@pytest.mark.parametrize("family", ["brickwork", "twelve"])
def test_string_bias_covers_the_exact_bias(family):
    # At every cut priced with Pauli sampling, the strings of the plan, on the
    # exact head state, miss <O> by less than the string bias priced for them.
    if family == "brickwork":
        np.random.seed(0)
        circuit = HardwareEfficientBrickwork(nqubits=8, nlayers=4).circuit
        observable = "IIIIZIII"
    else:
        circuit, observable = _twelve_qubits(tail_angle=0.1)
    model = HQSMPO(
        circuit,
        max_bond_dimension=4,
        progress=False,
        head_synthesis="extraction",
        light_cone=True,
    )
    result = model.recipe(
        observable, variance="pauli", classical_check="bounds", max_shots=None
    )
    exact = expectation_with_qibo(CircuitAnsatz(qibo_circuit=circuit), observable)
    sampled = [score for score in result.scores if score.string_bias > 0]
    assert sampled
    for score in sampled:
        plan = model.plan(
            observable,
            score.cut,
            method=PauliSampling(n_string_samples=score.string_samples),
            epsilon=1e-3,
            seed=0,
            out_folder=False,
        )
        head = model.resynthesize_head(score.cut, observable=observable)
        state = np.asarray(head.circuit().state())
        groups, coefficients = plan.recombination
        value = plan.constant + sum(
            np.real(coefficients[member] * np.vdot(state, _full(member) @ state))
            for group in groups
            for member in group.members
        )
        assert abs(value - exact) <= score.string_bias


def _light_cone_model(circuit, max_bond_dimension=2):
    return HQSMPO(
        circuit,
        max_bond_dimension=max_bond_dimension,
        progress=False,
        head_synthesis="extraction",
        light_cone=True,
    )


def test_default_noise_prices_are_the_gate_count(hard_head_easy_tail):
    # damping="gates", rescaling and no readout: Var exp(2 gamma N_2q) / eps^2.
    model = _light_cone_model(hard_head_easy_tail)
    gamma, epsilon = 0.018, 1e-2
    result = model.recipe(
        OBSERVABLE, variance="pauli", classical_check="bounds", gamma=gamma
    )
    for score in result.scores:
        expected = (
            np.log(score.tail_variance)
            + 2 * gamma * score.n_two_qubit_gates
            - 2 * np.log(epsilon - score.string_bias)
        )
        assert score.log_shots == pytest.approx(expected, abs=1e-9)
        assert score.gate_count_log_shots == score.log_shots
    assert result.original_log_shots == pytest.approx(
        2 * gamma * result.original_two_qubit_gates - 2 * np.log(epsilon)
    )


def test_readout_prices_the_measured_weight(hard_head_easy_tail):
    # A string measured on w qubits is rescaled by (1 - 2p)^w.
    model = _light_cone_model(hard_head_easy_tail)
    options = dict(variance="pauli", classical_check="bounds")
    clean = model.recipe(OBSERVABLE, **options)
    noisy = model.recipe(OBSERVABLE, readout=0.02, **options)
    per_qubit = -2 * np.log(1 - 2 * 0.02)
    weight = sum(letter != "I" for letter in OBSERVABLE)
    assert noisy.original_log_shots - clean.original_log_shots == pytest.approx(
        weight * per_qubit
    )
    for before, after in zip(clean.scores, noisy.scores):
        extra = after.log_shots - before.log_shots
        assert per_qubit - 1e-9 <= extra <= model.nqubits * per_qubit + 1e-9


def test_string_damping_is_below_the_gate_count(hard_head_easy_tail):
    # Two-qubit depolarizing that damps every string by exp(-gamma) per CNOT:
    # a string only pays for the CNOTs it meets, the gate count for all.
    gamma = 0.018
    p = 15 / 16 * (1 - np.exp(-gamma))
    noise = NoiseModel().add(DepolarizingError(p), gates.CNOT)
    model = _light_cone_model(hard_head_easy_tail)
    result = model.recipe(
        OBSERVABLE,
        variance="pauli",
        classical_check="bounds",
        gamma=gamma,
        noise=noise,
        damping="strings",
    )
    assert result.scores
    for score in result.scores:
        assert score.log_shots <= score.gate_count_log_shots + 1e-9
    assert any(s.log_shots < s.gate_count_log_shots - 1e-3 for s in result.scores)
    with pytest.raises(ValueError):
        model.recipe(OBSERVABLE, damping="strings")
