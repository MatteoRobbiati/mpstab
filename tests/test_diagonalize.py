import numpy as np
import pytest
from qibo import Circuit, gates

from mpstab.evolutors.hqsmpo import HQSMPO
from mpstab.pauli import pauli_matrix
from mpstab.qpu import Diagonalize
from mpstab.qpu.measurement.diagonalization import (
    _neighbour_generator,
    gaussian_diagonalizer,
    rotate_operator,
)
from mpstab.qpu.synthesis import CnotLadderSynthesis
from mpstab.qpu.synthesis.utils import head_to_qibo_circuit


def _fermions(side, interacting_steps, free_steps, hopping=0.25, interaction=0.5):
    """
    Spinless fermions on a ``side x side`` snake-ordered lattice from a Neel
    state: ``interacting_steps`` Trotter steps of the t-V model, then
    ``free_steps`` of hopping alone. Returns the circuit, the number of
    rotations in the interacting part and the density observable ``Z`` on a
    central site.
    """
    n = side * side

    def site(r, c):
        return r * side + (c if r % 2 == 0 else side - 1 - c)

    bonds = []
    for r in range(side):
        for c in range(side):
            if c + 1 < side:
                bonds.append(tuple(sorted((site(r, c), site(r, c + 1)))))
            if r + 1 < side:
                bonds.append(tuple(sorted((site(r, c), site(r + 1, c)))))
    degree = np.zeros(n, int)
    for i, j in bonds:
        degree[i] += 1
        degree[j] += 1

    def string(letters):
        out = ["I"] * n
        for q, letter in letters.items():
            out[q] = letter
        return "".join(out)

    def hop(i, j, letter):
        return string({i: letter, j: letter, **{k: "Z" for k in range(i + 1, j)}})

    hops = [
        rotation
        for i, j in bonds
        for rotation in ((hop(i, j, "X"), -hopping), (hop(i, j, "Y"), -hopping))
    ]
    step = (
        hops
        + [(string({i: "Z", j: "Z"}), interaction / 2) for i, j in bonds]
        + [(string({i: "Z"}), -interaction * degree[i] / 2) for i in range(n)]
    )
    rotations = step * interacting_steps + hops * free_steps
    ladder, residual = CnotLadderSynthesis().synthesize(
        [pauli for pauli, _ in rotations], [angle for _, angle in rotations]
    )
    circuit = Circuit(n)
    for r in range(side):
        for c in range(side):
            if (r + c) % 2 == 0:
                circuit.add(gates.X(site(r, c)))
    circuit += head_to_qibo_circuit(ladder + residual, n)
    target = site(side // 2 - 1, side // 2)
    observable = "".join("Z" if q == target else "I" for q in range(n))
    return circuit, len(step) * interacting_steps, observable


def _apply(state, pauli):
    n = len(pauli)
    psi = state.reshape((2,) * n)
    for q, letter in enumerate(pauli):
        if letter != "I":
            psi = np.moveaxis(
                np.tensordot(pauli_matrix(letter), psi, axes=([1], [q])), 0, q
            )
    return psi.reshape(-1)


def _expectation(state, operator: dict) -> float:
    return float(
        sum(c * np.real(np.vdot(state, _apply(state, p))) for p, c in operator.items())
    )


def _plan_value(plan, head_circuit) -> float:
    """The exact value of a grouped plan on the state of its head."""
    state = np.asarray(head_circuit().state())
    groups, coefficients = plan.recombination
    measured = {m: coefficients[m] for group in groups for m in group.members}
    return plan.constant + _expectation(state, measured)


def _random_gaussian_rotations(nqubits, count, rng):
    return [
        (_neighbour_generator(int(mode), nqubits), float(rng.uniform(-np.pi, np.pi)))
        for mode in rng.integers(0, 2 * nqubits - 1, size=count)
    ]


@pytest.mark.parametrize("seed", range(4))
def test_gaussian_diagonalizer_takes_a_rotated_z_to_one_z(seed):
    rng = np.random.default_rng(seed)
    nqubits = 6
    start = "".join("Z" if q == seed else "I" for q in range(nqubits))
    operator = rotate_operator(
        {start: 1.0}, _random_gaussian_rotations(nqubits, 60, rng)
    )
    result = gaussian_diagonalizer(operator)
    assert set(result.target) == {"I", "Z"} and result.target.count("Z") == 1
    assert abs(result.coefficient) == pytest.approx(1.0, abs=1e-12)
    assert result.residual_weights[-1] == pytest.approx(0.0, abs=1e-20)
    # a rank-2 operator over m <= 12 modes takes at most 2m - 3 rotations
    assert len(result.rotations) <= 21
    rotated = rotate_operator(operator, result.rotations)
    assert {p for p, c in rotated.items() if abs(c) > 1e-10} == {result.target}


def test_gaussian_diagonalizer_takes_a_sum_to_commuting_z():
    rng = np.random.default_rng(7)
    start = {"ZIIIII": 0.7, "IIZIII": -0.3, "IIIIZI": 0.2}
    operator = rotate_operator(start, _random_gaussian_rotations(6, 60, rng))
    rotated = rotate_operator(operator, gaussian_diagonalizer(operator).rotations)
    kept = {p: c for p, c in rotated.items() if abs(c) > 1e-10}
    assert all(set(p) == {"I", "Z"} and p.count("Z") == 1 for p in kept)
    assert sorted(abs(c) for c in kept.values()) == pytest.approx([0.2, 0.3, 0.7])


def test_gaussian_diagonalizer_rejects_interacting_operators():
    with pytest.raises(ValueError, match="free-fermion"):
        gaussian_diagonalizer({"ZIII": 1.0, "ZZII": 0.5})
    # within the tolerance, the quartic string is carried along
    result = gaussian_diagonalizer({"ZIII": 1.0, "ZZII": 0.01}, tolerance=1e-3)
    assert result.target == "ZIII"


@pytest.mark.parametrize(
    "side, light_cone, kind",
    [(4, True, "gaussian"), (3, False, "gaussian"), (3, True, "greedy")],
)
def test_diagonalize_reproduces_the_full_circuit(side, light_cone, kind):
    # Interacting head, free tail: D is synthesised with the head and the
    # device measures one setting, whose value is the full circuit's.
    interacting, free = (2, 4) if side == 4 else (1, 2)
    circuit, cut, observable = _fermions(side, interacting, free)
    exact = _expectation(np.asarray(circuit().state()), {observable: 1.0})
    model = HQSMPO(
        circuit,
        max_bond_dimension=64,
        light_cone=light_cone,
        head_synthesis="extraction",
        progress=False,
    )
    method = Diagonalize(kind, tolerance=1e-12 if kind == "greedy" else 1e-3)
    plan = model.plan(observable, cut, method=method, n_shots=1000, out_folder=False)
    joint = model.resynthesize_head(
        cut,
        observable=observable if light_cone else None,
        appended_rotations=method.rotations_after_head(
            model, {observable: 1.0}, cut, 64
        ),
    )
    assert len(plan.circuits) == 1
    assert plan.truncation_l2 == pytest.approx(0.0, abs=1e-6)
    assert _plan_value(plan, joint.circuit) == pytest.approx(exact, abs=1e-9)


def test_diagonalize_runs_by_name():
    circuit, cut, observable = _fermions(3, 1, 2)
    exact = _expectation(np.asarray(circuit().state()), {observable: 1.0})
    model = HQSMPO(
        circuit, max_bond_dimension=64, head_synthesis="extraction", progress=False
    )
    result = model.expectation_at_cut(
        observable, cut, method="diagonalize", n_shots=20_000, seed=0
    )
    assert result.n_settings == 1
    assert abs(result.value - exact) < 5 * result.stderr


def test_gaussian_needs_a_free_tail():
    circuit, cut, observable = _fermions(3, 1, 2)
    model = HQSMPO(
        circuit, max_bond_dimension=64, head_synthesis="extraction", progress=False
    )
    with pytest.raises(ValueError, match="free-fermion"):
        model.plan(
            observable, cut // 2, method=Diagonalize(), n_shots=100, out_folder=False
        )


def test_the_plan_needs_the_joint_head():
    circuit, cut, observable = _fermions(3, 1, 2)
    model = HQSMPO(
        circuit, max_bond_dimension=64, head_synthesis="extraction", progress=False
    )
    method = Diagonalize()
    with pytest.raises(ValueError, match="rotations of D"):
        method.build_plan(
            model,
            {observable: 1.0},
            0.0,
            cut,
            model.resynthesize_head(cut),
            64,
            100,
            None,
            None,
        )


def test_recipe_prices_the_plan_of_d():
    circuit, _, observable = _fermions(3, 1, 2)
    model = HQSMPO(
        circuit,
        max_bond_dimension=4,
        light_cone=True,
        head_synthesis="extraction",
        progress=False,
    )
    options = dict(classical_check="bounds", variance="pauli", n_cuts=3)
    plain = model.recipe(observable, **options)
    with_d = model.recipe(observable, diagonalize="gaussian", **options)
    assert all(score.measurement == "pauli" for score in plain.scores)
    priced = [s for s in with_d.scores if s.measurement == "diagonalize"]
    assert priced
    for score in priced:
        method = Diagonalize()
        plan = model.plan(
            observable, score.cut, method=method, epsilon=0.01, out_folder=False
        )
        joint = model.resynthesize_head(
            score.cut,
            observable=observable,
            appended_rotations=method.rotations_after_head(
                model, {observable: 1.0}, score.cut, 4
            ),
        )
        assert joint.n_two_qubit_gates == score.n_two_qubit_gates
        assert sum(plan.shots) == int(np.ceil(score.tail_variance / 0.01**2))
    for before, after in zip(plain.scores, with_d.scores):
        assert after.log_shots <= before.log_shots + 1e-12
