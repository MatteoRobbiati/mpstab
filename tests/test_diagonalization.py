"""Tests for the greedy Pauli-rotation diagonaliser and the heavy-string expansion."""

import itertools

import numpy as np
import pytest
import stim
from utils import rotation_unitary

from mpstab.pauli import pauli_matrix
from mpstab.qpu.measurement.diagonalization import greedy_diagonalizer, rotate_operator
from mpstab.qpu.measurement.pauli_expansion import heavy_pauli_strings


def dense(operator: dict) -> np.ndarray:
    n = len(next(iter(operator)))
    out = np.zeros((2**n, 2**n), dtype=complex)
    for pauli, coefficient in operator.items():
        out += coefficient * pauli_matrix(pauli)
    return out


def pauli_dict(matrix: np.ndarray, n: int) -> dict:
    out = {}
    for letters in itertools.product("IXYZ", repeat=n):
        pauli = "".join(letters)
        coefficient = np.trace(pauli_matrix(pauli) @ matrix) / 2**n
        if abs(coefficient) > 1e-13:
            out[pauli] = float(np.real(coefficient))
    return out


def unitary(rotations, n) -> np.ndarray:
    """``U_m ... U_1`` for rotations in circuit order."""
    out = np.eye(2**n, dtype=complex)
    for generator, angle in rotations:
        out = rotation_unitary(generator, angle) @ out
    return out


def random_rotations(rng, n, count):
    return [
        ("".join(rng.choice(list("IXYZ"), n)), rng.uniform(0.2, 1.4))
        for _ in range(count)
    ]


def folded(observable: str, tail) -> tuple:
    """``T^dag O T`` as a Pauli dict and as a matrix, for the tail ``tail``."""
    n = len(observable)
    matrix = unitary(tail, n).conj().T @ pauli_matrix(observable) @ unitary(tail, n)
    return pauli_dict(matrix, n), matrix


def random_state(rng, n):
    state = np.zeros(2**n, dtype=complex)
    state[0] = 1.0
    return unitary(random_rotations(rng, n, 3 * n), n) @ state


def expectation(state, matrix):
    return float(np.real(np.vdot(state, matrix @ state)))


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("n", [3, 5])
def test_diagonalizer_is_exact_on_random_rotation_tails(seed, n):
    rng = np.random.default_rng(seed)
    operator, matrix = folded("Z" + "I" * (n - 1), random_rotations(rng, n, 2 * n))
    result = greedy_diagonalizer(operator, tol=0.0)

    d = unitary(result.rotations, n)
    target = result.coefficient * pauli_matrix(result.target)
    np.testing.assert_allclose(d @ matrix @ d.conj().T, target, atol=1e-10)
    assert abs(result.coefficient) == pytest.approx(1.0, abs=1e-12)
    assert result.residual_weights[-1] <= 1e-20

    # head -> D -> measure the single string gives the folded expectation
    state = random_state(rng, n)
    assert expectation(d @ state, target) == pytest.approx(
        expectation(state, matrix), abs=1e-12
    )


@pytest.mark.parametrize("seed", range(3))
def test_every_prefix_measures_the_exact_value(seed):
    n = 4
    rng = np.random.default_rng(seed)
    operator, matrix = folded("XZII", random_rotations(rng, n, 10))
    state = random_state(rng, n)
    exact = expectation(state, matrix)
    result = greedy_diagonalizer(operator, max_rotations=12)

    for m in range(len(result.rotations) + 1):
        prefix = result.rotations[:m]
        rotated = rotate_operator(operator, prefix)
        d = unitary(prefix, n)
        np.testing.assert_allclose(dense(rotated), d @ matrix @ d.conj().T, atol=1e-10)
        # the target plus the residual O_m is the exact value at every m
        assert expectation(d @ state, dense(rotated)) == pytest.approx(exact, abs=1e-12)
        outside = sum(c**2 for p, c in rotated.items() if p != result.target)
        assert outside == pytest.approx(result.residual_weights[m], abs=1e-12)

    assert all(
        later <= earlier + 1e-15
        for earlier, later in zip(result.residual_weights, result.residual_weights[1:])
    )


def free_fermion_tail(rng, n, steps):
    """Nearest-neighbour hopping on a chain: XX and YY rotations, random angles."""
    tail = []
    for _ in range(steps):
        for parity in (0, 1):
            for q in range(parity, n - 1, 2):
                angle = rng.uniform(-0.6, 0.6)
                for pair in ("XX", "YY"):
                    tail.append(("I" * q + pair + "I" * (n - q - 2), angle))
    return tail


@pytest.mark.parametrize("seed", range(3))
def test_free_fermion_tail_needs_at_most_two_rotations_per_site(seed):
    n = 6
    rng = np.random.default_rng(seed)
    operator, matrix = folded("IIZIII", free_fermion_tail(rng, n, 3))
    result = greedy_diagonalizer(operator, tol=0.0)

    assert len(result.rotations) <= 2 * (n - 1)
    d = unitary(result.rotations, n)
    np.testing.assert_allclose(
        d @ matrix @ d.conj().T,
        result.coefficient * pauli_matrix(result.target),
        atol=1e-10,
    )


def conjugated(pauli: str, tableau: stim.Tableau) -> tuple:
    image = tableau(stim.PauliString(pauli))
    return str(image)[1:].replace("_", "I"), float(np.real(image.sign))


@pytest.mark.parametrize("seed", range(3))
def test_rotation_count_is_clifford_covariant(seed):
    n = 4
    rng = np.random.default_rng(seed)
    operator, _ = folded("ZZII", random_rotations(rng, n, 8))
    tableau = stim.Tableau.random(n)
    framed = {}
    for pauli, coefficient in operator.items():
        image, sign = conjugated(pauli, tableau)
        framed[image] = sign * coefficient

    # a Clifford-invariant cost: the sweep visits the conjugated strings in turn
    physical = greedy_diagonalizer(operator, cost=lambda generator: 1.0)
    in_frame = greedy_diagonalizer(framed, cost=lambda generator: 1.0)

    assert len(physical.rotations) == len(in_frame.rotations)
    np.testing.assert_allclose(
        physical.residual_weights, in_frame.residual_weights, atol=1e-12
    )
    assert conjugated(physical.target, tableau)[0] == in_frame.target
    for (generator, angle), (framed_generator, framed_angle) in zip(
        physical.rotations, in_frame.rotations
    ):
        image, sign = conjugated(generator, tableau)
        assert image == framed_generator
        assert sign * angle == pytest.approx(framed_angle, abs=1e-12)


def test_commuting_operator_stalls_with_its_residual():
    # all strings commute with the target: no rotation can feed it
    result = greedy_diagonalizer({"ZI": 0.6, "IZ": 0.8})
    assert result.rotations == ()
    assert result.target == "IZ"
    assert result.residual == {"ZI": 0.6}
    assert result.residual_weights == pytest.approx((0.36,))


def test_max_rotations_caps_the_sweep():
    rng = np.random.default_rng(7)
    operator, _ = folded("ZIIII", random_rotations(rng, 5, 12))
    full = greedy_diagonalizer(operator)
    assert len(full.rotations) > 3
    capped = greedy_diagonalizer(operator, max_rotations=3)
    assert capped.rotations == full.rotations[:3]
    assert capped.residual_weights == full.residual_weights[:4]


def test_cheap_generators_go_first():
    # XI and YZ both anticommute with the target ZI; XI gives the weight-1
    # generator YI (no CNOT), YZ the heavier XZ: the free one goes first.
    operator = {"ZI": 0.8, "XI": 0.3, "YZ": 0.5}
    result = greedy_diagonalizer(operator, max_rotations=1)
    generator, _ = result.rotations[0]
    assert generator == "YI"


def test_identity_is_kept_out_of_the_target():
    result = greedy_diagonalizer({"II": 2.0, "XZ": 0.6, "ZI": 0.8})
    assert result.target != "II"
    assert result.residual["II"] == pytest.approx(2.0)
    assert result.residual_weights[-1] <= 1e-12


@pytest.mark.parametrize(
    "operator, error",
    [({"II": 1.0}, "no non-identity"), ({"XZ": 1j}, "imaginary")],
)
def test_invalid_operators_raise(operator, error):
    with pytest.raises(ValueError, match=error):
        greedy_diagonalizer(operator)


def test_unknown_cost_raises():
    with pytest.raises(ValueError, match="Unknown cost"):
        greedy_diagonalizer({"XZ": 1.0}, cost="depth")


@pytest.mark.parametrize("min_weight", [0.0, 1e-14, 1e-3, 5e-2])
def test_heavy_pauli_strings_are_the_strings_above_threshold(
    scrambled_mpo, scrambled_sites, min_weight
):
    reference = pauli_dict(scrambled_mpo.to_dense(), 4)
    total = sum(c**2 for c in reference.values())
    ensemble = heavy_pauli_strings(scrambled_sites, min_weight=min_weight)
    found = dict(zip(ensemble.strings, np.real(ensemble.coefficients)))

    expected = {p: c for p, c in reference.items() if c ** 2 >= min_weight * total}
    assert set(expected) <= set(found)
    for pauli, coefficient in found.items():
        assert coefficient == pytest.approx(reference.get(pauli, 0.0), abs=1e-13)
    kept = sum(c**2 for c in found.values())
    assert ensemble.retained_weight == pytest.approx(kept / total, abs=1e-12)
    assert ensemble.total_weight == pytest.approx(total, abs=1e-12)


def test_heavy_pauli_strings_refuses_too_many_prefixes(scrambled_sites):
    with pytest.raises(ValueError, match="max_strings"):
        heavy_pauli_strings(scrambled_sites, min_weight=0.0, max_strings=10)
