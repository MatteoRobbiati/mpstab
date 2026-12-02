"""Tests of the double-bracket emulators in :mod:`mpstab.models.double_bracket_algorithms`."""

from functools import reduce
from math import factorial

import numpy as np
import pytest
from scipy.linalg import expm

from mpstab.models.double_bracket_algorithms import (
    DBQITE,
    DBQSP,
    ArrayMPS,
    BlockTEBD,
    imaginary_time_roots,
    thermofield_double,
)

PAULI = {
    "I": np.eye(2),
    "X": np.array([[0, 1], [1, 0]]),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1, -1]),
}


def heisenberg(n, j2=0.0):
    terms = {}
    for r, coupling in ((1, 1.0), (2, j2)):
        for j in range(n - r) if coupling else ():
            for p in "XYZ":
                terms["I" * j + p + "I" * (r - 1) + p + "I" * (n - j - r - 1)] = (
                    coupling
                )
    return terms


def tfim(n, h=1.0, hz=0.2):
    terms = {"I" * j + "ZZ" + "I" * (n - j - 2): -1.0 for j in range(n - 1)}
    for j in range(n):
        terms["I" * j + "X" + "I" * (n - j - 1)] = -h
        terms["I" * j + "Z" + "I" * (n - j - 1)] = -hz
    return terms


def dense(terms):
    return sum(c * reduce(np.kron, [PAULI[x] for x in p]) for p, c in terms.items())


def basis(bits):
    v = np.zeros(2 ** len(bits), dtype=complex)
    v[int("".join(map(str, bits)), 2)] = 1.0
    return v


def statevector(mps):
    v = np.asarray(mps.to_dense()).reshape(-1)
    return v / np.linalg.norm(v)


@pytest.mark.parametrize(
    "terms",
    [heisenberg(6), heisenberg(6, 0.5), tfim(6)],
    ids=["heisenberg", "j1j2", "tfim"],
)
def test_dbqite_matches_unrolled_circuit(terms):
    """The linear recursion equals e^{itH} e^{it psi} e^{-itH} on the statevector."""
    bits = [0, 1] * 3
    H = dense(terms)
    sim = DBQITE(terms, 6, bits, max_bond_dimension=None, dt=0.01, cutoff=0.0)
    psi = basis(bits)
    for s in (0.04, 0.02, 0.03):
        t = np.sqrt(s)
        reflection = np.eye(64) + (np.exp(1j * t) - 1) * np.outer(psi, psi.conj())
        psi = expm(1j * t * H) @ reflection @ expm(-1j * t * H) @ psi
        sim.step(s)
    assert abs(np.vdot(psi, statevector(sim.state))) ** 2 == pytest.approx(1, abs=1e-9)
    assert sim.energy() == pytest.approx(np.vdot(psi, H @ psi).real, abs=1e-6)


def test_block_tebd_is_fourth_order():
    terms = heisenberg(6)
    exact = expm(0.5j * dense(terms)) @ basis([0, 1] * 3)
    errors = []
    for dt in (0.1, 0.05):
        state = ArrayMPS.product([0, 1] * 3)
        BlockTEBD(terms, 6, order=4).evolve(state, 0.5, dt, None, 0.0)
        errors.append(np.linalg.norm(statevector(state.to_quimb()) - exact))
    assert errors[0] / errors[1] > 10


def test_greedy_step_predicts_the_next_energy():
    terms = tfim(8)
    sim = DBQITE(terms, 8, [0] * 8, max_bond_dimension=None, dt=0.02, cutoff=0.0)
    for _ in range(3):
        record = sim.greedy_step()
        assert record["s"] > 0
        assert record["energy"] == pytest.approx(record["predicted"], abs=1e-7)
    energies = [r["energy"] for r in sim.history]
    assert all(b < a for a, b in zip(energies, energies[1:]))


def test_constant_offset_shifts_only_the_energy():
    terms = heisenberg(4)
    shifted = dict(terms, IIII=2.5)
    a = DBQITE(terms, 4, [0, 1, 0, 1], max_bond_dimension=None)
    b = DBQITE(shifted, 4, [0, 1, 0, 1], max_bond_dimension=None)
    a.step(0.05)
    b.step(0.05)
    assert b.energy() == pytest.approx(a.energy() + 2.5, abs=1e-10)


def test_block_tebd_rejects_wide_terms():
    with pytest.raises(ValueError, match="spans 5 sites"):
        BlockTEBD({"XIIIX": 1.0}, 5)


def test_quimb_initial_state_matches_bits():
    terms = heisenberg(4)
    bits = [0, 1, 1, 0]
    a = DBQITE(terms, 4, bits, max_bond_dimension=None)
    b = DBQITE(terms, 4, ArrayMPS.product(bits).to_quimb(), max_bond_dimension=None)
    a.step(0.05)
    b.step(0.05)
    assert b.energy() == pytest.approx(a.energy(), abs=1e-12)


def test_grid_step_keeps_the_best_candidate():
    terms = heisenberg(6)
    options = dict(max_bond_dimension=None, order=2, trotter_steps=2)
    grid = [0.01, 0.05, 0.1, 0.2]
    sim = DBQITE(terms, 6, [0, 1] * 3, reverse_layers=True, **options)
    record = sim.grid_step(grid)
    candidates = []
    for s in grid:
        single = DBQITE(terms, 6, [0, 1] * 3, reverse_layers=True, **options)
        candidates.append(single.step(s)["energy"])
    assert record["s"] == pytest.approx(grid[int(np.argmin(candidates))])
    assert record["energy"] == pytest.approx(min(candidates), abs=1e-10)
    assert sim.energy() == pytest.approx(record["energy"], abs=1e-10)
    assert len(sim.history) == 2 and record["step"] == 1


def test_greedy_step_on_an_eigenstate_does_nothing():
    terms = {"I" * j + "Z" + "I" * (3 - j): 1.0 for j in range(4)}
    sim = DBQITE(terms, 4, [1] * 4, max_bond_dimension=None)
    record = sim.greedy_step()
    assert record["s"] == 0.0
    assert record["energy"] == pytest.approx(-4.0)
    assert sim.energy() == pytest.approx(-4.0)


@pytest.mark.parametrize("s", [None, 0.05, [0.05, 0.02, 0.03]])
def test_run_greedy_constant_and_schedule(s):
    sim = DBQITE(tfim(6), 6, [0] * 6, max_bond_dimension=16)
    history = sim.run(3, s=s)
    assert len(history) == 4
    if s is not None:
        expected = [s] * 3 if np.isscalar(s) else s
        assert [r["s"] for r in history[1:]] == pytest.approx(expected)
    assert history[-1]["energy"] < history[0]["energy"]


@pytest.mark.parametrize("reverse_layers", [False, True])
def test_block_tebd_is_second_order(reverse_layers):
    terms = tfim(5)
    exact = expm(0.4j * dense(terms)) @ basis([0] * 5)
    errors = []
    for dt in (0.1, 0.05):
        state = ArrayMPS.product([0] * 5)
        evolution = BlockTEBD(terms, 5, order=2, reverse_layers=reverse_layers)
        evolution.evolve(state, 0.4, dt, None, 0.0)
        errors.append(np.linalg.norm(statevector(state.to_quimb()) - exact))
    assert 3 < errors[0] / errors[1] < 6


def test_block_tebd_two_qubits_and_fixed_steps():
    terms = {"XX": 0.7, "ZI": 0.3}
    exact = expm(0.3j * dense(terms)) @ basis([0, 1])
    state = ArrayMPS.product([0, 1])
    BlockTEBD(terms, 2).evolve(state, 0.3, 1.0, None, 0.0, steps=1)
    assert np.allclose(statevector(state.to_quimb()), exact, atol=1e-12)
    assert state.nqubits == 2 and state.max_bond == 2


def test_block_tebd_rejects_unknown_order():
    with pytest.raises(ValueError, match="order must be 2 or 4"):
        BlockTEBD(heisenberg(4), 4, order=3)


ROOTS = [2.0, -1.0 + 1.5j, 0.5 - 0.7j]


def polynomial_state(terms, n, roots):
    """``p(H)|0...0>`` normalized, and ``log ||p(H)|0...0>||``."""
    H = dense(terms)
    v = basis([0] * n)
    for z in roots:
        v = (H - z * np.eye(2**n)) @ v
    return v / np.linalg.norm(v), np.log(np.linalg.norm(v))


def test_dbqsp_prepares_the_polynomial_state():
    terms = tfim(6)
    target, log_norm = polynomial_state(terms, 6, ROOTS)
    sim = DBQSP(terms, 6, [0] * 6, max_bond_dimension=None, cutoff=0.0)
    sim.run(ROOTS)
    assert abs(np.vdot(target, statevector(sim.state))) ** 2 == pytest.approx(
        1, abs=1e-12
    )
    assert sim.log_norm == pytest.approx(log_norm, abs=1e-10)
    assert [r["root"] for r in sim.history[1:]] == pytest.approx(ROOTS)


@pytest.mark.parametrize("repetitions", [1, 4])
def test_dbqsp_emulates_the_group_commutator_circuit(repetitions):
    """The rank-one phases reproduce the circuit, whose error shrinks with N."""
    terms = tfim(5)
    H = dense(terms)
    v = basis([0] * 5)
    for z in ROOTS:
        projector = np.outer(v, v.conj())
        E = np.vdot(v, H @ v).real
        V = np.linalg.norm(H @ v) ** 2 - E**2
        distance = abs(E - z)
        s = -np.arccos(distance / np.sqrt(V + distance**2)) / np.sqrt(V)
        a = np.sqrt(abs(s) / repetitions)
        commutator = (
            expm(1j * a * projector)
            @ expm(1j * a * H)
            @ expm(-1j * a * projector)
            @ expm(-1j * a * H)
        )
        w = v
        for _ in range(repetitions):
            w = commutator @ w
        v = expm(1j * np.angle(E - z) * projector) @ w
    sim = DBQSP(
        terms,
        5,
        [0] * 5,
        max_bond_dimension=None,
        cutoff=0.0,
        dt=0.01,
        repetitions=repetitions,
    )
    sim.run(ROOTS)
    assert abs(np.vdot(v, statevector(sim.state))) ** 2 == pytest.approx(1, abs=1e-9)


def test_dbqsp_on_an_eigenstate_keeps_it():
    terms = {"I" * j + "Z" + "I" * (3 - j): 1.0 for j in range(4)}
    sim = DBQSP(terms, 4, [1] * 4, max_bond_dimension=None, repetitions=2)
    sim.step(0.5)
    assert sim.energy() == pytest.approx(-4.0)
    assert sim.log_norm == pytest.approx(np.log(4.5))


def tfd_target(system_terms, m, beta):
    terms, tfd0 = thermofield_double(system_terms, m)
    H = dense(terms)
    v = expm(-beta / 2 * H) @ statevector(tfd0)
    return terms, tfd0, H, v / np.linalg.norm(v)


def test_thermofield_double_purifies_the_identity_and_gibbs_state():
    system = tfim(3)
    terms, tfd0, H, target = tfd_target(system, 3, 1.0)
    pairs = statevector(tfd0).reshape([2] * 6).transpose(0, 2, 4, 1, 3, 5).reshape(8, 8)
    assert np.allclose(pairs @ pairs.conj().T, np.eye(8) / 8)
    energies = np.linalg.eigvalsh(dense(system))
    gibbs = np.sum(energies * np.exp(-energies)) / np.sum(np.exp(-energies))
    assert np.vdot(target, H @ target).real == pytest.approx(gibbs, abs=1e-12)
    shifted, _ = thermofield_double(dict(system, III=0.5), 3)
    assert shifted["I" * 6] == 0.5


def test_db_tfd_converges_to_the_thermofield_double():
    terms, tfd0, H, target = tfd_target(tfim(3), 3, 1.0)
    errors = []
    for k in (5, 20):
        sim = DBQITE(terms, 6, tfd0, max_bond_dimension=None, cutoff=0.0, dt=0.02)
        sim.run(k, s=1.0 / (2 * k))
        errors.append(1 - abs(np.vdot(target, statevector(sim.state))) ** 2)
    assert errors[1] < errors[0] / 4

    poly = DBQSP(terms, 6, tfd0, max_bond_dimension=None, cutoff=0.0)
    poly.run(imaginary_time_roots(0.5, 10))
    assert abs(np.vdot(target, statevector(poly.state))) ** 2 == pytest.approx(
        1, abs=1e-10
    )


def test_imaginary_time_roots_rebuild_the_taylor_polynomial():
    roots = imaginary_time_roots(0.7, 6, shift=1.5)
    x = np.linspace(-1, 4, 7)
    product = np.prod([x - z for z in roots], axis=0)
    taylor = sum((-0.7 * (x - 1.5)) ** i / factorial(i) for i in range(7))
    assert np.allclose(product * (-0.7) ** 6 / factorial(6), taylor)


def test_sliced_imaginary_time_roots_are_the_power_of_one_slice():
    roots = imaginary_time_roots(1.2, 3, slices=4)
    assert len(roots) == 12
    x = np.linspace(-2, 2, 5)
    product = np.prod([x - z for z in roots], axis=0) * ((-0.3) ** 3 / 6) ** 4
    taylor = sum((-0.3 * x) ** i / factorial(i) for i in range(4))
    assert np.allclose(product, taylor**4)
