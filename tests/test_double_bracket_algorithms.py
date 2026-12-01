"""Tests of the double-bracket emulators in :mod:`mpstab.models.double_bracket_algorithms`."""

from functools import reduce

import numpy as np
import pytest
from scipy.linalg import expm

from mpstab.models.double_bracket_algorithms import DBQITE, ArrayMPS, BlockTEBD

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
