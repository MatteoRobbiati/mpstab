"""The toric-code ansatz: lattice geometry, stabilizers, and the Z2 gauge theory."""

import math

import numpy as np
import pytest
from qibo.hamiltonians import SymbolicHamiltonian
from qibo.symbols import X, Z

from mpstab import HSMPO
from mpstab.engines import TenpyEngine
from mpstab.models.ansatze import ToricCode


def pauli(letter: str, qubits, nqubits: int) -> str:
    return "".join(letter if qubit in qubits else "I" for qubit in range(nqubits))


def z2_gauge_theory(toric: ToricCode, f: float, h: float, penalty: float):
    """``-f sum X - h sum ZZZZ - penalty sum (star)``, as in the tutorial."""
    electric = sum(X(link) for link in range(toric.nqubits))
    magnetic = sum(math.prod(Z(link) for link in face) for face in toric.plaquettes)
    gauss = sum(math.prod(X(link) for link in star) for star in toric.stars)
    return SymbolicHamiltonian(-f * electric - h * magnetic - penalty * gauss)


@pytest.mark.parametrize("nx, ny", [(2, 2), (3, 4), (5, 3)])
def test_lattice_geometry(nx, ny):
    toric = ToricCode(nx=nx, ny=ny)
    assert toric.nqubits == 2 * nx * ny - nx - ny
    assert len(toric.plaquettes) == (nx - 1) * (ny - 1)
    assert len(toric.stars) == nx * ny
    # every link borders two vertices, and one or two faces
    assert sorted(q for star in toric.stars for q in star) == sorted(
        2 * list(range(toric.nqubits))
    )
    faces_per_link = np.bincount(np.ravel(toric.plaquettes), minlength=toric.nqubits)
    assert set(faces_per_link) <= {1, 2}


def test_circuit_prepares_the_toric_code():
    toric = ToricCode(nx=3, ny=4)
    assert all(gate.clifford for gate in toric.circuit.queue)
    hsmpo = HSMPO(toric, progress=False)
    for face in toric.plaquettes:
        assert hsmpo.expectation(pauli("Z", face, toric.nqubits)) == pytest.approx(1)
    for star in toric.stars:
        assert hsmpo.expectation(pauli("X", star, toric.nqubits)) == pytest.approx(1)


def test_needs_a_two_by_two_grid():
    with pytest.raises(ValueError):
        ToricCode(nx=1, ny=3)


def test_dmrg_in_the_frame_reaches_the_gauge_theory_ground_state():
    """
    3 x 3 vertices, h = f = 1, no charges: the ground energy of arXiv:2610.06272,
    equal to exact diagonalization to 1e-10. With every star at +1 the penalty
    only shifts the energy by ``-penalty`` per vertex.
    """
    pytest.importorskip("tenpy")
    toric = ToricCode(nx=3, ny=3)
    penalty = 2.0
    hamiltonian = z2_gauge_theory(toric, f=1.0, h=1.0, penalty=penalty)
    hsmpo = HSMPO(toric, tn_engine=TenpyEngine(), progress=False)
    result = hsmpo.minimize_expectation(
        hamiltonian, bond_dims=8, max_sweeps=10, tol=1e-12, verbosity=0
    )
    assert result["energy"] + penalty * len(toric.stars) == pytest.approx(
        -12.497285522, abs=1e-8
    )
