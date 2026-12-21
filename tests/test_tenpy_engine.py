"""The TeNPy engine: shared MPS algorithms on numpy sites, TeNPy's MPO and DMRG."""

import numpy as np
import pytest
import scipy.sparse as sparse
from qibo import Circuit, gates
from scipy.sparse.linalg import eigsh

from mpstab import HSMPO
from mpstab.engines import QuimbEngine, SiteMPS, TenpyEngine
from mpstab.models.ansatze import HardwareEfficient, KickedIsing
from mpstab.pauli import PAULI_MATRICES

pytest.importorskip("tenpy")


def dense(terms: dict) -> np.ndarray:
    """The matrix of a Pauli sum, qubit 0 the most significant."""
    total = 0
    for pauli, coefficient in terms.items():
        matrix = np.ones((1, 1))
        for letter in pauli:
            matrix = np.kron(matrix, PAULI_MATRICES[letter])
        total = total + coefficient * matrix
    return total


def ground_energy(terms: dict) -> float:
    """The lowest eigenvalue of a Pauli sum, from its sparse matrix."""
    total = 0
    for pauli, coefficient in terms.items():
        matrix = sparse.identity(1, format="csr")
        for letter in pauli:
            matrix = sparse.kron(matrix, PAULI_MATRICES[letter], format="csr")
        total = total + coefficient * matrix
    return float(eigsh(total, k=1, which="SA")[0][0])


def mpo_matrix(engine, operator) -> np.ndarray:
    """Contract an MPO into its matrix, from the ``(left, right, out, in)`` sites."""
    result = np.ones((1, 1, 1))  # (out, in, bond)
    for site in engine.operator_site_arrays(operator):
        result = np.einsum("abl,lrcd->acbdr", result, site)
        out, _, inp, _, right = result.shape
        result = result.reshape(out * 2, inp * 2, right)
    return result[:, :, 0]


def xxz_terms(nqubits: int, delta: float = 2.0) -> dict:
    terms = {}
    for i in range(nqubits - 1):
        for letter, coefficient in (("X", 1.0), ("Y", 1.0), ("Z", delta)):
            pauli = ["I"] * nqubits
            pauli[i] = pauli[i + 1] = letter
            terms["".join(pauli)] = coefficient
    return terms


def plaquette_terms() -> dict:
    """
    A 3x3-vertex Z2 lattice gauge model (12 links): ``-X`` on every link,
    ``-ZZZZ`` on every plaquette and ``-XXX(X)`` on every vertex but one.
    Its weight-4 terms stop two-site DMRG without a mixer.
    """
    links = [("h", x, y) for y in range(3) for x in range(2)]
    links += [("v", x, y) for y in range(2) for x in range(3)]
    index = {link: i for i, link in enumerate(links)}

    def string(letter, chosen):
        chars = ["I"] * len(links)
        for link in chosen:
            chars[index[link]] = letter
        return "".join(chars)

    terms = {string("X", [link]): -1.0 for link in links}
    for c in range(2):
        for r in range(2):
            square = [("h", c, r), ("h", c, r + 1), ("v", c, r), ("v", c + 1, r)]
            terms[string("Z", square)] = -2.5
    for y in range(3):
        for x in range(3):
            if (x, y) == (2, 2):
                continue
            star = [("h", x - 1, y), ("h", x, y), ("v", x, y - 1), ("v", x, y)]
            terms[string("X", [link for link in star if link in index])] = -2.0
    return terms


def test_pauli_sum_mpo_is_the_pauli_sum():
    rng = np.random.default_rng(0)
    terms = {"".join(rng.choice(list("IXYZ"), size=5)): rng.normal() for _ in range(12)}
    terms["IIIII"] = 0.3
    engine = TenpyEngine()
    mpo = engine.pauli_sum_mpo(terms)
    assert mpo.sites[0].shape[0] == 1 and mpo.sites[-1].shape[2] == 1
    np.testing.assert_allclose(mpo_matrix(engine, mpo), dense(terms), atol=1e-12)


def test_pauli_sum_mpo_bond_does_not_grow_with_the_chain():
    bonds = [
        TenpyEngine().pauli_sum_mpo(xxz_terms(n)).sites[n // 2].shape[0]
        for n in (8, 16, 32)
    ]
    assert bonds[0] == bonds[1] == bonds[2] == 5


def test_expectation_matches_quimb():
    circuit = KickedIsing(nqubits=6)
    observable = {"ZZIIII": 1.0, "IXYIZI": -0.5, "XIIIIX": 0.25}
    values = [
        HSMPO(circuit, tn_engine=engine, progress=False).expectation(observable)
        for engine in (QuimbEngine(svd_cutoff=0.0), TenpyEngine(svd_cutoff=0.0))
    ]
    assert values[0] == pytest.approx(values[1], abs=1e-10)


def test_dmrg_reaches_the_exact_ground_state():
    n = 8
    terms = xxz_terms(n)
    exact = np.linalg.eigvalsh(dense(terms))[0]
    np.random.seed(1)
    hsmpo = HSMPO(
        HardwareEfficient(nqubits=n, nlayers=2), tn_engine=TenpyEngine(), progress=False
    )
    result = hsmpo.minimize_expectation(
        terms, bond_dims=[4, 8, 16], tol=1e-12, max_sweeps=20, verbosity=0
    )
    assert result["converged"]
    assert result["energy"] == pytest.approx(exact, abs=1e-9)
    assert isinstance(result["ground_state"], SiteMPS)
    assert result["energy_history"][-1] == pytest.approx(result["energy"], abs=1e-9)
    # The HSMPO now measures the optimized state.
    assert hsmpo.expectation(terms) == pytest.approx(exact, abs=1e-9)


def test_dmrg_leaves_a_product_state_on_weight_four_terms():
    terms = plaquette_terms()
    exact = ground_energy(terms)
    plus = Circuit(12)
    for qubit in range(12):
        plus.add(gates.H(qubit))
    hsmpo = HSMPO(
        Circuit(12), initial_state=plus, tn_engine=TenpyEngine(), progress=False
    )
    result = hsmpo.minimize_expectation(
        terms, bond_dims=[8, 16, 32], tol=1e-12, max_sweeps=30, verbosity=0
    )
    assert result["energy"] == pytest.approx(exact, abs=1e-8)
    # The returned state is canonical, so the shared kernels measure it right.
    assert hsmpo.expectation(terms) == pytest.approx(exact, abs=1e-8)


def test_truncated_dmrg_state_is_measured_right():
    """At a bond dimension too small for the ground state, the state DMRG hands
    back is still normalized and canonical, so the HSMPO measures its energy."""
    terms = plaquette_terms()
    plus = Circuit(12)
    for qubit in range(12):
        plus.add(gates.H(qubit))
    hsmpo = HSMPO(
        Circuit(12), initial_state=plus, tn_engine=TenpyEngine(), progress=False
    )
    result = hsmpo.minimize_expectation(
        terms, bond_dims=2, tol=1e-12, max_sweeps=4, verbosity=0
    )
    assert hsmpo.tn_engine.squared_norm(result["ground_state"]) == pytest.approx(1.0)
    assert hsmpo.expectation(terms) == pytest.approx(result["energy"], abs=1e-8)


def test_dmrg_in_a_clifford_frame():
    """Terms dressed by the circuit's Clifford gates: same ground energy."""
    n = 6
    terms = xxz_terms(n)
    exact = np.linalg.eigvalsh(dense(terms))[0]
    frame = Circuit(n)
    for qubit in range(n):
        frame.add(gates.H(qubit))
    for qubit in range(n - 1):
        frame.add(gates.CNOT(qubit, qubit + 1))
    frame.add(gates.S(2))
    hsmpo = HSMPO(frame, tn_engine=TenpyEngine(), progress=False)
    result = hsmpo.minimize_expectation(
        terms, bond_dims=[8, 16], tol=1e-12, max_sweeps=20, verbosity=0
    )
    assert result["energy"] == pytest.approx(exact, abs=1e-9)
    assert hsmpo.expectation(terms) == pytest.approx(exact, abs=1e-9)


def test_without_mixer_runs():
    terms = xxz_terms(6)
    exact = np.linalg.eigvalsh(dense(terms))[0]
    np.random.seed(2)
    hsmpo = HSMPO(
        HardwareEfficient(nqubits=6, nlayers=2),
        tn_engine=TenpyEngine(mixer=False),
        progress=False,
    )
    result = hsmpo.minimize_expectation(
        terms, bond_dims=[8, 16], tol=1e-12, max_sweeps=20, verbosity=0
    )
    assert result["energy"] == pytest.approx(exact, abs=1e-8)
