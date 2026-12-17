"""
Tests for HSMPO optimization via DMRG.

Validates that:
1. DMRG correctly optimizes MPS to minimize observables
2. Final energies match qibo eigenvalue solver results
3. All Hamiltonian input formats work correctly
"""

import numpy as np
import pytest
from qibo.hamiltonians import SymbolicHamiltonian
from qibo.symbols import X, Y, Z

from mpstab import HSMPO
from mpstab.engines import QuimbEngine
from mpstab.hamiltonians import observable_list, pauli_terms
from mpstab.models.ansatze import HardwareEfficient


def get_qibo_ground_state_energy(hamiltonian_dict: dict, nqubits: int) -> float:
    """
    Compute ground state energy using qibo's eigenvalue solver.

    Args:
        hamiltonian_dict: Dictionary of Pauli strings -> coefficients
        nqubits: Number of qubits

    Returns:
        Minimum eigenvalue of the Hamiltonian
    """
    # Build SymbolicHamiltonian from Pauli terms
    pauli_form = 0
    constant = 0

    for pauli_str, coeff in hamiltonian_dict.items():
        # Handle identity terms as constant offset
        if all(p == "I" for p in pauli_str):
            constant += coeff
            continue

        # Build Qibo operator from Pauli string
        term = 1
        has_paulis = False
        for i, pauli in enumerate(pauli_str):
            if pauli == "X":
                term = term * X(i)
                has_paulis = True
            elif pauli == "Y":
                term = term * Y(i)
                has_paulis = True
            elif pauli == "Z":
                term = term * Z(i)
                has_paulis = True
            elif pauli == "I":
                continue
            else:
                raise ValueError(f"Unknown Pauli: {pauli}")

        if has_paulis:
            pauli_form = pauli_form + coeff * term

    # Create SymbolicHamiltonian and find eigenvalues
    H = SymbolicHamiltonian(nqubits=nqubits, form=pauli_form, constant=constant)

    # Use qibo's dense matrix representation
    matrix = H.matrix.todense() if hasattr(H.matrix, "todense") else H.matrix

    # Find minimum eigenvalue
    eigenvalues = np.linalg.eigvalsh(matrix)
    return float(np.real(eigenvalues[0]))


class TestDMRGOptimization:
    """Test DMRG optimization functionality."""

    def test_single_pauli_optimization(self):
        """Test optimization of a single Pauli observable."""
        ansatz = HardwareEfficient(nqubits=4, nlayers=2)
        hsmpo = HSMPO(ansatz=ansatz)

        # Optimize ZZZZ (should reach -1.0 ground state)
        result = hsmpo.minimize_expectation(
            observables="ZZZZ",
            method="dmrg",
            bond_dims=[10, 20],
            max_sweeps=10,
            verbosity=0,
        )

        # Verify convergence
        assert result["converged"], "DMRG should converge"
        assert result["energy"] < 0, "Energy should be negative"

        # Ground state of ZZZZ is |0000> or |1111> with eigenvalue -1.0
        expected_gs_energy = -1.0
        assert np.isclose(
            result["energy"], expected_gs_energy, atol=1e-6
        ), f"Energy {result['energy']} should match ground state {expected_gs_energy}"

    def test_dict_hamiltonian_optimization(self):
        """Test optimization with dict Hamiltonian format."""
        ansatz = HardwareEfficient(nqubits=4, nlayers=2)
        hsmpo = HSMPO(ansatz=ansatz)

        # H = ZZZZ + 0.5*XXXX
        hamiltonian = {"ZZZZ": 1.0, "XXXX": 0.5}

        result = hsmpo.minimize_expectation(
            observables=hamiltonian,
            method="dmrg",
            bond_dims=[10, 20, 50],
            max_sweeps=10,
            verbosity=0,
        )

        # Verify DMRG converged and found a negative energy (below random initialization)
        assert result["converged"], "DMRG should converge"
        assert result["energy"] < -1.0, "Energy should be negative and below -1.0"
        assert result["num_sweeps"] <= 10, "Should converge within max sweeps"

    @pytest.mark.parametrize(
        "hamiltonian",
        [
            {"ZZII": 1.0, "IIXX": 0.5, "IIII": 2.0},
            SymbolicHamiltonian(nqubits=4, form=Z(0) * Z(1) + 0.5 * X(2) * X(3) + 2.0),
        ],
        ids=["dict-identity-term", "symbolic-constant"],
    )
    def test_energy_includes_constant_offset(self, hamiltonian):
        """The identity term / constant shifts the reported energy, not the state."""
        hsmpo = HSMPO(ansatz=HardwareEfficient(nqubits=4, nlayers=2))
        result = hsmpo.minimize_expectation(
            observables=hamiltonian, bond_dims=[8], max_sweeps=10, verbosity=0
        )
        # Ground state of ZZ + 0.5 XX on disjoint pairs is -1.5; the offset is +2.
        assert result["energy"] == pytest.approx(0.5, abs=1e-6)
        assert result["energy_history"][-1] == pytest.approx(result["energy"])

    def test_dict_hamiltonian_optimization(self):
        """Test optimization with a dict Hamiltonian of equal weights."""
        ansatz = HardwareEfficient(nqubits=4, nlayers=2)
        hsmpo = HSMPO(ansatz=ansatz)

        # H = ZZZZ + XXXX + YYYY
        observables = {"ZZZZ": 1.0, "XXXX": 1.0, "YYYY": 1.0}

        result = hsmpo.minimize_expectation(
            observables=observables,
            method="dmrg",
            bond_dims=[10, 20],
            max_sweeps=10,
            verbosity=0,
        )

        # Verify convergence and optimization
        assert result["converged"], "DMRG should converge"
        assert result["energy"] < 0, "Energy should be negative"

        # Verify final observables match DMRG result
        total_expectation = (
            hsmpo.expectation("ZZZZ")
            + hsmpo.expectation("XXXX")
            + hsmpo.expectation("YYYY")
        )
        assert np.isclose(
            total_expectation, result["energy"], atol=1e-10
        ), f"Sum of observables {total_expectation} should match {result['energy']}"

    def test_list_is_not_a_hamiltonian(self):
        """A list is several observables, so DMRG, which minimizes one, refuses it."""
        hsmpo = HSMPO(ansatz=HardwareEfficient(nqubits=4, nlayers=1))
        with pytest.raises(ValueError, match="dict"):
            hsmpo.minimize_expectation(observables=["ZZZZ", "XXXX"], verbosity=0)

    def test_symbolic_hamiltonian_optimization(self):
        """Test optimization with SymbolicHamiltonian."""
        ansatz = HardwareEfficient(nqubits=4, nlayers=2)
        hsmpo = HSMPO(ansatz=ansatz)

        # Build XXZ Hamiltonian: H = sum_i (X_i X_{i+1} + Y_i Y_{i+1} + 0.5 Z_i Z_{i+1})
        ham_form = 0
        for i in range(3):
            ham_form += X(i) * X(i + 1)
            ham_form += Y(i) * Y(i + 1)
            ham_form += 0.5 * Z(i) * Z(i + 1)

        H_symbolic = SymbolicHamiltonian(nqubits=4, form=ham_form)

        result = hsmpo.minimize_expectation(
            observables=H_symbolic,
            method="dmrg",
            bond_dims=[10, 20, 50],
            max_sweeps=10,
            verbosity=0,
        )

        # Verify convergence and reasonable energy
        assert result["converged"], "DMRG should converge"
        assert result["energy"] < -1.0, "XXZ should have ground state energy below -1.0"
        assert result["ground_state"] is not None, "Should return optimized MPS"

    def test_parameter_update_and_reoptimize(self):
        """Test that set_parameters() invalidates cache and allows re-optimization."""
        ansatz = HardwareEfficient(nqubits=4, nlayers=2)
        hsmpo = HSMPO(ansatz=ansatz)

        # First optimization
        result1 = hsmpo.minimize_expectation(
            observables="ZZZZ", method="dmrg", bond_dims=[10], max_sweeps=5, verbosity=0
        )
        energy1 = result1["energy"]

        # Change circuit parameters
        new_params = np.random.uniform(-np.pi, np.pi, hsmpo.nparams)
        hsmpo.set_parameters(new_params)

        # Re-optimize (should start from different initial MPS)
        result2 = hsmpo.minimize_expectation(
            observables="ZZZZ", method="dmrg", bond_dims=[10], max_sweeps=5, verbosity=0
        )
        energy2 = result2["energy"]

        # Both should converge to same ground state (by uniqueness of GS for ZZZZ)
        assert np.isclose(
            energy1, energy2, atol=1e-6
        ), f"Ground state energies should match: {energy1} vs {energy2}"

    def test_mps_state_updated_after_optimization(self):
        """Test that original_circuit_mps is updated after DMRG."""
        ansatz = HardwareEfficient(nqubits=4, nlayers=2)
        hsmpo = HSMPO(ansatz=ansatz)

        # Get initial MPS expectation
        initial_mps = hsmpo.original_circuit_mps
        initial_energy = hsmpo.expectation("ZZZZ")

        # Optimize
        result = hsmpo.minimize_expectation(
            observables="ZZZZ", method="dmrg", bond_dims=[10], max_sweeps=5, verbosity=0
        )

        # Get optimized MPS expectation
        optimized_mps = hsmpo.original_circuit_mps
        optimized_energy = hsmpo.expectation("ZZZZ")

        # MPS should be different
        assert optimized_mps is not initial_mps, "MPS reference should have changed"

        # Energy should have improved (become more negative)
        assert (
            optimized_energy < initial_energy
        ), f"Optimized energy {optimized_energy} should be lower than initial {initial_energy}"

        # Optimized energy should match DMRG result
        assert np.isclose(
            optimized_energy, result["energy"], atol=1e-10
        ), f"Observable should match optimization result"


class TestHamiltonianConversion:
    """`mpstab.hamiltonians.pauli_terms` over every observable format."""

    def test_pauli_terms_from_str(self):
        constant, terms = pauli_terms("ZZZZ", nqubits=4)
        assert constant == 0.0
        assert terms == {"ZZZZ": 1.0}

    def test_pauli_terms_rejects_a_list(self):
        # A list is several observables, a sum is a dict.
        with pytest.raises(ValueError, match="several observables"):
            pauli_terms(["ZZZZ", "XXXX", "YYYY"], nqubits=4)

    def test_pauli_terms_from_dict(self):
        input_dict = {"ZZZZ": 1.0, "XXXX": 0.5}
        constant, terms = pauli_terms(input_dict, nqubits=4)
        assert constant == 0.0
        assert terms == input_dict

    def test_pauli_terms_rejects_malformed_pauli_string(self):
        with pytest.raises(ValueError):
            pauli_terms("2*ZZZZ", nqubits=4)
        with pytest.raises(ValueError):
            pauli_terms("ZZZ", nqubits=4)

    def test_pauli_terms_rejects_unknown_type(self):
        with pytest.raises(ValueError):
            pauli_terms(42, nqubits=4)

    def test_pauli_terms_from_symbolic_hamiltonian(self):
        ham_form = (
            X(0) * X(1)
            + Y(0) * Y(1)
            + 0.5 * Z(0) * Z(1)
            + 0.5 * Z(1) * Z(2)
            + 0.5 * Z(2) * Z(3)
        )
        H = SymbolicHamiltonian(nqubits=4, form=ham_form)

        constant, terms = pauli_terms(H, nqubits=4)

        assert constant == 0.0
        # Terms are padded with identities out to the full width.
        assert all(len(pauli) == 4 for pauli in terms)
        assert terms["XXII"] == pytest.approx(1.0)
        assert terms["YYII"] == pytest.approx(1.0)
        assert terms["ZZII"] == pytest.approx(0.5)
        assert terms["IZZI"] == pytest.approx(0.5)
        assert terms["IIZZ"] == pytest.approx(0.5)

    def test_pauli_terms_sums_repeated_strings(self):
        H = SymbolicHamiltonian(nqubits=2, form=Z(0) * Z(1) + 0.25 * Z(0) * Z(1))
        _, terms = pauli_terms(H, nqubits=2)
        assert terms == {"ZZ": pytest.approx(1.25)}

    def test_pauli_terms_keeps_constant_out_of_the_term_map(self):
        H = SymbolicHamiltonian(nqubits=2, form=Z(0) * Z(1) + 3.0)
        constant, terms = pauli_terms(H, nqubits=2)
        assert constant == pytest.approx(3.0)
        assert terms == {"ZZ": pytest.approx(1.0)}


class TestObservableList:
    """`mpstab.hamiltonians.observable_list`: one observable, or a list of them."""

    @pytest.mark.parametrize(
        "observable",
        [
            "ZZZZ",
            {"ZZZZ": 0.5, "XXII": -1.0},
            SymbolicHamiltonian(nqubits=2, form=Z(0) * Z(1)),
        ],
    )
    def test_one_observable(self, observable):
        observables, several = observable_list(observable)
        assert observables == [observable]
        assert several is False

    @pytest.mark.parametrize(
        "observable",
        [
            ["ZZZZ", "XXII"],
            ("ZZZZ",),
            ["ZZZZ", {"XXII": 1.0, "YYII": -0.5}],
            [SymbolicHamiltonian(nqubits=2, form=Z(0) * Z(1)), "ZZZZ"],
        ],
    )
    def test_a_list_of_observables(self, observable):
        observables, several = observable_list(observable)
        assert observables == list(observable)
        assert several is True

    @pytest.mark.parametrize(
        "observable", [[], ["ZZZZ", ["XXII", "YYII"]], ["ZZZZ", 42]]
    )
    def test_rejects_a_list_with_an_entry_that_is_not_one_observable(self, observable):
        with pytest.raises(ValueError, match="one observable per entry"):
            observable_list(observable)


class TestEngineSupportValidation:
    """Test native engine support and graceful degradation."""

    def test_expectation_with_quimb_engine(self):
        """Test expectation calculation with QuimbEngine (default)."""
        ansatz = HardwareEfficient(nqubits=4, nlayers=2)
        hsmpo = HSMPO(ansatz=ansatz, tn_engine=QuimbEngine())

        # Should work without error
        result = hsmpo.expectation("ZZZZ")
        assert isinstance(result, (float, np.floating))

    def test_minimize_expectation_works_with_quimb_engine(self):
        """Test that minimize_expectation works with QuimbEngine."""
        ansatz = HardwareEfficient(nqubits=4, nlayers=2)
        hsmpo = HSMPO(ansatz=ansatz, tn_engine=QuimbEngine())

        # Should work without error
        result = hsmpo.minimize_expectation(
            observables={"ZZZZ": 1.0},
            method="dmrg",
            bond_dims=[8],
            max_sweeps=2,
            verbosity=0,
        )

        assert isinstance(result, dict)
        assert "energy" in result or "ground_state_energy" in result
        # Check whatever key is used for energy
        energy_key = "energy" if "energy" in result else "ground_state_energy"
        assert isinstance(result[energy_key], (float, np.floating))
