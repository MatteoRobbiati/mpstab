"""What every double-bracket emulator shares: the state, its evolutions and sums."""

import time
from typing import Sequence

import numpy as np
import quimb.tensor as qtn

from mpstab.engines import QuimbEngine
from mpstab.engines.tensor_networks._core.linalg import Linalg
from mpstab.hamiltonians import Observable, pauli_terms
from mpstab.models.double_bracket_algorithms.evolution import BlockTEBD
from mpstab.models.double_bracket_algorithms.mps import EXACT_SVD, ArrayMPS


class DoubleBracketEmulator:
    """
    The state of a double-bracket algorithm as an MPS, and the operations its
    recursions are made of.

    A double-bracket step combines Hamiltonian evolutions with phases about
    the current state, ``e^{i a psi} = 1 + (e^{i a} - 1) |psi><psi|``. On a
    quantum computer the phase is compiled from the circuit that prepared
    ``|psi>``, so the depth grows exponentially with the steps. Here it is a
    rank-one update, :meth:`phase`, and every step costs a fixed number of
    evolutions and compressed sums whatever the step number.

    Args:
        hamiltonian: any format :func:`~mpstab.hamiltonians.pauli_terms`
            accepts, with local terms (at most four consecutive sites).
        nqubits: number of qubits.
        initial_state: computational-basis bits, or a quimb MPS.
        max_bond_dimension: bond cap of every operation, ``None`` for none.
        dt: Trotter step of the evolutions.
        order: Trotter order, 2 or 4.
        cutoff: truncation cutoff, relative discarded squared weight
            (mpstab's ``"rsum2"`` rule).
        trotter_steps: a fixed number of Trotter steps per evolution, whatever
            its duration, as a compiled circuit does; ``None`` uses steps of
            at most ``dt``.
        reverse_layers: layer order of the Trotter steps, see
            :class:`~mpstab.models.double_bracket_algorithms.evolution.BlockTEBD`.
        linalg: factorization backend of the evolutions; true SVD on the CPU
            by default, a GPU backend such as
            :class:`~mpstab.engines.tensor_networks._core.linalg.CupyLinalg`
            to run them on a GPU.

    Attributes:
        state: the current state, a normalized quimb MPS.
        lost: squared weight discarded by every truncation so far.
        history: one record per step, the initial state first.
    """

    def __init__(
        self,
        hamiltonian: Observable,
        nqubits: int,
        initial_state: Sequence[int] | qtn.MatrixProductState,
        max_bond_dimension: int | None = 64,
        dt: float = 0.05,
        order: int = 4,
        cutoff: float = 1e-16,
        trotter_steps: int | None = None,
        reverse_layers: bool = False,
        linalg: Linalg = EXACT_SVD,
    ):
        self.trotter_steps, self.linalg = trotter_steps, linalg
        self.nqubits = nqubits
        self.constant, self.terms = pauli_terms(hamiltonian, nqubits)
        self.chi, self.dt, self.cutoff = max_bond_dimension, dt, cutoff
        self.engine = QuimbEngine(svd_cutoff=cutoff)
        self._evolution_options = dict(order=order, reverse_layers=reverse_layers)
        self._evolution = None
        if isinstance(initial_state, qtn.MatrixProductState):
            self.state = initial_state.copy()
            self.state.normalize()
        else:
            self.state = ArrayMPS.product(initial_state).to_quimb()
        self.lost = 0.0
        self._hamiltonian_mpo = None
        self.history = [self._record(step=0, time=0.0)]

    # -- observables ---------------------------------------------------------

    def energy(self, state: qtn.MatrixProductState | None = None) -> float:
        """``<H>`` on ``state`` (the current state by default), normalized."""
        state = self.state if state is None else state
        paulis = list(self.terms)
        values = self.engine.pauli_expvals(state, paulis)
        return self.constant + float(np.dot([self.terms[p] for p in paulis], values))

    def energy_variance(self, state: qtn.MatrixProductState | None = None):
        """``(<H>, <H^2> - <H>^2)`` on ``state`` (the current state by default)."""
        energy, variance, _ = self._moments(self.state if state is None else state)
        return energy, variance

    def _moments(self, state: qtn.MatrixProductState):
        """``(<H>, variance, H'|state>)``, with ``H'`` the Hamiltonian without its constant."""
        h_state = self.apply_hamiltonian(state)
        mean = float(np.real(state.H @ h_state))
        square = float(np.real(h_state.H @ h_state))
        return self.constant + mean, max(square - mean**2, 0.0), h_state

    def apply_hamiltonian(
        self, state: qtn.MatrixProductState
    ) -> qtn.MatrixProductState:
        """``H|state>`` without the constant, compressed to the bond cap."""
        return self.hamiltonian_mpo.apply(
            state, compress=True, max_bond=self.chi, cutoff=self.cutoff
        )

    @property
    def hamiltonian_mpo(self):
        """The MPO of ``H`` without its constant, compressed exactly."""
        if self._hamiltonian_mpo is None:
            mpo = self.engine.pauli_sum_mpo(self.terms)
            mpo.compress(cutoff=1e-14)
            self._hamiltonian_mpo = mpo
        return self._hamiltonian_mpo

    @property
    def evolution(self) -> BlockTEBD:
        """
        The block TEBD of ``e^{i t H}``, built on first use: algorithms that
        never evolve, such as exact DB-QSP steps, accept terms of any width.
        """
        if self._evolution is None:
            self._evolution = BlockTEBD(
                self.terms, self.nqubits, **self._evolution_options
            )
        return self._evolution

    # -- operations ----------------------------------------------------------

    def evolve(self, state: qtn.MatrixProductState, t: float) -> qtn.MatrixProductState:
        """``e^{i t H} |state>``, by block TEBD; its discarded weight is added to :attr:`lost`."""
        evolved = ArrayMPS.from_quimb(state, linalg=self.linalg)
        self.evolution.evolve(
            evolved, t, self.dt, self.chi, self.cutoff, self.trotter_steps
        )
        self.lost += evolved.discarded
        return evolved.to_quimb()

    def combine(
        self,
        first: qtn.MatrixProductState,
        second: qtn.MatrixProductState,
        coefficient: complex,
    ) -> qtn.MatrixProductState:
        """``first + coefficient * second``, compressed and normalized."""
        second = second.copy()
        second.multiply_(coefficient, spread_over=1)
        total = first.add_MPS(second)
        before = float(np.real(total.H @ total))
        total.compress(max_bond=self.chi, cutoff=self.cutoff)
        self.lost += 1.0 - float(np.real(total.H @ total)) / before
        total.normalize()
        return total

    def phase(
        self,
        vector: qtn.MatrixProductState,
        reference: qtn.MatrixProductState,
        angle: float,
    ) -> qtn.MatrixProductState:
        """``e^{i angle |ref><ref|} |vector> = |vector> + (e^{i angle} - 1) <ref|vector> |ref>``."""
        coefficient = (np.exp(1j * angle) - 1.0) * complex(reference.H @ vector)
        return self.combine(vector, reference, coefficient)

    def phases(
        self,
        vector: qtn.MatrixProductState,
        references: Sequence[qtn.MatrixProductState],
        angles: Sequence[float],
    ) -> qtn.MatrixProductState:
        """
        ``e^{i sum_q angle_q |ref_q><ref_q|} |vector>`` for orthonormal
        references, ``|vector> + sum_q (e^{i angle_q} - 1) <ref_q|vector>
        |ref_q>``: one compression for the whole sum, normalized.
        """
        total = vector
        for reference, angle in zip(references, angles):
            term = reference.copy()
            coefficient = (np.exp(1j * angle) - 1.0) * complex(reference.H @ vector)
            term.multiply_(coefficient, spread_over=1)
            total = total.add_MPS(term)
        before = float(np.real(total.H @ total))
        total.compress(max_bond=self.chi, cutoff=self.cutoff)
        self.lost += 1.0 - float(np.real(total.H @ total)) / before
        total.normalize()
        return total

    def _record(self, **fields) -> dict:
        record = dict(
            step=len(getattr(self, "history", [])),
            energy=self.energy(),
            lost=self.lost,
            max_bond=self.state.max_bond(),
        )
        record.update(fields)
        return record

    def _append(self, start: float, **fields) -> dict:
        self.history.append(self._record(time=time.perf_counter() - start, **fields))
        return self.history[-1]
