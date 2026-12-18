"""Double-bracket preparation of multiple excited states (DB-MEX) on MPSs."""

import time
from typing import Sequence

import numpy as np
import quimb.tensor as qtn

from mpstab.models.double_bracket_algorithms.base import DoubleBracketEmulator
from mpstab.models.double_bracket_algorithms.mps import ArrayMPS


class DBMEX(DoubleBracketEmulator):
    """
    Emulator of the double-bracket algorithm for multiple excited states
    (DB-MEX, arXiv:2611.22774).

    DB-MEX evolves ``r`` orthonormal states ``|phi_q>`` with weights ``w_0 >=
    ... >= w_{r-1} > 0`` along the flow of the ensemble ``Omega = sum_q w_q
    |phi_q><phi_q|``, all with the same unitary, so they stay orthonormal.
    One step with the group commutator maps every state as

    .. code-block:: text

        |phi_q'> = e^{i t H} e^{i t Omega} e^{-i t H} |phi_q>,   t = sqrt(s),

    and lowers the weighted energy ``sum_q w_q <phi_q|H|phi_q>``. With distinct
    weights state ``q`` flows to the eigenstate ``q``; with equal weights the
    states flow to the span of the lowest ``r`` eigenstates, and
    :meth:`subspace_energies` diagonalizes ``H`` in it.

    On a quantum computer ``e^{i t Omega}`` is compiled from the circuit that
    prepared the states, so the depth grows as ``3^k``. Here it is a rank-``r``
    update, ``1 + sum_q (e^{i t w_q} - 1) |phi_q><phi_q|``
    (:meth:`~mpstab.models.double_bracket_algorithms.base.DoubleBracketEmulator.phases`):
    a step costs ``2 r`` evolutions and ``r`` compressed sums of ``r + 1``
    terms, whatever the step number. With ``r = 1`` and ``w_0 = 1`` it is
    DB-QITE.

    Args:
        hamiltonian, nqubits: as
            :class:`~mpstab.models.double_bracket_algorithms.base.DoubleBracketEmulator`.
        initial_states: orthonormal states, each as computational-basis bits
            or a quimb MPS.
        weights: one positive weight per state, non-increasing; equal by
            default.
        Others: as
            :class:`~mpstab.models.double_bracket_algorithms.base.DoubleBracketEmulator`.

    Attributes:
        states: the current states, normalized quimb MPSs; :attr:`state` is
            the first.

    Example::

        from mpstab.models.double_bracket_algorithms import DBMEX

        n = 6
        H = {"I" * j + "ZZ" + "I" * (n - j - 2): -1.0 for j in range(n - 1)}
        H.update({"I" * j + "X" + "I" * (n - j - 1): -1.0 for j in range(n)})
        sim = DBMEX(H, n, [[0] * n, [1] + [0] * (n - 1)], weights=[1.0, 0.5])
        sim.run(steps=10, s=0.02)
        print(sim.weighted_energy() < sim.history[0]["weighted_energy"])
        # True
    """

    def __init__(
        self,
        hamiltonian,
        nqubits: int,
        initial_states: Sequence[Sequence[int] | qtn.MatrixProductState],
        weights: Sequence[float] | None = None,
        **kwargs,
    ):
        states = []
        for state in initial_states:
            if isinstance(state, qtn.MatrixProductState):
                state = state.copy()
                state.normalize()
            else:
                state = ArrayMPS.product(state).to_quimb()
            states.append(state)
        self.states = states
        self.weights = (
            np.ones(len(states)) if weights is None else np.asarray(weights, float)
        )
        if len(self.weights) != len(states):
            raise ValueError("one weight per state")
        if np.any(self.weights <= 0) or np.any(np.diff(self.weights) > 0):
            raise ValueError("weights must be positive and non-increasing")
        super().__init__(hamiltonian, nqubits, states[0], **kwargs)
        self.states[0] = self.state
        self.history[0]["s"] = 0.0

    # -- observables ---------------------------------------------------------

    def energies(self) -> np.ndarray:
        """``<phi_q|H|phi_q>`` of every state."""
        return np.array([self.energy(state) for state in self.states])

    def weighted_energy(self) -> float:
        """The cost DB-MEX lowers, ``sum_q w_q <phi_q|H|phi_q>``."""
        return float(np.dot(self.weights, self.energies()))

    def gram(self) -> np.ndarray:
        """Overlaps ``<phi_p|phi_q>``: the identity up to truncation."""
        return np.array([[complex(a.H @ b) for b in self.states] for a in self.states])

    def subspace_energies(self) -> np.ndarray:
        """
        Eigenvalues of ``H`` in the span of the states, from the generalized
        eigenproblem ``<phi_p|H|phi_q> c = E <phi_p|phi_q> c``.
        """
        h_states = [self.apply_hamiltonian(state) for state in self.states]
        h = np.array([[complex(a.H @ hb) for hb in h_states] for a in self.states])
        h = 0.5 * (h + h.conj().T) + self.constant * self.gram()
        gram = self.gram()
        gram = 0.5 * (gram + gram.conj().T)
        values, vectors = np.linalg.eigh(gram)
        basis = vectors / np.sqrt(values)
        return np.linalg.eigvalsh(basis.conj().T @ h @ basis)

    # -- steps ---------------------------------------------------------------

    def step(self, s: float) -> dict:
        """One DB-MEX step of duration ``s``; returns its history record."""
        start = time.perf_counter()
        t = float(np.sqrt(s))
        angles = t * self.weights
        references = self.states
        stepped = []
        for state in references:
            vector = self.evolve(state, -t)
            vector = self.phases(vector, references, angles)
            stepped.append(self.evolve(vector, t))
        self.states = stepped
        self.state = stepped[0]
        return self._append(start, s=s)

    def grid_step(self, s_values: Sequence[float]) -> dict:
        """One DB-MEX step with the lowest weighted energy among ``s_values``."""
        start = time.perf_counter()
        states, lost = self.states, self.lost
        best = None
        for s in s_values:
            self.states, self.state, self.lost = states, states[0], lost
            record = self.step(float(s))
            self.history.pop()
            if best is None or record["weighted_energy"] < best[0]["weighted_energy"]:
                best = (record, self.states, self.lost)
        record, self.states, self.lost = best
        self.state = self.states[0]
        record = dict(record, step=len(self.history), time=time.perf_counter() - start)
        self.history.append(record)
        return record

    def run(self, steps: int, s: float | Sequence[float]) -> list:
        """``steps`` steps of a constant ``s`` or of a schedule ``s[k]``."""
        for k in range(steps):
            self.step(float(s) if np.isscalar(s) else float(s[k]))
        return self.history

    def _record(self, **fields) -> dict:
        energies = self.energies()
        gram = self.gram()
        record = dict(
            step=len(getattr(self, "history", [])),
            energy=float(energies[0]),
            energies=energies,
            weighted_energy=float(np.dot(self.weights, energies)),
            orthogonality=float(np.max(np.abs(gram - np.eye(len(gram))))),
            lost=self.lost,
            max_bond=max(state.max_bond() for state in self.states),
        )
        record.update(fields)
        return record
