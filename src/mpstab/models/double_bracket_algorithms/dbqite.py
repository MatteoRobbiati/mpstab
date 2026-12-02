"""Double-bracket quantum imaginary-time evolution (DB-QITE) on an MPS."""

import time
from typing import Sequence

import numpy as np
import quimb.tensor as qtn

from mpstab.engines import QuimbEngine
from mpstab.engines.tensor_networks._core.linalg import Linalg
from mpstab.hamiltonians import Observable, pauli_terms
from mpstab.models.double_bracket_algorithms.evolution import BlockTEBD
from mpstab.models.double_bracket_algorithms.mps import EXACT_SVD, ArrayMPS, overlap


class DBQITE:
    """
    Emulator of double-bracket quantum imaginary-time evolution.

    One DB-QITE step with the first-order group commutator maps

    .. code-block:: text

        |psi'> = e^{i t H} e^{i t psi} e^{-i t H} |psi>,   t = sqrt(s),

    with ``psi = |psi><psi|`` the state itself. On a quantum computer the
    reflection ``e^{i t psi}`` is compiled from the circuit that prepared
    ``|psi>``, so the depth grows as ``3^k`` with the step number ``k``. Since
    ``e^{i t psi} = 1 + (e^{i t} - 1) |psi><psi|`` the same map is exactly

    .. code-block:: text

        |psi'> = |psi> + (e^{i t} - 1) <psi|e^{-i t H}|psi> e^{i t H} |psi>,

    one forward evolution, one overlap and one compressed sum per step: the
    emulation cost is linear in the number of steps. The identity holds for
    any unitary in place of ``e^{-i t H}``, Trotterized ones included.

    ``e^{i t H}`` runs as fourth-order block TEBD
    (:class:`~mpstab.models.double_bracket_algorithms.evolution.BlockTEBD`) with true-SVD
    truncation; all discarded weight is accumulated in :attr:`lost`.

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

    Example::

        from mpstab.models.double_bracket_algorithms import DBQITE

        n = 8
        H = {"I" * j + "ZZ" + "I" * (n - j - 2): -1.0 for j in range(n - 1)}
        H.update({"I" * j + "X" + "I" * (n - j - 1): -1.0 for j in range(n)})
        sim = DBQITE(H, n, initial_state=[0] * n, max_bond_dimension=32)
        sim.run(steps=5)
        print(sim.energy() < sim.history[0]["energy"])
        # True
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
        self.evolution = BlockTEBD(
            self.terms, nqubits, order=order, reverse_layers=reverse_layers
        )
        if isinstance(initial_state, qtn.MatrixProductState):
            self.state = initial_state.copy()
        else:
            self.state = ArrayMPS.product(initial_state).to_quimb()
        self.lost = 0.0
        self._hamiltonian_mpo = None
        self.history = [
            dict(
                step=0,
                energy=self.energy(),
                s=0.0,
                lost=0.0,
                max_bond=self.state.max_bond(),
                time=0.0,
            )
        ]

    # -- observables ---------------------------------------------------------

    def energy(self, state: qtn.MatrixProductState | None = None) -> float:
        """``<H>`` on ``state`` (the current state by default), normalized."""
        state = self.state if state is None else state
        paulis = list(self.terms)
        values = self.engine.pauli_expvals(state, paulis)
        return self.constant + float(np.dot([self.terms[p] for p in paulis], values))

    @property
    def hamiltonian_mpo(self):
        """The MPO of ``H`` without its constant, compressed exactly."""
        if self._hamiltonian_mpo is None:
            mpo = self.engine.pauli_sum_mpo(self.terms)
            mpo.compress(cutoff=1e-14)
            self._hamiltonian_mpo = mpo
        return self._hamiltonian_mpo

    # -- steps ---------------------------------------------------------------

    def step(self, s: float) -> dict:
        """One DB-QITE step of duration ``s``; returns its history record."""
        start = time.perf_counter()
        t = float(np.sqrt(s))
        evolved = ArrayMPS.from_quimb(self.state, linalg=self.linalg)
        self.evolution.evolve(
            evolved, t, self.dt, self.chi, self.cutoff, self.trotter_steps
        )
        self._combine(evolved, t, start)
        return self.history[-1]

    def grid_step(self, s_values: Sequence[float]) -> dict:
        """
        One DB-QITE step with the lowest-energy ``s`` among ``s_values``, each
        candidate built and measured. Unlike :meth:`greedy_step` this needs no
        assumption on the evolution, so it is the choice when the evolution is
        a fixed Trotter circuit (``trotter_steps``) that does not commute
        with ``H``.
        """
        start = time.perf_counter()
        state, lost = self.state, self.lost
        best = None
        for s in s_values:
            self.state, self.lost = state, lost
            self.step(float(s))
            record = self.history.pop()
            if best is None or record["energy"] < best[0]["energy"]:
                best = (record, self.state, self.lost)
        record, self.state, self.lost = best
        record = dict(record, step=len(self.history), time=time.perf_counter() - start)
        self.history.append(record)
        return record

    def greedy_step(
        self,
        t_max: float = 1.2,
        t_min: float = 0.01,
        ratio: float = 1.2,
        patience: int = 3,
    ) -> dict:
        """
        One DB-QITE step with the energy-optimal duration ``s = t^2``.

        ``e^{i t H}`` commutes with ``H``, so the energy after the step is
        exactly ``E + 2 Re(c h) + |c|^2 E`` with ``g = <psi|e^{i t H}|psi>``,
        ``h = <psi|H e^{i t H}|psi>`` and ``c = (e^{i t} - 1) conj(g)``. One
        evolution, checked at geometrically spaced times ``t_min, t_min *
        ratio, ... <= t_max``, gives the whole landscape; it stops once the
        energy has risen for ``patience`` checkpoints past its minimum.

        Returns:
            The step's history record; ``s`` is 0 when no checkpoint lowers
            the energy, and the state is then left unchanged.
        """
        start = time.perf_counter()
        energy = self.energy() - self.constant
        bra = [
            a.conj() for a in ArrayMPS.from_quimb(self.state, canonical=False).arrays
        ]
        h_state = self.hamiltonian_mpo.apply(self.state)
        h_bra = [a.conj() for a in ArrayMPS.from_quimb(h_state, canonical=False).arrays]
        evolved = ArrayMPS.from_quimb(self.state, linalg=self.linalg)
        best_energy, best_t, best_state = energy, 0.0, None
        # round-off margin: an eigenstate must not take a do-nothing step
        tolerance = 1e-12 * max(1.0, abs(energy))
        rising, previous = 0, 0.0
        checkpoint = t_min
        while checkpoint <= t_max + 1e-12:
            self.evolution.evolve(
                evolved, checkpoint - previous, self.dt, self.chi, self.cutoff
            )
            previous = checkpoint
            norm = np.sqrt(evolved.norm2())
            g = overlap(bra, evolved.arrays, conjugated=True) / norm
            h = overlap(h_bra, evolved.arrays, conjugated=True) / norm
            c = (np.exp(1j * checkpoint) - 1.0) * np.conj(g)
            norm2 = 1 + 2 * (c * g).real + abs(c) ** 2
            predicted = (energy + 2 * (c * h).real + abs(c) ** 2 * energy) / norm2
            if predicted < best_energy - tolerance:
                best_energy, best_t = predicted, checkpoint
                best_state = ArrayMPS(
                    evolved.arrays, center=evolved.center, linalg=self.linalg
                )
                best_state.discarded = evolved.discarded
                rising = 0
            elif best_state is not None:
                rising += 1
                if rising >= patience:
                    break
            checkpoint *= ratio
        if best_state is None:
            self.history.append(
                dict(
                    self.history[-1],
                    step=len(self.history),
                    s=0.0,
                    time=time.perf_counter() - start,
                )
            )
            return self.history[-1]
        self._combine(best_state, best_t, start, best_energy + self.constant)
        return self.history[-1]

    def run(self, steps: int, s: float | Sequence[float] | None = None, **greedy):
        """
        ``steps`` DB-QITE steps: greedy (``s=None``, options as in
        :meth:`greedy_step`), a constant ``s``, or a schedule ``s[k]``.

        Returns:
            :attr:`history`.
        """
        for k in range(steps):
            if s is None:
                self.greedy_step(**greedy)
            elif np.isscalar(s):
                self.step(float(s))
            else:
                self.step(float(s[k]))
        return self.history

    def _combine(self, evolved: ArrayMPS, t: float, start: float, predicted=None):
        """``|psi> + (e^{it} - 1) <psi|e^{-itH}|psi> e^{itH}|psi>``, compressed."""
        lost = evolved.discarded
        phi = evolved.to_quimb()
        phi.normalize()
        coefficient = (np.exp(1j * t) - 1.0) * np.conj(complex(self.state.H @ phi))
        phi.multiply_(coefficient, spread_over=1)
        new = self.state.add_MPS(phi)
        before = float(np.real(new.H @ new))
        new.compress(max_bond=self.chi, cutoff=self.cutoff)
        lost += 1.0 - float(np.real(new.H @ new)) / before
        new.normalize()
        self.state = new
        self.lost += lost
        self.history.append(
            dict(
                step=len(self.history),
                energy=self.energy(),
                s=t * t,
                lost=self.lost,
                max_bond=new.max_bond(),
                time=time.perf_counter() - start,
                predicted=predicted,
            )
        )
