"""Double-bracket quantum imaginary-time evolution (DB-QITE) on an MPS."""

import time
from typing import Sequence

import numpy as np

from mpstab.models.double_bracket_algorithms.base import DoubleBracketEmulator
from mpstab.models.double_bracket_algorithms.mps import ArrayMPS, overlap


class DBQITE(DoubleBracketEmulator):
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
        As :class:`~mpstab.models.double_bracket_algorithms.base.DoubleBracketEmulator`.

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

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.history[0]["s"] = 0.0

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
        self.lost += evolved.discarded
        phi = evolved.to_quimb()
        phi.normalize()
        coefficient = (np.exp(1j * t) - 1.0) * np.conj(complex(self.state.H @ phi))
        self.state = self.combine(self.state, phi, coefficient)
        self._append(start, s=t * t, predicted=predicted)
