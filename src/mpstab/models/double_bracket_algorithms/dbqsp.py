"""Double-bracket quantum signal processing (DB-QSP) on an MPS."""

import time
from typing import Sequence

import numpy as np

from mpstab.models.double_bracket_algorithms.base import DoubleBracketEmulator


class DBQSP(DoubleBracketEmulator):
    """
    Emulator of double-bracket quantum signal processing (arXiv:2504.01077).

    DB-QSP prepares ``p(H)|psi_0> / ||p(H)|psi_0>||`` for a polynomial given by
    its roots, ``p(x) ~ prod_k (x - z_k)``, without post-selection. Step ``k``
    multiplies the state by one factor,

    .. code-block:: text

        |psi_{k+1}> = e^{i theta_k psi_k} e^{s_k [psi_k, H]} |psi_k>
                    = (H - z_k)|psi_k> / ||(H - z_k)|psi_k>||,

    with ``psi_k = |psi_k><psi_k|``, ``E``, ``V`` the energy and variance of
    ``|psi_k>``, ``s_k = -arccos(|E - z_k| / sqrt(V + |E - z_k|^2)) / sqrt(V)``
    and ``theta_k = arg(E - z_k)``.

    On a quantum computer ``e^{s [psi, H]}`` is a product of ``N`` group
    commutators ``e^{i a psi} e^{i a H} e^{-i a psi} e^{-i a H}``, ``a =
    sqrt(|s| / N)``, which approximates it to ``O(sqrt(|s|^3 / N))``, and the
    phases about ``psi_k`` are compiled from the circuit that prepared it:
    the depth grows as ``(4N + 3)^k``. ``repetitions=N`` emulates that circuit,
    each phase as a rank-one update, at a cost linear in ``k``;
    ``repetitions=None`` applies the exact factor ``H - z_k`` instead.

    The norms multiply to ``||p(H)|psi_0>||``: :attr:`log_norm` keeps their
    logarithm, so that, with the thermofield double of
    :func:`~mpstab.models.double_bracket_algorithms.thermal.thermofield_double`,
    it estimates the partition function.

    Args:
        repetitions: group commutators per step, ``None`` for the exact step.
        Others: as
            :class:`~mpstab.models.double_bracket_algorithms.base.DoubleBracketEmulator`.

    Example::

        import numpy as np
        from mpstab.models.double_bracket_algorithms import DBQSP

        n = 8
        H = {"I" * j + "ZZ" + "I" * (n - j - 2): -1.0 for j in range(n - 1)}
        H.update({"I" * j + "X" + "I" * (n - j - 1): -1.0 for j in range(n)})
        sim = DBQSP(H, n, initial_state=[0] * n, max_bond_dimension=32)
        sim.run(roots=[2.0, 2.0, 2.0])   # (H - 2)^3: away from E = 2
        print(sim.energy() < sim.history[0]["energy"])
        # True
    """

    def __init__(self, *args, repetitions: int | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.repetitions = repetitions
        self.log_norm = 0.0
        self.history[0].update(root=None, s=0.0, theta=0.0, log_norm=0.0)

    def parameters(self, root: complex) -> tuple:
        """``(s, theta, log ||(H - root)|psi>||)`` of a step on the current state."""
        return self._parameters(root)[:3]

    def _parameters(self, root: complex) -> tuple:
        energy, variance, h_state = self._moments(self.state)
        distance = abs(energy - root)
        norm = np.sqrt(variance + distance**2)
        theta = float(np.angle(energy - root))
        if variance <= 0.0:  # an eigenstate: the factor is a phase
            return 0.0, theta, float(np.log(norm)), h_state
        s = -float(np.arccos(distance / norm)) / np.sqrt(variance)
        return s, theta, float(np.log(norm)), h_state

    def step(self, root: complex) -> dict:
        """Multiply the state by ``H - root``; returns the step's history record."""
        start = time.perf_counter()
        s, theta, log_norm, h_state = self._parameters(root)
        if self.repetitions is None:
            self.state = self.combine(h_state, self.state, self.constant - root)
        else:
            self.state = self._circuit_step(s, theta)
        self.log_norm += log_norm
        return self._append(
            start, root=complex(root), s=s, theta=theta, log_norm=self.log_norm
        )

    def run(self, roots: Sequence[complex]) -> list:
        """One step per root, in order; returns :attr:`history`."""
        for root in roots:
            self.step(root)
        return self.history

    def _circuit_step(self, s: float, theta: float):
        """``e^{i theta psi} (e^{i a psi} e^{i a H} e^{-i a psi} e^{-i a H})^N |psi>``."""
        reference = self.state
        a = np.sqrt(abs(s) / self.repetitions)
        vector = reference
        for _ in range(self.repetitions):
            vector = self.evolve(vector, -a)
            vector = self.phase(vector, reference, -a)
            vector = self.evolve(vector, a)
            vector = self.phase(vector, reference, a)
        return self.phase(vector, reference, theta)
