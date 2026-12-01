"""Block TEBD for ``e^{i t H}``, ``H`` a sum of local Pauli strings."""

from functools import reduce

import numpy as np
from scipy.linalg import expm

from mpstab.models.double_bracket_algorithms.mps import ArrayMPS, n_kept, svd

_PAULI = {
    "I": np.eye(2, dtype=complex),
    "X": np.array([[0, 1], [1, 0]], dtype=complex),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1.0, -1.0]).astype(complex),
}

#: Weight of the fourth-order Suzuki composition.
_SUZUKI4 = 1.0 / (4.0 - 4.0 ** (1.0 / 3.0))

#: Widest term support grouped into dense blocks (a block is ``2^w x 2^w``).
MAX_BLOCK_WIDTH = 4


class BlockTEBD:
    """
    Trotterized ``e^{i t H}`` with the terms of ``H`` grouped into blocks.

    Terms are grouped into windows of ``w`` consecutive sites, ``w`` the widest
    term support; each window's terms are summed into one ``2^w x 2^w``
    generator, exponentiated exactly. Windows starting at ``j = r mod w`` do
    not overlap, so they form ``w`` layers. A second-order step is the
    symmetric product of the layers, a fourth-order step its Suzuki
    composition; adjacent factors of the same layer are fused. Each window
    update costs ``w - 1`` SVDs, truncated to the bond cap.

    Args:
        terms: ``{pauli_string: coefficient}``, qubit 0 leftmost.
        nqubits: number of qubits.
        order: Trotter order, 2 or 4.
        reverse_layers: apply the layers in reverse order (for two-site
            blocks: odd bonds first), to match a given circuit's convention.

    Raises:
        ValueError: if a term spans more than :data:`MAX_BLOCK_WIDTH` sites or
            the order is not 2 or 4.
    """

    def __init__(
        self, terms: dict, nqubits: int, order: int = 4, reverse_layers: bool = False
    ):
        if order not in (2, 4):
            raise ValueError(f"Trotter order must be 2 or 4, not {order}.")
        self.nqubits, self.order = nqubits, order
        spans = {}
        for pauli, coefficient in terms.items():
            sites = [q for q, label in enumerate(pauli) if label != "I"]
            if sites:
                spans[pauli] = (sites[0], sites[-1], coefficient)
        self.width = max(1, max(b - a + 1 for a, b, _ in spans.values()))
        if self.width > MAX_BLOCK_WIDTH:
            raise ValueError(
                f"A term spans {self.width} sites; block TEBD groups at most "
                f"{MAX_BLOCK_WIDTH}."
            )
        self.width = min(max(self.width, 2), nqubits)
        w = self.width
        starts = range(nqubits - w + 1)
        self.generators = {j: np.zeros((2**w, 2**w), dtype=complex) for j in starts}
        for pauli, (first, _, coefficient) in spans.items():
            j = min(first, nqubits - w)
            local = [_PAULI[label] for label in pauli[j : j + w]]
            self.generators[j] += coefficient * reduce(np.kron, local)
        self.layers = [[j for j in starts if j % w == r] for r in range(w)]
        if reverse_layers:
            self.layers.reverse()
        self._gates = {}

    def schedule(self, dt: float) -> list[tuple[int, float]]:
        """The fused ``(layer, time)`` sequence of one Trotter step ``dt``."""
        if self.order == 2:
            sequence = self._second_order(dt)
        else:
            sequence = []
            for weight in (_SUZUKI4, _SUZUKI4, 1 - 4 * _SUZUKI4, _SUZUKI4, _SUZUKI4):
                sequence += self._second_order(weight * dt)
        fused = []
        for layer, time in sequence:
            if fused and fused[-1][0] == layer:
                fused[-1] = (layer, fused[-1][1] + time)
            else:
                fused.append((layer, time))
        return fused

    def _second_order(self, dt):
        last = len(self.layers) - 1
        forward = [(r, dt / 2) for r in range(last)]
        return forward + [(last, dt)] + forward[::-1]

    def _gate(self, j, time):
        key = (j, round(time, 14))
        if key not in self._gates:
            self._gates[key] = expm(1j * time * self.generators[j])
        return self._gates[key]

    def step(self, state: ArrayMPS, dt: float, chi: int | None, cutoff: float):
        """Apply one Trotter step ``e^{i dt H}`` to ``state`` in place."""
        for layer, time in self.schedule(dt):
            blocks = self.layers[layer]
            if not blocks:
                continue
            # sweep away from the center so moving between blocks is one QR
            rightwards = state.center <= (blocks[0] + blocks[-1]) / 2
            for j in blocks if rightwards else reversed(blocks):
                apply_block(
                    state, j, self.width, self._gate(j, time), chi, cutoff, rightwards
                )

    def evolve(
        self,
        state: ArrayMPS,
        time: float,
        dt: float,
        chi: int | None,
        cutoff: float,
        steps: int | None = None,
    ):
        """
        Apply ``e^{i time H}`` in place, in ``steps`` equal Trotter steps, or
        ``ceil(time / dt)`` of them when ``steps`` is ``None``.
        """
        if steps is None:
            steps = max(1, int(np.ceil(abs(time) / dt - 1e-12)))
        for _ in range(steps):
            self.step(state, time / steps, chi, cutoff)


def apply_block(
    state: ArrayMPS,
    j: int,
    width: int,
    gate: np.ndarray,
    chi: int | None,
    cutoff: float,
    center_right: bool = True,
):
    """
    Apply a ``2^width x 2^width`` gate on sites ``j .. j+width-1``.

    The orthogonality center is first brought inside the window, then the
    window is split by successive SVDs, each truncated to ``chi``; the center
    ends on the window's right site, or its left one with
    ``center_right=False``.
    """
    A = state.arrays
    state.move_center(min(max(state.center, j), j + width - 1))
    theta = A[j]
    for i in range(1, width):
        theta = np.tensordot(theta, A[j + i], axes=(theta.ndim - 1, 0))
    left, right = theta.shape[0], theta.shape[-1]
    theta = np.einsum("ts,lsr->ltr", gate, theta.reshape(left, 2**width, right))
    if center_right:
        rest, bond = theta.reshape(left, -1), left
        for i in range(width - 1):
            u, s, vh = svd(rest.reshape(bond * 2, -1))
            keep = n_kept(s, chi, cutoff)
            state.record(s, keep)
            A[j + i] = u[:, :keep].reshape(bond, 2, keep)
            rest, bond = s[:keep, None] * vh[:keep], keep
        A[j + width - 1] = rest.reshape(bond, 2, right)
        state.center = j + width - 1
        return
    rest, bond = theta.reshape(-1, right), right
    for i in range(width - 1, 0, -1):
        u, s, vh = svd(rest.reshape(-1, 2 * bond))
        keep = n_kept(s, chi, cutoff)
        state.record(s, keep)
        A[j + i] = vh[:keep].reshape(keep, 2, bond)
        rest, bond = u[:, :keep] * s[:keep], keep
    A[j] = rest.reshape(left, 2, bond)
    state.center = j
