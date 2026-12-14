"""
Head synthesis by Clifford extraction (the idea of QuCLEAR, arXiv:2408.13316),
aware of the input state.

The Cliffords that bring the rotations down to single qubits are never undone:
they are pushed through the rotations still to come and end up in the residual,
folded into the observable. On top of that the synthesis knows the head starts
from ``|0...0>``: while a qubit is still in a single-qubit stabilizer state, a
controlled Pauli conditioned on it is free, and a rotation axis that acts on it
as its stabilizer drops from the rotation. It needs no extra dependency and can
be told the device connectivity.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from numbers import Integral
from typing import ClassVar

import numpy as np

from mpstab.pauli import SYMPLECTIC_CODES, SYMPLECTIC_LABELS
from mpstab.qpu.synthesis.abstract import HeadSynthesis
from mpstab.qpu.synthesis.paulis import (
    CONTROLLED_PAULIS,
    PAIR_IMAGE,
    PAIR_SIGN,
    PAIR_WEIGHT_CHANGE,
    PHASE,
    controlled_pauli_gates,
    pauli_gates,
    pauli_rotation_gates,
)
from mpstab.qpu.synthesis.stabilizers import StabilizerGroup
from mpstab.qpu.synthesis.utils import quarter_turns

#: A CNOT between qubits at distance ``d`` costs about ``d - 1`` SWAPs more.
_SWAP_COST = 3.0

#: The settings of the deterministic run; the restarts draw around them.
_DEFAULT_SETTINGS = {
    "lookahead_weight": 0.3,
    "discount": 0.85,
    "window": 48,
    "locality": 2.0,
}

#: With a connectivity, how many of the best gates by weight are ranked again
#: with the spread of the strings on the device.
_RERANK = 24


def _keep_first_table():
    """
    ``table[p, q, g]``: the controlled Pauli ``g`` on a pair carrying ``p, q``
    leaves ``p`` alone on the first qubit.
    """
    table = np.zeros((4, 4, len(CONTROLLED_PAULIS)), dtype=bool)
    for p in range(1, 4):
        for q in range(1, 4):
            for g, (a_code, b_code) in enumerate(CONTROLLED_PAULIS):
                table[p, q, g] = b_code == q and a_code != p
    return table


_KEEP_FIRST = _keep_first_table()


def connectivity_edges(connectivity):
    """
    The edges of a device connectivity, as a sorted tuple of ``(q0, q1)`` with
    ``q0 < q1`` (hashable, and the same for every way of writing one graph).
    ``None`` and ``"line"`` are returned as they are.

    Args:
        connectivity: the coupling graph of the device, as any of

            - ``None``: all-to-all;
            - ``"line"``: qubit ``q`` next to ``q + 1``;
            - a graph: a ``networkx.Graph`` (anything with ``.edges``) or a
              ``rustworkx.PyGraph`` (anything with ``.edge_list()``);
            - an adjacency mapping ``{q: [neighbours of q], ...}``;
            - the edges ``[(q0, q1), ...]``.

            The nodes are the qubit indices of the Pauli strings, so they must
            be non-negative integers. Directions, repeated edges and self-loops
            are ignored.

    Raises:
        ValueError: on an unknown name, or on an edge that is not a pair.
        TypeError: on a node that is not a non-negative integer.
    """
    if connectivity is None:
        return None
    if isinstance(connectivity, str):
        if connectivity != "line":
            raise ValueError(
                f"Unknown connectivity {connectivity!r}: use 'line', a graph, "
                "an adjacency mapping or a list of edges."
            )
        return connectivity
    if hasattr(connectivity, "edge_list"):  # rustworkx
        pairs = connectivity.edge_list()
    elif hasattr(connectivity, "edges"):  # networkx
        edges = connectivity.edges
        pairs = edges() if callable(edges) else edges
    elif isinstance(connectivity, Mapping):
        pairs = [(q, other) for q, others in connectivity.items() for other in others]
    else:
        pairs = connectivity

    edges = set()
    for pair in pairs:
        pair = tuple(pair)
        if len(pair) != 2:
            raise ValueError(f"A connectivity edge must be a pair of qubits: {pair!r}.")
        for node in pair:
            if not isinstance(node, Integral) or isinstance(node, bool) or node < 0:
                raise TypeError(
                    f"Connectivity node {node!r} is not a qubit index: relabel "
                    "the graph with the integers 0, 1, ... numbering the qubits "
                    "of the circuit (e.g. networkx.relabel_nodes)."
                )
        q0, q1 = sorted(int(node) for node in pair)
        if q0 != q1:
            edges.add((q0, q1))
    return tuple(sorted(edges))


def connectivity_distances(connectivity, nqubits: int):
    """
    All-pairs distances of a device connectivity between the first ``nqubits``
    qubits, as a ``nqubits x nqubits`` array, or ``None`` for all-to-all.

    The device may have more qubits than the circuit: the circuit sits on the
    nodes ``0 .. nqubits - 1`` and the distances may run through the others.

    Args:
        connectivity: anything :func:`connectivity_edges` accepts: ``None``,
            ``"line"``, a graph, an adjacency mapping or a list of edges.
        nqubits: number of qubits of the circuit.

    Raises:
        ValueError: if two qubits of the circuit are not joined by any path.
    """
    edges = connectivity_edges(connectivity)
    if edges is None:
        return None
    if edges == "line":
        edges = [(q, q + 1) for q in range(nqubits - 1)]
    n_nodes = max([nqubits] + [q1 + 1 for _, q1 in edges])
    neighbours = [[] for _ in range(n_nodes)]
    for q0, q1 in edges:
        neighbours[q0].append(q1)
        neighbours[q1].append(q0)
    distances = []
    for source in range(nqubits):
        row = [None] * n_nodes
        row[source] = 0
        frontier = [source]
        while frontier:
            following = []
            for qubit in frontier:
                for other in neighbours[qubit]:
                    if row[other] is None:
                        row[other] = row[qubit] + 1
                        following.append(other)
            frontier = following
        row = row[:nqubits]
        if any(d is None for d in row):
            unreachable = row.index(None)
            raise ValueError(
                "The connectivity graph is not connected: no path between "
                f"qubits {source} and {unreachable} of the {nqubits}-qubit circuit."
            )
        distances.append(row)
    return np.array(distances, dtype=float)


def merge_rotations(paulis, angles, nqubits):
    """
    Merge every rotation into an earlier one about the same axis that it can
    reach by commuting past the rotations in between, and drop the rotations
    whose angle is a multiple of ``2 pi``.

    Whether a merged rotation is a Clifford, or the identity, is the one place
    its angle matters (:func:`~mpstab.qpu.synthesis.utils.quarter_turns`, which
    records the decision on symbolic angles).

    Returns:
        ``(codes, angles, turns)``: the merged rotations as an ``(m, nqubits)``
        array of Pauli codes, their angles, and their quarter turns (``None``
        unless a Clifford), in order.
    """
    xs, zs, labels, merged = [], [], [], []
    for pauli, angle in zip(paulis, angles):
        x = sum(1 << q for q, c in enumerate(pauli) if c in "XY")
        z = sum(1 << q for q, c in enumerate(pauli) if c in "ZY")
        if not x | z:
            continue  # a global phase
        target = None
        for k in range(len(labels) - 1, -1, -1):
            if xs[k] == x and zs[k] == z:
                target = k
                break
            if ((xs[k] & z).bit_count() + (zs[k] & x).bit_count()) & 1:
                break
        if target is None:
            xs.append(x)
            zs.append(z)
            labels.append(pauli.ljust(nqubits, "I"))
            merged.append(angle)
        else:
            merged[target] = merged[target] + angle
    turns = [quarter_turns(angle) for angle in merged]
    keep = [i for i, turn in enumerate(turns) if turn != 0]
    codes = np.array(
        [[SYMPLECTIC_CODES[c] for c in labels[i]] for i in keep], dtype=np.int64
    ).reshape(len(keep), nqubits)
    return codes, [merged[i] for i in keep], [turns[i] for i in keep]


def _anticommutation(codes):
    """``(m, m)`` boolean matrix of which rotations anticommute."""
    x = (codes & 1).astype(np.int64)
    z = (codes >> 1).astype(np.int64)
    return ((x @ z.T + z @ x.T) & 1).astype(bool)


def _anticommuting_rows(codes, pauli):
    """Which rows of ``codes`` anticommute with the Pauli string ``pauli``."""
    return (
        ((codes != 0) & (pauli[None, :] != 0) & (codes != pauli[None, :])).sum(axis=1)
        & 1
    ).astype(bool)


class _Extraction:
    """
    One greedy run. The rotations still to place are carried, as Pauli codes
    and signs, in the frame of the circuit emitted so far: placing them in that
    frame and then the residual gives the target state.

    At each step every rotation of weight one (after dropping the qubits on
    which it acts as the stabilizer of a product qubit) is placed. Otherwise a
    controlled Pauli is chosen that lowers the total weight of the front, the
    rotations that commute with every earlier one still to place; the rotations
    after the front weigh in, discounted. A controlled Pauli conditioned on a
    product qubit leaves the state as it is, up to a Pauli: it goes to the
    residual and costs nothing. When no gate lowers the front, the lightest
    rotation of the front is brought down to one qubit.
    """

    def __init__(
        self, codes, angles, turns, distances, settings, rng, stabilizers=None
    ):
        self.codes = codes.copy()
        self.signs = np.ones(len(codes), dtype=np.int64)
        self.angles = angles
        self.nqubits = codes.shape[1]
        self.distances = distances
        self.settings = settings
        self.rng = rng

        anticommuting = np.tril(_anticommutation(codes), k=-1)
        self.blockers = anticommuting.sum(axis=1)
        self.blocks = [np.nonzero(anticommuting[:, i])[0] for i in range(len(codes))]
        self.alive = np.ones(len(codes), dtype=bool)
        self.quarter_turns = list(turns)

        # what is known of the state: a group of its stabilizers
        self.stabilizers = (
            StabilizerGroup(self.nqubits) if stabilizers is None else stabilizers.copy()
        )
        self.powers = 1 << np.arange(self.nqubits, dtype=object)
        self._spread_cache: dict = {}

        self.head: list = []
        self.residual_blocks: list = []  # the last appended is applied first
        self.depth = np.zeros(self.nqubits, dtype=np.int64)
        self.cost = 0.0
        self.focus = None
        self.stalled = 0
        self.retired = 0

    def copy(self):
        """An independent copy of the run, for a search to branch from."""
        other = object.__new__(_Extraction)
        other.__dict__.update(self.__dict__)
        for name in ("codes", "signs", "blockers", "alive", "depth"):
            setattr(other, name, getattr(self, name).copy())
        other.head = list(self.head)
        other.residual_blocks = list(self.residual_blocks)
        other.stabilizers = self.stabilizers.copy()
        return other

    @property
    def done(self) -> bool:
        return not self.alive.any()

    def remaining_weight(self) -> float:
        """Sum of the weights beyond one of the rotations still to place."""
        weights = (self.codes[self.alive] != 0).sum(axis=1)
        return float(np.maximum(weights - 1, 0).sum())

    def key(self) -> tuple:
        """How finished runs are ranked: CNOTs on the device, depth, gates."""
        return (self.cost, int(self.depth.max(initial=0)), len(self.head))

    def result(self):
        """``(head, residual)`` of a finished run."""
        residual = [gate for block in reversed(self.residual_blocks) for gate in block]
        return self.head, residual

    # ----------------------------------------------------------------- frame
    def _conjugate(self, g, a, b):
        """Conjugate every rotation by the controlled Pauli ``g`` on ``(a, b)``."""
        pair = self.codes[:, a] + 4 * self.codes[:, b]
        image = PAIR_IMAGE[g, pair]
        self.signs *= PAIR_SIGN[g, pair]
        self.codes[:, a] = image & 3
        self.codes[:, b] = image >> 2

    def _retire(self, i):
        self.alive[i] = False
        self.blockers[self.blocks[i]] -= 1
        self.retired += 1

    def _absorb_clifford_rotation(self, i, quarter_turns):
        """
        Move the Clifford rotation ``i`` into the residual: the rotations after
        it are conjugated by it.
        """
        pauli = self.codes[i].copy()
        k = quarter_turns if self.signs[i] > 0 else (-quarter_turns) % 4
        self.residual_blocks.append(pauli_rotation_gates(pauli, k))
        self._retire(i)
        rows = np.nonzero(_anticommuting_rows(self.codes, pauli) & self.alive)[0]
        if k == 2:
            self.signs[rows] *= -1
        elif k in (1, 3):
            # R^dag Q R = -i sin(theta) Q P, for every Q anticommuting with P
            phase = PHASE[self.codes[rows], pauli[None, :]].sum(axis=1)
            total = (phase + 3 + (2 if k == 3 else 0)) % 4
            self.signs[rows] *= np.where(total == 0, 1, -1)
            self.codes[rows] ^= pauli[None, :]

    # ------------------------------------------------------------- placement
    def _reduced(self, i):
        """
        Rotation ``i`` as the lightest Pauli ``(x, z, sign)`` found acting on
        the current state as it does.
        """
        codes = self.codes[i]
        x = int((self.powers * (codes & 1)).sum())
        z = int((self.powers * (codes >> 1)).sum())
        return self.stabilizers.reduce((x, z, int(self.signs[i])))

    def _effective_weight(self, i):
        x, z, _ = self._reduced(i)
        return (x | z).bit_count()

    def _place(self, i):
        x, z, sign = self._reduced(i)
        self._retire(i)
        if not x | z:
            return  # a global phase on the current state
        q = ((x | z) & -(x | z)).bit_length() - 1
        code = ((x >> q) & 1) | (((z >> q) & 1) << 1)
        self.head.append(
            ("R" + SYMPLECTIC_LABELS[code], [q], self.angles[i] * int(sign))
        )
        self.stabilizers.apply_rotation(q, code)

    def _drain(self):
        """Place every rotation of the front that is ready, until none is."""
        while True:
            front = np.nonzero(self.alive & (self.blockers == 0))[0]
            if len(front) == 0:
                return
            cliffords = [i for i in front if self.quarter_turns[i] is not None]
            if cliffords:
                self._absorb_clifford_rotation(
                    cliffords[0], self.quarter_turns[cliffords[0]]
                )
                continue
            raw = (self.codes[front] != 0).sum(axis=1)
            ready = [
                i
                for i, w in zip(front, raw)
                if w <= 1 or self._effective_weight(i) <= 1
            ]
            if not ready:
                return
            self._place(int(ready[0]))

    # ------------------------------------------------------------------ gates
    def _free(self, a_code, b_code, a, b):
        """
        ``None`` if the controlled Pauli changes the state, else the Pauli
        ``(code, qubit)`` it amounts to on it (code ``0``: the identity).
        """
        local = self.stabilizers.local
        if local[a] is not None and local[a][0] == a_code:
            return (b_code, b) if local[a][1] < 0 else (0, b)
        if local[b] is not None and local[b][0] == b_code:
            return (a_code, a) if local[b][1] < 0 else (0, a)
        return None

    def _apply(self, g, a, b):
        a_code, b_code = CONTROLLED_PAULIS[g]
        gates = controlled_pauli_gates(a_code, b_code, a, b)
        free = self._free(a_code, b_code, a, b)
        self._conjugate(g, a, b)
        self.residual_blocks.append(gates)
        if free is not None:
            pauli, qubit = free
            if pauli:
                codes = np.zeros(self.nqubits, dtype=np.int64)
                codes[qubit] = pauli
                self.signs[_anticommuting_rows(self.codes, codes)] *= -1
                self.residual_blocks.append(pauli_gates(codes))
            return
        self.head.extend(gates)
        self.stabilizers.apply_controlled_pauli(g, a, b)
        level = max(self.depth[a], self.depth[b]) + 1
        self.depth[a] = self.depth[b] = level
        self.cost += 1.0
        if self.distances is not None:
            self.cost += _SWAP_COST * (self.distances[a, b] - 1)

    def _scores(self, front, later):
        """
        Weight change of the front, and of the front plus the discounted
        rotations after it, under every controlled Pauli on every ordered pair:
        two ``(n, n, 9)`` arrays.
        """
        settings = self.settings
        rows = np.concatenate([front, later])
        lookahead = settings["lookahead_weight"] * settings["discount"] ** np.arange(
            len(later)
        )
        weights = np.stack(
            [
                np.r_[np.ones(len(front)), np.zeros(len(later))],
                np.r_[np.ones(len(front)), lookahead],
            ]
        )
        onehot = np.eye(4)[self.codes[rows]]  # (r, n, 4)
        histogram = np.einsum(
            "wr,rai,rbj->wabji", weights, onehot, onehot, optimize=True
        )
        n = self.nqubits
        change = histogram.reshape(2, n, n, 16) @ PAIR_WEIGHT_CHANGE.T
        self._scored = (rows, weights[1])
        return change[0], change[1]

    def _free_mask(self):
        a_codes = np.array([a for a, _ in CONTROLLED_PAULIS])
        b_codes = np.array([b for _, b in CONTROLLED_PAULIS])
        local = np.array([0 if l is None else l[0] for l in self.stabilizers.local])
        return (local[:, None, None] == a_codes[None, None, :]) | (
            local[None, :, None] == b_codes[None, None, :]
        )

    def _ranked(self, front_change, total_change, free, paid, count=1):
        """
        The ``count`` best gates ``(g, a, b)``: among the ``free`` candidates by
        the weight change, if any, else among the ``paid`` ones by the weight
        change per CNOT. With a connectivity the best few are ranked again with
        the spread of the strings on the device (:meth:`_locality_change`).
        """
        n = self.nqubits
        noise = self.settings.get("noise", 0.0)
        cost = (
            np.ones((n, n))
            if self.distances is None
            else 1.0 + _SWAP_COST * (self.distances - 1)
        )
        if free.any():
            score = np.where(free, total_change - 1e-6 * front_change, np.inf)
            cost = np.ones((n, n))
        else:
            level = np.maximum(self.depth[:, None], self.depth[None, :])
            score = total_change / cost[:, :, None] - 1e-6 * front_change
            score = score + 1e-3 * level[:, :, None]
            score = np.where(paid, score, np.inf)
        if noise:
            score = score + noise * self.rng.random(score.shape)
        flat = np.argsort(score, axis=None)[: max(count, _RERANK)]
        flat = flat[np.isfinite(score.ravel()[flat])]
        ranked = []
        rows, weights = self._scored
        for index in flat:
            a, b, g = (int(v) for v in np.unravel_index(index, score.shape))
            value = score[a, b, g]
            if self.distances is not None and len(rows):
                locality = self._locality_change(g, a, b, rows, weights)
                value += self.settings["locality"] * locality / cost[a, b]
            ranked.append((value, g, a, b))
        ranked.sort()
        return [gate[1:] for gate in ranked[:count]]

    def _spread(self, mask: int) -> float:
        """
        Length of a tree joining the support ``mask`` on the device, beyond the
        ``w - 1`` of adjacent sites: the routing a string would need.
        """
        if mask not in self._spread_cache:
            sites = [q for q in range(self.nqubits) if (mask >> q) & 1]
            total, joined, pending = 0.0, sites[:1], sites[1:]
            while pending:  # Prim: attach the closest site left
                distance, best = min(
                    (min(self.distances[q, j] for j in joined), q) for q in pending
                )
                total += distance
                joined.append(best)
                pending.remove(best)
            self._spread_cache[mask] = total - max(len(sites) - 1, 0)
        return self._spread_cache[mask]

    def _locality_change(self, g, a, b, rows, weights):
        """Weighted change of the spread of ``rows`` under the gate."""
        codes = self.codes[rows]
        touched = (codes[:, a] != 0) | (codes[:, b] != 0)
        change = 0.0
        for row, weight in zip(np.nonzero(touched)[0], weights[touched]):
            support = codes[row] != 0
            before = int((self.powers * support).sum())
            pair = codes[row, a] + 4 * codes[row, b]
            image = PAIR_IMAGE[g, pair]
            after = before & ~((1 << a) | (1 << b))
            after |= (1 << a) if image & 3 else 0
            after |= (1 << b) if image >> 2 else 0
            change += weight * (self._spread(after) - self._spread(before))
        return change

    def _focus_gates(self, rows):
        """
        The controlled Paulis that take one qubit off the support of one of
        ``rows``, as an ``(n, n, 9)`` mask.
        """
        n = self.nqubits
        allowed = np.zeros((n, n, len(CONTROLLED_PAULIS)), dtype=bool)
        for i in rows:
            # the raw support, whose weight each of these gates lowers by one
            codes = self.codes[i]
            support = np.nonzero(codes)[0]
            for a in support:
                for b in support:
                    if a != b:
                        # keeps a: B is the Pauli on b, A anticommutes with the one on a
                        allowed[a, b] |= _KEEP_FIRST[codes[a], codes[b]]
        return allowed

    def candidates(self, count=1):
        """
        Place what is ready, then the ``count`` best next gates ``(g, a, b)``
        (none once every rotation is placed).
        """
        self._drain()
        if self.done:
            return []
        window = self.settings["window"]
        off_diagonal = ~np.eye(self.nqubits, dtype=bool)[:, :, None]
        if self.focus is not None and not self.alive[self.focus]:
            self.focus = None
        front = np.nonzero(self.alive & (self.blockers == 0))[0]
        later = np.nonzero(self.alive & (self.blockers > 0))[0][:window]
        front_change, total_change = self._scores(front[:window], later)
        # progress: rotations retired, else steps without one
        self.stalled = (
            0 if self.retired != getattr(self, "_seen", -1) else self.stalled + 1
        )
        self._seen = self.retired
        if self.focus is None and self.stalled > 2 * self.nqubits:
            weights = [self._effective_weight(i) for i in front[:window]]
            self.focus = int(front[int(np.argmin(weights))])
        if self.focus is not None:
            allowed = self._focus_gates([self.focus])
            free, paid = allowed & self._free_mask(), allowed
        else:
            lowering = (front_change < -1e-9) & off_diagonal
            free = self._free_mask() & off_diagonal
            if self.settings.get("free_progress", True):
                # a free gate that lowers one of the lightest rotations
                weights = (self.codes[front[:window]] != 0).sum(axis=1)
                lightest = front[:window][weights == weights.min()]
                free &= lowering | self._focus_gates(lightest)
            else:
                free &= lowering
            paid = lowering
            if not free.any() and not paid.any():
                weights = [self._effective_weight(i) for i in front[:window]]
                self.focus = int(front[int(np.argmin(weights))])
                paid = self._focus_gates([self.focus])
                free = paid & self._free_mask()
        return self._ranked(front_change, total_change, free, paid, count)

    def apply(self, gate):
        """Take the gate ``(g, a, b)``."""
        self._apply(*gate)

    def run(self):
        """Greedy to the end: ``(head, residual)``."""
        while True:
            gates = self.candidates()
            if not gates:
                return self.result()
            self.apply(gates[0])


def _beam(root, width, branch, heuristic):
    """
    Beam search over the runs branching from ``root``: at each step every run
    in the beam tries its ``branch`` best gates, and the ``width`` children of
    least ``cost + heuristic * remaining weight`` are kept. The best finished
    run.
    """
    beam, best = [root], None
    while beam:
        children = []
        for run in beam:
            gates = run.candidates(branch)
            if not gates:
                if best is None or run.key() < best.key():
                    best = run
                continue
            for gate in gates:
                child = run.copy()
                child.apply(gate)
                children.append(child)
        if best is not None:
            children = [c for c in children if c.cost < best.cost]
        scored = []
        seen = set()
        for child in children:
            value = child.cost + heuristic * child.remaining_weight()
            signature = (child.cost, child.retired, child.codes[child.alive].tobytes())
            if signature in seen:
                continue
            seen.add(signature)
            # ties go to the earlier child, so that the search is reproducible
            scored.append((value, len(scored), child))
        scored.sort(key=lambda item: item[:2])
        beam = [child for _, _, child in scored[:width]]
    return best


def extract(
    paulis,
    angles,
    nqubits,
    connectivity=None,
    restarts=0,
    seed=0,
    stabilizers=None,
    beam_width=0,
    beam_branch=3,
):
    """
    The cheapest head of two deterministic runs and of ``restarts`` randomised
    ones, as ``(head, residual)``; cost is the two-qubit gates on the device,
    then their depth, then the gate count.

    Args:
        stabilizers: a :class:`~mpstab.qpu.synthesis.stabilizers.StabilizerGroup`
            of the state the head starts from (default: that of ``|0...0>``).
        beam_width: with a positive width, also run a beam search of that
            width from each deterministic setting (:func:`_beam`), each run
            trying its ``beam_branch`` best gates.
    """
    codes, merged, turns = merge_rotations(paulis, angles, nqubits)
    distances = connectivity_distances(connectivity, nqubits)
    rng = np.random.default_rng(seed)
    runs = [
        dict(_DEFAULT_SETTINGS, free_progress=False),
        dict(_DEFAULT_SETTINGS, free_progress=True),
    ]
    for _ in range(restarts):
        runs.append(
            dict(
                lookahead_weight=float(rng.choice([0.0, 0.1, 0.3, 0.6])),
                discount=float(rng.choice([0.7, 0.85, 0.95])),
                window=int(rng.choice([16, 48, 128])),
                noise=float(rng.choice([0.0, 0.05, 0.3])),
                free_progress=bool(rng.integers(2)),
                locality=float(rng.choice([0.5, 1.0, 2.0, 4.0])),
            )
        )
    best = None
    for settings in runs:
        run = _Extraction(codes, merged, turns, distances, settings, rng, stabilizers)
        run.run()
        if best is None or run.key() < best.key():
            best = run
    if beam_width:
        for settings in runs[:2]:
            for heuristic in (0.5, 1.0):
                root = _Extraction(
                    codes, merged, turns, distances, settings, rng, stabilizers
                )
                found = _beam(root, beam_width, beam_branch, heuristic)
                if found is not None and found.key() < best.key():
                    best = found
    return best.result()


@dataclass(frozen=True)
class ExtractionSynthesis(HeadSynthesis):
    """
    Synthesise a head circuit and its pure-Clifford residual by Clifford
    extraction from ``|0...0>``. Deterministic for a given ``seed``.

    A rotation of a weight-``w`` string needs ``w - 1`` CNOTs to bring it onto
    one qubit, and the textbook circuit spends as many again to undo them.
    Here they are not undone: the Clifford is pushed through the rotations
    still to come, whose strings change accordingly, and what has accumulated
    at the end is the residual, folded into the observable. This is the idea
    of QuCLEAR (Liu et al., arXiv:2408.13316). Each two-qubit gate is the
    controlled Pauli, among the nine per pair, that most lowers the weight of
    all the rotations ready to be placed, the ones after them weighing in
    discounted; rotations about the same axis that can meet are merged, and
    rotations by multiples of ``pi / 2`` go to the residual.

    The head runs on ``|0...0>``, and the synthesis uses it: as long as a qubit
    is in a single-qubit stabilizer state (untouched, at first), a two-qubit
    gate conditioned on it is free, and a rotation axis acting on it as its
    stabilizer drops from the rotation.

    Args:
        connectivity: the coupling graph of the device, in the qubit numbering
            of the strings: ``None`` (all-to-all), ``"line"``, a graph (e.g. a
            ``networkx.Graph``), an adjacency mapping or the edges
            ``[(q0, q1), ...]``, see :func:`connectivity_edges`. The device may
            have more qubits than the circuit. A CNOT between distant qubits is
            charged the SWAPs that route it.
        restarts: randomised runs on top of the deterministic ones; the
            cheapest head is kept.
        seed: seed of the randomised runs.
        beam_width: with a positive width, also a beam search of that width
            over the choices of gate, each run trying its ``beam_branch`` best
            gates at every step. Slower, and never worse.
        beam_branch: gates each run of the beam tries.
    """

    connectivity: object = None
    restarts: int = 8
    seed: int = 0
    beam_width: int = 0
    beam_branch: int = 3

    name: ClassVar[str] = "extraction"

    def __post_init__(self):
        # a canonical tuple of edges whatever the input (graph, mapping, list):
        # hashable, so the instance can key the resynthesis cache
        object.__setattr__(self, "connectivity", connectivity_edges(self.connectivity))

    def _synthesize(self, paulis, angles, nqubits):
        return extract(
            paulis,
            angles,
            nqubits,
            self.connectivity,
            self.restarts,
            self.seed,
            beam_width=self.beam_width,
            beam_branch=self.beam_branch,
        )
