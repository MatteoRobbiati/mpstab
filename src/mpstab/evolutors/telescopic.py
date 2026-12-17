"""
Telescopic error estimate of the classical splits of an HQSMPO chain.

The chain of the ``M`` dressed rotations in the light cone of an observable
``O = c_0 + sum_j c_j P_j`` (the union of the light cones of its Pauli strings)
is cut at every position ``m = 0..M``: the head ``phi_m`` is the MPS of the first
``m`` rotations, evolved at the bond cap ``chi``, and the tail ``O_m`` is the
observable with the last ``M - m`` rotations folded in, at the same cap, one
MPO per string. A string skips the rotations outside its own light cone: they
commute with its folded tail, so skipping them is exact. The split at ``m``
gives ``v_m = c_0 + sum_j c_j <phi_m| O_m^j |phi_m>``.

Every truncation is one jump. With ``pre`` the object one rotation before
truncation (the exact step, no cap and no SVD cutoff):

- tail jump ``t_m = <phi_m| O_m^pre |phi_m> - <phi_m| O_m |phi_m>``, where
  ``O_m^pre`` folds rotation ``m`` into ``O_{m+1}`` exactly;
- head jump ``h_m = <phi_m^pre| O_m |phi_m^pre> - <phi_m| O_m |phi_m>``, where
  ``phi_m^pre`` applies rotation ``m - 1`` to ``phi_{m-1}`` exactly.

With several strings both jumps are those of the observable, the
``c_j``-weighted sums over the strings: the head is shared, and the tail jump
of a step adds the strings whose fold lost weight there. The exact value minus
``v_m`` telescopes into these jumps,

    <O> - v_m  ~=  sum_{s <= m} h_s  +  sum_{s >= m} t_s,

an identity when the other side is exact (all ``t_s`` vanish, or all ``h_s``),
and otherwise correct to first order: the residual is of the order of a head
jump times the tail error, or a tail jump times the head error. Uses:

- ``conservative_errors``: ``sum |h_s| + sum |t_s|``, the first-order error
  estimate of the classical split at each cut;
- ``robust_errors``: the same plus ``crossing_errors`` (below), the estimate
  the recipe trusts, and its smallest value, the best classical cut;
- ``tail_bias``: ``sum_{s >= m} |t_s|``, the bias of a truncated tail when the
  head runs on a device (exact head), for a hybrid that cuts before ``k*``,
  exact when the capped head is; ``robust_tail_bias`` adds what the jumps can
  miss where the capped head lost weight (for analysis: the recipe prices and
  admits the cuts before ``k*`` with ``tail_bias``);
- ``first_exact_cut``: the first cut whose tail never truncated, ``k*``.

It is an estimate, not a certificate. Each jump is measured against the other
side at its own position: a head jump ``h_s`` against ``O_s``, while the split
at ``m > s`` needs ``O_m`` folded back to ``s`` exactly. Where the tail lost
weight between ``s`` and ``m``, ``O_s`` is another operator, and ``h_s`` can
miss the head error by far more than "a second-order term" suggests: on a
tail that kept half its weight, by an order of magnitude. The same holds for
a tail jump ``t_s`` measured against a head that truncated between ``m`` and
``s``. ``crossing_errors`` bounds this, heuristically, from the weights only:

    sum_{s <= m} 2 sqrt(dw_head(s)) sum_j |c_j| sqrt(1 - F_j(s) / F_j(m))
  + sum_{s >= m} sum_j |c_j| 2 sqrt(dw_j(s)) sqrt(1 - F_head(s) / F_head(m)),

with ``dw`` the weight a truncating step lost and ``F`` the weight kept (the
head's squared norm, string ``j``'s fold fidelity). It vanishes where the
truncations of the two sides do not interleave, which is where the
first-order estimate holds. ``robust_errors`` adds it to the conservative
estimate: looser, typically by an order of magnitude, but covering the cuts
where head and tail truncations interleave. It also adds
``second_order_errors``, ``2 sqrt(1 - F_head(m)) sum_j |c_j| sqrt(1 - F_j(m))``,
the head error against the tail error at the cut itself, which no jump sees:
where both sides lose a little weight the split can collapse with vanishing
jumps.
Jumps are computed only at steps that lose weight, so an untruncated chain
costs two sweeps and ``M + 1`` contractions. The ``pre`` objects are never
built: both jumps need only ``<psi| R^dag O R |psi>`` with ``psi`` and ``O`` the
capped head and tail, and ``R = c I - i s P`` (``c = cos(theta/2)``,
``s = sin(theta/2)``) expands it exactly into

    c^2 <O> + s^2 <P O P> + i c s (<P O> - <O P>),

expectations of ``O`` with the Pauli string ``P`` applied to the physical
indices of its sites, which leaves every bond as it is. A truncating step thus
adds three contractions at bond ``chi``, and nothing ever exceeds the cap.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING, Callable

import numpy as np

from mpstab.engines.tensor_networks._core import kernels
from mpstab.engines.tensor_networks._core.kernels import apply_pauli
from mpstab.evolutors.hsmpo import _localize_cliffords
from mpstab.hamiltonians import pauli_terms
from mpstab.pauli import pauli_light_cone
from mpstab.qpu.measurement.pauli_expansion import fold_fidelity

if TYPE_CHECKING:
    from mpstab.evolutors.hqsmpo import HQSMPO
    from mpstab.hamiltonians import Observable

__all__ = ["TelescopicScan", "telescopic_scan", "FRAMES"]

#: The Clifford frames a scan can run in, as for ``HSMPO(clifford_frame=...)``.
FRAMES = ("full", "local")

#: Weight one step may lose and still count as untruncated. The rounding drift
#: of an exact step is ~1e-15; a step that loses more is a truncation, and its
#: jump is computed: the value moves by up to ~sqrt(lost weight), so a step
#: losing 1e-12 can move it by 1e-6, too much to call the split exact.
_STEP_ROUNDOFF = 1e-14


def _pauli_products(operator_sites, generator: str, array_module):
    """
    The ``(left, 4, right)`` sites of ``P O``, ``O P`` and ``P O P`` for the
    Pauli string ``P = generator``, each with the bonds of ``O``.

    ``P`` acts on the output index of every site for ``P O`` and on the input
    index for ``O P``; there it multiplies by ``P^T``, which is ``P`` up to a
    ``-1`` per ``Y``.
    """
    transpose_sign = (-1) ** generator.upper().count("Y")
    left_sites, right_sites, both_sites = [], [], []
    for site, label in zip(operator_sites, generator.upper()):
        left_bond, _, right_bond = site.shape

        def on_output(tensor):
            tensor = tensor.reshape(left_bond, 2, 2 * right_bond)
            return apply_pauli(tensor, label, array_module).reshape(
                left_bond, 4, right_bond
            )

        def on_input(tensor):
            tensor = tensor.reshape(2 * left_bond, 2, right_bond)
            return apply_pauli(tensor, label, array_module).reshape(
                left_bond, 4, right_bond
            )

        left = on_output(site)
        left_sites.append(left)
        right_sites.append(on_input(site))
        both_sites.append(on_input(left))
    right_sites[0] = transpose_sign * right_sites[0]
    both_sites[0] = transpose_sign * both_sites[0]
    return left_sites, right_sites, both_sites


def rotated_expectation(engine, state, operator, rotation) -> complex:
    """
    ``<psi| R^dag O R |psi> / <psi|psi>`` for the rotation
    ``R = exp(-i theta P / 2)``, exact, without building ``R |psi>`` or
    ``R^dag O R``.

    With ``c = cos(theta/2)`` and ``s = sin(theta/2)`` it is
    ``c^2 <O> + s^2 <P O P> + i c s (<P O> - <O P>)``: four contractions of
    ``state`` with ``operator``, a Pauli string applied to the physical indices
    of its sites, every bond as it is.

    Args:
        engine: the tensor network engine of ``state`` and ``operator``, with a
            site view.
        state: the MPS ``psi``.
        operator: the MPO ``O``.
        rotation: the ``(generator, angle)`` pair of ``R``.

    Returns:
        The normalised expectation, complex (real when ``O`` is Hermitian).
    """
    generator, angle = rotation
    cos_half, sin_half = np.cos(angle / 2), np.sin(angle / 2)
    operator_sites = engine.operator_sites(operator)
    view = engine.state_sites(state)
    try:
        norm = kernels.squared_norm(view, view.center, engine.linalg)
        value = cos_half**2 * engine._operator_expectation(view, operator_sites)
        if sin_half != 0:
            left, right, both = _pauli_products(
                operator_sites, generator, engine.linalg.xp
            )
            value += sin_half**2 * engine._operator_expectation(view, both)
            value += (
                1j
                * cos_half
                * sin_half
                * (
                    engine._operator_expectation(view, left)
                    - engine._operator_expectation(view, right)
                )
            )
    finally:
        view.commit()
    return complex(value / norm)


@dataclass(frozen=True)
class TelescopicScan:
    """
    The classical splits of the light-cone chain at every position, with the
    jumps of every truncation. Returned by
    :meth:`~mpstab.evolutors.hqsmpo.HQSMPO.telescopic_scan`.

    Positions ``m = 0..M`` count the light-cone rotations in the head; cut
    ``k`` of the full chain (``cut_index``) sits at position
    :meth:`position` ``(k)``. Arrays indexed by position have length ``M + 1``;
    :meth:`at_cuts` spreads one over the cuts ``k = 0..K``.

    Attributes:
        n_rotations: ``K``, the dressed rotations of the chain.
        light_cone: the indices of the ``M`` rotations the observable sees,
            any of its strings.
        max_bond_dimension: the cap ``chi`` of head and tail.
        values: ``v_m``, the classical split at each position.
        head_jumps: ``h_m`` (``h_0 = 0``).
        tail_jumps: ``t_m`` (``t_M = 0``).
        head_truncated: whether step ``m`` of the head lost weight.
        tail_truncated: whether folding rotation ``m`` lost weight.
        head_fidelity: squared norm of ``phi_m``, the weight the head kept.
        tail_fidelity: ``(J, M + 1)``, the fold fidelity of string ``j``'s
            tail at each position, the weight it kept.
        term_weights: ``|c_j|``, the weight of each string in the observable.
        seconds: wall-clock time of the scan.
        frame: the Clifford frame of the chain, ``"full"`` or ``"local"``.
            Cuts and light-cone indices count that frame's rotations: only
            the full frame's are the cuts of the HQSMPO's heads.
    """

    n_rotations: int
    light_cone: tuple[int, ...]
    max_bond_dimension: int | None
    values: np.ndarray
    head_jumps: np.ndarray
    tail_jumps: np.ndarray
    head_truncated: np.ndarray
    tail_truncated: np.ndarray
    head_fidelity: np.ndarray
    tail_fidelity: np.ndarray
    term_weights: np.ndarray
    seconds: float
    frame: str = "full"

    def position(self, cut: int) -> int:
        """The position of cut ``k``: the light-cone rotations ``< k``."""
        return int(np.searchsorted(np.asarray(self.light_cone), cut, side="left"))

    def cut(self, position: int) -> int:
        """The first cut at ``position``."""
        return 0 if position == 0 else int(self.light_cone[position - 1]) + 1

    def at_cuts(self, per_position: np.ndarray) -> np.ndarray:
        """``per_position`` (length ``M + 1``) at every cut ``k = 0..K``."""
        positions = np.searchsorted(
            np.asarray(self.light_cone, dtype=int),
            np.arange(self.n_rotations + 1),
            side="left",
        )
        return np.asarray(per_position)[positions]

    @property
    def head_errors(self) -> np.ndarray:
        """``sum_{s <= m} |h_s|``: the error the head has piled up."""
        return np.cumsum(np.abs(self.head_jumps))

    @property
    def tail_bias(self) -> np.ndarray:
        """``sum_{s >= m} |t_s|``: the bias of the tail with an exact head."""
        return np.cumsum(np.abs(self.tail_jumps)[::-1])[::-1]

    @property
    def signed_errors(self) -> np.ndarray:
        """``sum_{s <= m} h_s + sum_{s >= m} t_s``: first-order ``<O> - v_m``."""
        return np.cumsum(self.head_jumps) + np.cumsum(self.tail_jumps[::-1])[::-1]

    @property
    def conservative_errors(self) -> np.ndarray:
        """``sum |h_s| + sum |t_s|``: the error estimate of each split."""
        return self.head_errors + self.tail_bias

    @cached_property
    def crossing_errors(self) -> np.ndarray:
        """
        The error the first-order estimate can miss at each split, where head
        and tail truncations interleave; 0 where they do not. A heuristic
        bound from the weights: see the module docstring.
        """
        size = len(self.values)
        head_loss = np.zeros(size)
        head_loss[1:] = np.where(
            self.head_truncated[1:], self.head_fidelity[:-1] - self.head_fidelity[1:], 0
        )
        head_loss = np.sqrt(np.maximum(head_loss, 0))
        tails = np.asarray(self.tail_fidelity, dtype=float)
        # Folding rotation s takes string j's tail from position s + 1 to s.
        tail_loss = np.sqrt(np.maximum(tails[:, 1:] - tails[:, :-1], 0))
        tail_loss[:, ~self.tail_truncated[:-1]] = 0.0
        weights = np.asarray(self.term_weights, dtype=float)[:, None]
        heads = np.maximum(self.head_fidelity, 1e-300)
        crossing = np.zeros(size)
        for m in range(size):
            if m > 0:
                kept = np.clip(
                    tails[:, 1 : m + 1] / np.maximum(tails[:, m : m + 1], 1e-300), 0, 1
                )
                crossing[m] += 2 * np.sum(
                    head_loss[1 : m + 1] * np.sum(weights * np.sqrt(1 - kept), axis=0)
                )
            if m < size - 1:
                kept = np.clip(heads[m:-1] / heads[m], 0, 1)
                crossing[m] += 2 * np.sum(
                    weights * tail_loss[:, m:] * np.sqrt(1 - kept)
                )
        return crossing

    @property
    def second_order_errors(self) -> np.ndarray:
        """
        ``2 sqrt(1 - F_head(m)) sum_j |c_j| sqrt(1 - F_j(m))``: the residual
        the jumps cannot see at all, even where the truncations do not
        interleave. With every jump measured against the other side's capped
        object, ``<O> - v_m - signed_m = <psi|dO|psi> - <phi_m|dO|phi_m>``,
        ``dO`` the error of the capped tail ``O_m``: a head error against a
        tail error. Both sides can drift a little each, with jumps that
        vanish, while the split collapses: on a 36-qubit chain at chi = 2,
        ``<O> = 6.7e-3`` and ``v_m ~ 0`` at every cut, with jumps and
        crossing below 1e-5.
        """
        head = np.sqrt(np.clip(1 - np.asarray(self.head_fidelity), 0, 1))
        tails = np.sqrt(np.clip(1 - np.asarray(self.tail_fidelity, dtype=float), 0, 1))
        weights = np.asarray(self.term_weights, dtype=float)[:, None]
        return 2 * head * np.sum(weights * tails, axis=0)

    @property
    def robust_errors(self) -> np.ndarray:
        """``conservative_errors + crossing_errors + second_order_errors``:
        the estimate that also covers the cuts where head and tail
        truncations interleave, and the residual no jump sees."""
        return self.conservative_errors + self.crossing_errors + self.second_order_errors

    @cached_property
    def robust_tail_bias(self) -> np.ndarray:
        """
        The bias of the truncated tail of each position when the head runs on
        a device, exactly: :attr:`tail_bias` plus what its jumps can miss.

        Each tail jump ``t_s`` is measured against the capped head ``phi_s``,
        while a device prepares the exact head; where ``phi_s`` lost weight,
        the jump can miss by far more than itself (it can vanish while the
        exact head sees the lost component). Heuristically, from the weights:

            sum_{s >= m} sum_j |c_j| 2 sqrt(dw_j(s)) sqrt(1 - F_head(s)),

        with ``dw_j(s)`` the weight string ``j``'s fold lost at step ``s`` and
        ``F_head(s)`` the weight ``phi_s`` kept. It vanishes where the head is
        exact, and then :attr:`tail_bias` is exact.
        """
        tails = np.asarray(self.tail_fidelity, dtype=float)
        tail_loss = np.sqrt(np.maximum(tails[:, 1:] - tails[:, :-1], 0))
        tail_loss[:, ~self.tail_truncated[:-1]] = 0.0
        weights = np.asarray(self.term_weights, dtype=float)[:, None]
        head_loss = np.sqrt(np.clip(1 - self.head_fidelity[:-1], 0, 1))
        missed = np.zeros(len(self.values))
        missed[:-1] = 2 * np.sum(weights * tail_loss, axis=0) * head_loss
        return self.tail_bias + np.cumsum(missed[::-1])[::-1]

    @property
    def head_truncated_upto(self) -> np.ndarray:
        """Whether the head of position ``m`` lost weight at some step ``<= m``."""
        return np.logical_or.accumulate(self.head_truncated)

    @property
    def tail_truncated_from(self) -> np.ndarray:
        """Whether the tail of position ``m`` lost weight at some step ``>= m``."""
        return np.logical_or.accumulate(self.tail_truncated[::-1])[::-1]

    @property
    def exact_positions(self) -> np.ndarray:
        """The positions whose split truncated nothing: exact, not estimated."""
        return ~self.head_truncated_upto & ~self.tail_truncated_from

    @property
    def best_position(self) -> int:
        """The position of the smallest robust error (the first, on ties)."""
        return int(np.argmin(self.robust_errors))

    @property
    def best_cut(self) -> int:
        """The best classical cut ``k``."""
        return self.cut(self.best_position)

    @property
    def best_error(self) -> float:
        """Its robust error estimate."""
        return float(self.robust_errors[self.best_position])

    @property
    def corrected_values(self) -> np.ndarray:
        """``v_m + signed_errors``: each split with its jumps put back, the
        first-order estimate of ``<O>``, exact where one side is exact.
        Elsewhere it misses by a second-order residual; where a head and a
        tail jump remove the same component it counts it twice. That it stays
        within ``robust_errors`` is measured, not proved: against exact
        values (~1800 cases to tune, ~1500 held out at 12-16 qubits, ~570 at
        36) the residual stayed below 0.43 of it at every cut."""
        return self.values + self.signed_errors

    @property
    def best_value(self) -> float:
        """``<O>`` at the best classical cut, :attr:`corrected_values`."""
        return float(self.corrected_values[self.best_position])

    @property
    def first_exact_position(self) -> int:
        """The first position from which no tail step truncated."""
        truncated = np.flatnonzero(self.tail_truncated)
        return 0 if truncated.size == 0 else int(truncated[-1]) + 1

    @property
    def first_exact_cut(self) -> int:
        """``k*``: the first cut whose tail folds without truncation."""
        return self.cut(self.first_exact_position)

    def first_biased_cut(self, bias: float) -> int:
        """The first cut whose tail bias is at most ``bias``."""
        return self.cut(int(np.flatnonzero(self.tail_bias <= bias)[0]))


def telescopic_scan(
    model: HQSMPO,
    observable: Observable,
    max_bond_dimension: int | None,
    checkpoint: int | None = None,
    on_tail: Callable | None = None,
    frame: str = "full",
) -> TelescopicScan:
    """
    The telescopic scan of ``model`` for ``observable``; see
    :meth:`~mpstab.evolutors.hqsmpo.HQSMPO.telescopic_scan`.

    Args:
        model: the HQSMPO instance (full Clifford frame).
        observable: a Pauli string, or a sum of them in any format of
            :func:`~mpstab.hamiltonians.pauli_terms` (e.g. a
            ``SymbolicHamiltonian``).
        max_bond_dimension: the cap ``chi`` of head and tail.
        checkpoint: keep one head MPS every ``checkpoint`` positions and
            recompute the others during the backward sweep, for twice the head
            evolution and about ``M / checkpoint + checkpoint`` heads in memory;
            ``None`` keeps them all.
        on_tail: called as ``on_tail(m, operator, bias)`` after each tail
            fold, from ``m = M`` down, with the tail MPO of position ``m``
            (rotations ``m..M-1`` folded) and its bias so far,
            ``sum_{s >= m} |t_s|``. Only for a single Pauli string.
        frame: the Clifford frame of the chain. ``"full"`` (default) is the
            HQSMPO's own: every Clifford gate dressed into the rotations.
            ``"local"`` keeps the two-qubit Clifford gates as rotations
            (``HSMPO(clifford_frame="local")``), so every rotation keeps the
            support of its gate: a longer chain of narrower rotations, which
            truncates less when the full frame spreads them over many sites.

    Returns:
        A :class:`TelescopicScan`.

    Raises:
        ValueError: if ``on_tail`` is given for an observable that is not a
            single Pauli string, or for an unknown ``frame``.
    """
    start_time = time.perf_counter()
    engine = model.tn_engine
    cap = max_bond_dimension
    rotations, clifford_circuit = _frame_chain(model, frame)
    constant, terms = pauli_terms(observable, model.nqubits)
    # Each string in the frame, with its coefficient times the frame's sign.
    factors, frame_paulis = [], []
    for pauli, coefficient in terms.items():
        backpropagated, sign = model.stab_engine.backpropagate(
            observable=pauli, clifford_circuit=clifford_circuit
        )
        factors.append(sign * float(np.real(coefficient)))
        frame_paulis.append(backpropagated)
    if on_tail is not None and len(frame_paulis) != 1:
        raise ValueError(
            "on_tail follows the tail of a single Pauli string; the observable "
            f"has {len(frame_paulis)}."
        )
    generators = [generator for generator, _ in rotations]
    cones = [
        {int(k) for k in pauli_light_cone(generators, [pauli], model.nqubits)}
        for pauli in frame_paulis
    ]
    light_cone = tuple(sorted(set().union(*cones)))
    chain = [rotations[index] for index in light_cone]
    # sees[j][m]: whether string j's exact tail folds the rotation at position m.
    sees = [[index in cone for index in light_cone] for cone in cones]
    # A rotation outside string j's own light cone commutes with its exact
    # tail, not with a truncated one: truncation mixes the left and right
    # Schmidt operators into strings the tail never had, and some anticommute
    # with the skipped generator. Once string j's tail has truncated, it folds
    # every rotation of the chain (a no-op where they still commute).
    dirty = [False] * len(cones)

    def folds(term, position):
        return dirty[term] or sees[term][position]

    size = len(chain)
    step = 1 if checkpoint is None else max(1, int(checkpoint))

    def evolve(state, rotation):
        state = engine.copy_state(state)
        engine.pauli_rots(state, [rotation], cap)
        return state

    # Forward sweep: the head at every position, kept every `step`.
    state = model.initial_mps()
    head_fidelity = np.ones(size + 1)
    head_fidelity[0] = float(np.real(engine.squared_norm(state)))
    kept = {0: state}
    for position, rotation in enumerate(chain, start=1):
        state = evolve(state, rotation)
        head_fidelity[position] = float(np.real(engine.squared_norm(state)))
        if position % step == 0 or position == size:
            kept[position] = state
    head_truncated = np.zeros(size + 1, dtype=bool)
    head_truncated[1:] = head_fidelity[:-1] - head_fidelity[1:] > _STEP_ROUNDOFF

    segment = {}

    def head(position):
        """``phi_position``, recomputed from its checkpoint when not kept."""
        if position in kept:
            return kept[position]
        if position not in segment:
            segment.clear()
            first = (position // step) * step
            state = kept[first]
            for index in range(first, min(first + step, size)):
                state = evolve(state, chain[index])
                segment[index + 1] = state
        return segment[position]

    # Every string in the frame, nothing folded yet (the cut K), in the
    # canonical gauge every later fold starts from.
    operators = [
        engine.conjugate_operator_many(engine.pauli_mpo(pauli), [], cap)
        for pauli in frame_paulis
    ]

    def expectation(state, tail):
        return float(np.real(engine.expval(state_circuit=state, operator=tail)))

    def pre_expectation(state, tail, rotation):
        """One string with ``rotation`` applied exactly between head and tail."""
        return float(np.real(rotated_expectation(engine, state, tail, rotation)))

    values = np.zeros(size + 1)
    head_jumps = np.zeros(size + 1)
    tail_jumps = np.zeros(size + 1)
    tail_truncated = np.zeros(size + 1, dtype=bool)

    def split(position, tails):
        """``v_position`` and the expectation of each string."""
        state = head(position)
        term_values = [expectation(state, tail) for tail in tails]
        value = constant + sum(
            factor * term for factor, term in zip(factors, term_values)
        )
        return value, term_values

    def head_jump(position, tails):
        if position > 0 and head_truncated[position]:
            state = head(position - 1)
            before = constant
            for term, (factor, tail) in enumerate(zip(factors, tails)):
                if folds(term, position - 1):
                    before += factor * pre_expectation(state, tail, chain[position - 1])
                else:  # the rotation commutes with this tail
                    before += factor * expectation(state, tail)
            head_jumps[position] = before - values[position]

    values[size], _ = split(size, operators)
    head_jump(size, operators)
    weights = [
        fold_fidelity(engine.operator_site_arrays(operator), model.nqubits)
        for operator in operators
    ]
    tail_fidelity = np.ones((len(operators), size + 1))
    tail_fidelity[:, size] = weights
    bias = 0.0
    if on_tail is not None:
        on_tail(size, operators[0], bias)
    for position in range(size - 1, -1, -1):
        rotation = chain[position]
        folded, new_weights, truncated = [], [], []
        for term, (operator, weight) in enumerate(zip(operators, weights)):
            if folds(term, position):
                operator = engine.conjugate_operator_many(operator, [rotation], cap)
                new_weight = fold_fidelity(
                    engine.operator_site_arrays(operator), model.nqubits
                )
            else:
                new_weight = weight
            folded.append(operator)
            new_weights.append(new_weight)
            truncated.append(weight - new_weight > _STEP_ROUNDOFF)
        values[position], term_values = split(position, folded)
        if any(truncated):
            tail_truncated[position] = True
            state = head(position)
            for term, factor in enumerate(factors):
                if truncated[term]:
                    before = pre_expectation(state, operators[term], rotation)
                    tail_jumps[position] += factor * (before - term_values[term])
            bias += abs(tail_jumps[position])
        dirty = [was or now for was, now in zip(dirty, truncated)]
        head_jump(position, folded)
        operators, weights = folded, new_weights
        tail_fidelity[:, position] = weights
        if on_tail is not None:
            on_tail(position, operators[0], bias)

    return TelescopicScan(
        n_rotations=len(rotations),
        light_cone=light_cone,
        max_bond_dimension=cap,
        values=values,
        head_jumps=head_jumps,
        tail_jumps=tail_jumps,
        head_truncated=head_truncated,
        tail_truncated=tail_truncated,
        head_fidelity=head_fidelity,
        tail_fidelity=tail_fidelity / tail_fidelity[:, size : size + 1],
        term_weights=np.abs(np.asarray(factors, dtype=float)),
        seconds=time.perf_counter() - start_time,
        frame=frame,
    )


def _frame_chain(model: HQSMPO, frame: str):
    """``(dressed rotations, Clifford circuit)`` of ``model`` in ``frame``."""
    if frame == "full":
        return model._dressed_rotations(), model.clifford_circuit
    if frame == "local":
        magic_gates, clifford_circuit = _localize_cliffords(
            model.magic_gates, model.clifford_circuit
        )
        return tuple(model._dress(magic_gates, clifford_circuit)), clifford_circuit
    raise ValueError(f"Unknown frame {frame!r}, expected one of {FRAMES}.")
