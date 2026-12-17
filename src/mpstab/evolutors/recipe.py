"""
Where to cut a circuit between a device and a laptop: the HQSMPO recipe.

Given a circuit, a Pauli observable, a classical bond budget ``chi_max``, an
error rate ``gamma`` per two-qubit gate and a target accuracy ``epsilon``, the
recipe returns one of five verdicts and the cuts that support it. Every option
is held to the same standard, an error within ``epsilon``:

- ``"classical"``: a laptop at ``chi_max`` reaches ``epsilon``, so no device is
  needed;
- ``"frame"``: the whole chain of dressed rotations, compiled in the Clifford
  frame and run on the device with nothing folded (cut ``K``), needs the
  fewest shots, and fewer than the original circuit;
- ``"hybrid"``: the head of a cut ``k < K`` runs on the device and the tail is
  folded classically, exactly, with the fewest shots, and fewer than the
  original circuit;
- ``"quantum"``: no cut needs fewer shots than running the original circuit;
- ``"infeasible"``: the best of these device options needs more than
  ``max_shots`` shots.

It runs these steps, all classical:

1. Clifford frame and light cone: the dressed rotations the observable can see.
2. A priori bounds on the bond dimension of the head MPS and of the tail MPO
   at every cut (:func:`cut_bounds`). If the best classical cut fits in
   ``chi_max``, the verdict is classical: the cheap exit.
3. With ``classical_check="telescopic"`` (default), one telescopic scan at
   ``chi_max`` (:func:`~mpstab.evolutors.telescopic.telescopic_scan`): the head
   evolved forward and the tail folded backward, the classical split at every
   cut, and the jump of the value at every truncation. The absolute sum of the
   jumps, plus a crossing term where head and tail truncations interleave
   (``robust_errors``), estimates the error of each split. A split that
   truncates nothing is exact: the verdict is classical and ``certified``.
   Otherwise the best classical cut, the smallest ``robust_errors``, gives a
   classical verdict if its estimate is within ``classical_safety * epsilon``
   (``classical_safety`` 1 by default for this check): an estimate, not a
   certificate (``certified=False``). The value it reports is the split with
   its jumps put back (``corrected_values``), which the estimate covers with
   a margin where the raw split's value can exceed it. The tail jumps alone
   estimate the bias of a truncated tail with an exact head (``tail_bias``):
   the device cuts are those whose bias is within ``tail_bias * epsilon``
   (``tail_bias=0``: the cuts ``k >= k*`` with an exact tail), and the sweep
   records the single-shot variance of each.
   With ``classical_check="forward"``, instead (step 2b) HSMPO on the
   light-cone rotations at ``chi_max`` and ``chi_max // 2``, in the frame
   ``clifford_frame="auto"`` picks: if ``eps_cl = |<O>_chi - <O>_{chi/2}|``
   is within ``classical_safety * epsilon`` and the truncation fidelity at
   ``chi_max`` is at least ``classical_min_fidelity``, the verdict is
   classical; then one backward fold of the tail at ``chi_max`` gives the
   first cut ``k*`` whose tail folds without truncation and the variance of
   every later cut, and the verdict is classical if the fold reaches
   ``k = 0`` untruncated or the head of ``k*`` also evolves untruncated.
   ``"bounds"`` runs the backward fold alone.
4. Resynthesis of the heads of the cuts ``k >= k*``: their two-qubit gates,
   and the variance of the Pauli-sampling plan on each, after the residual
   fold. Each cut is priced with its cheapest measurement
   (``variance="best"``).
5. Shots of each cut, ``Var(k) exp(2 gamma N_2q(k)) / (epsilon - b(k))**2``,
   with ``b(k)`` the estimated tail bias (0 for an exact tail), against
   the original circuit's ``exp(2 gamma N_2q^orig) / epsilon**2``, with
   ``N_2q^orig`` the two-qubit gates in the backward causal cone of the
   observable: frame or hybrid at the cut with the fewest shots if it beats
   the original, quantum otherwise, and infeasible if the winner exceeds
   ``max_shots``.

Run it through :meth:`mpstab.evolutors.hqsmpo.HQSMPO.recipe`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import numpy as np
from qibo import gates

from mpstab.evolutors import contraction
from mpstab.evolutors.hsmpo import HSMPO, _localize_cliffords
from mpstab.evolutors.telescopic import (
    FRAMES,
    TelescopicScan,
    _frame_chain,
    telescopic_scan,
)
from mpstab.hamiltonians import Observable, pauli_terms
from mpstab.pauli import pauli_light_cone
from mpstab.qpu.measurement.pauli import PauliSampling
from mpstab.qpu.measurement.pauli_expansion import (
    fold_fidelity,
    optimal_shadow_probabilities,
    shadow_variance_from_mpo,
)

if TYPE_CHECKING:
    from mpstab.evolutors.hqsmpo import HQSMPO

__all__ = ["CutRecipe", "CutScore", "cut_bounds", "run_recipe"]

#: Weight a backward fold step may lose, relative to the operator's norm, and
#: still count as untruncated: the SVD cutoff drops roundoff-level values.
_LOST_WEIGHT_TOLERANCE = 1e-10

#: Fraction of the folded tail's weight the strings of a Pauli-sampling plan
#: must keep for its variance to price the cut: below it the plan is biased.
_MIN_RETAINED_WEIGHT = 0.99

#: Most Pauli strings the recipe samples per tail to reach
#: ``_MIN_RETAINED_WEIGHT``, from PauliSampling's default up, four times more at
#: each attempt.
_MAX_STRING_SAMPLES = 12800

#: Variance proxies the recipe can price shots with.
_VARIANCES = ("best", "pauli", "shadows", "biased_shadows")

#: How the recipe decides whether a laptop is enough, besides the bounds.
_CLASSICAL_CHECKS = ("telescopic", "forward", "bounds")

#: The default ``classical_safety`` of each check. The telescopic error of the
#: corrected value already carries a margin (it stayed within 0.43 of the
#: estimate on every cut of the circuits checked), so it is held to
#: ``epsilon`` itself; the
#: forward check's ``|<O>_chi - <O>_{chi/2}|`` measures the error only roughly
#: and keeps half of it. ``"bounds"`` uses no estimate.
_DEFAULT_SAFETY = {"telescopic": 1.0, "forward": 0.5, "bounds": 0.5}

#: Clifford frames the telescopic check can scan: the full frame alone, or the
#: full and the local one, the classical verdict taking the better.
_CLIFFORD_FRAMES = ("full", "auto")

#: The local frame is scanned only while its light cone has at most this many
#: times the full frame's rotations: the scan costs about one step per
#: rotation, and where the local frame paid off (brickwork, kicked Ising) the
#: ratio was 1.3 to 3.7, where it did not (a surface code), about 6.
_LOCAL_FRAME_MAX_RATIO = 4

#: How far below its greedy order the order search may be hoped to bring a
#: contraction: a frame whose greedy order costs more than this times the flop
#: budget is not searched. One search step on such a network can take minutes.
_SEARCH_GAIN = 1e3


@dataclass(frozen=True)
class CutScore:
    """
    The price of one cut ``k >= k*`` on the device (steps 4 and 5).

    Every cut from ``cut`` to ``last_equivalent_cut`` has the same rotations of
    the light cone in its head, hence the same head and tail.

    Attributes:
        cut: the cut ``k``.
        last_equivalent_cut: the last cut equivalent to ``cut``.
        tail_variance: the single-shot variance ``Var(k)`` of the tail.
        measurement: how the device measures the tail: ``"pauli"`` (Pauli
            sampling), ``"shadows"`` (classical shadows) or
            ``"biased_shadows"`` (``ClassicalShadows(basis_probabilities=
            "optimal")``), the one the recipe's ``variance`` picked.
        n_two_qubit_gates: two-qubit gates of the resynthesised head,
            ``N_2q(k)``.
        log_shots: ``ln N_shots(k)``, kept in logarithms since the shots
            overflow a float for long heads.
        shot_ratio: ``N_shots(k) / N_shots^orig``; below 1 the cut needs fewer
            shots than the original circuit.
        string_samples: for a cut priced with the Pauli-sampling plan, the
            strings sampled per term to build it: measure with
            ``PauliSampling(n_string_samples=string_samples)``; ``None``
            otherwise.
        tail_bias: the telescopic estimate of the bias of the truncated tail,
            ``sum_{s >= k} |t_s|``; 0 for an exact tail. The shots are priced
            for a statistical error ``epsilon - tail_bias``.
    """

    cut: int
    last_equivalent_cut: int
    tail_variance: float
    measurement: str
    n_two_qubit_gates: int
    log_shots: float
    shot_ratio: float
    string_samples: int | None = None
    tail_bias: float = 0.0

    @property
    def shots(self) -> float:
        """``N_shots(k)``, ``inf`` when it overflows a float."""
        return _exp(self.log_shots)


@dataclass(frozen=True)
class CutRecipe:
    """
    The verdict of the recipe, with the numbers behind it. Returned by
    :meth:`~mpstab.evolutors.hqsmpo.HQSMPO.recipe`.

    Cuts follow ``cut_index`` of :class:`~mpstab.evolutors.hqsmpo.HQSMPO`: the
    head of cut ``k`` holds the dressed rotations ``[0, k)`` and the tail the
    rotations ``[k, n_rotations)``. Ranges of cuts are ``(first, last)``
    pairs, both included.

    Attributes:
        verdict: ``"classical"``, ``"frame"``, ``"hybrid"``, ``"quantum"`` or
            ``"infeasible"``.
        cut: the cut to use: for ``"frame"`` and ``"hybrid"`` the cut with the
            fewest shots; for ``"classical"`` the cut with the smallest
            certified bond dimension, ``n_rotations`` from the forward check,
            or ``k*`` for an exact split; ``None`` for ``"quantum"``. For
            ``"infeasible"``, the cut of the best option, ``None`` if that is
            the original circuit.
        optimal_cuts: the ranges of cuts that support the verdict. For
            ``"classical"``, the cuts certified exact at ``max_bond_dimension``,
            ``(K, K)`` from the forward check, or the cuts equivalent to
            ``k*`` for an exact split; for ``"frame"`` and ``"hybrid"`` (and an
            ``"infeasible"`` one), the cuts whose shots are within
            ``shot_tolerance`` of the fewest and below the original circuit's;
            empty for ``"quantum"``.
        profitable_cuts: the ranges of cuts with an exact tail and fewer shots
            than the original circuit (conditions G2 and G3 of the paper).
        reason: one sentence explaining the verdict.
        max_bond_dimension: the classical budget ``chi_max``.
        gamma: the error rate per two-qubit gate.
        epsilon: the target accuracy.
        n_rotations: the dressed rotations of the chain, ``K``.
        light_cone: indices of the rotations the observable can see.
        head_log2_bound: ``log2`` of the head bond-dimension bound at every
            cut ``k = 0..K`` (bounds A and B).
        tail_log2_bound: ``log2`` of the tail bond-dimension bound at every
            cut (bounds A and B_op).
        classical_log2_bond: ``log2 chi_cl``, the smallest bound of a
            classical cut, ``min_k max(head, tail)``.
        first_exact_cut_bound: the first cut whose tail bound fits in
            ``chi_max``.
        first_exact_cut: ``k*``, the first cut whose tail folds without
            truncation at ``chi_max`` (step 3); ``None`` if step 3 did not run.
        original_two_qubit_gates: two-qubit gates of the original circuit in
            the backward causal cone of the observable, ``N_2q^orig``.
        original_log_shots: ``ln N_shots^orig``.
        scores: the priced cuts, in increasing order (steps 4 and 5).
        within_shot_budget: whether the best device option fits in
            ``max_shots``; ``None`` if no budget was given or the verdict is
            classical.
        original_two_qubit_gates_total: all the two-qubit gates of the
            original circuit.
        classical_expectation: ``<O>`` of HSMPO at ``chi_max`` (step 2b);
            ``None`` if step 2b did not run.
        classical_error: ``eps_cl = |<O>_chi - <O>_{chi/2}|``, the error
            estimate of step 2b; 0 if the run at ``chi_max`` is untruncated.
        classical_fidelity: the truncation fidelity of the run at ``chi_max``:
            step 2b trusts ``eps_cl`` only when it is at least
            ``classical_min_fidelity``.
        classical_seconds: wall-clock seconds of step 2b.
        tail_bias_budget: the largest estimated tail bias a device cut may
            carry, ``tail_bias * epsilon``; 0 keeps the cuts ``k >= k*``.
        certified: whether the classical part of the verdict is exact rather
            than estimated. For ``"classical"``: ``True`` when the bounds
            certify the cut, or the chosen split truncated nothing (head and
            tail fit in ``chi_max``); ``False`` when it rests on an error
            estimate (telescopic or forward). For ``"frame"`` and
            ``"hybrid"``: ``True`` for an exact tail, ``False`` for a tail
            with an estimated bias. ``None`` when nothing classical enters the
            answer (``"quantum"``).
        telescopic: the telescopic scan in the full frame, with
            ``classical_check="telescopic"``; ``first_exact_cut`` is its
            ``k*``, and the device cuts come from it.
        classical_method: what gives the classical verdict, or the best
            classical value of a device verdict: ``"bounds"``,
            ``"exact_contraction"`` (the light cone contracted exactly, no
            cut), ``"telescopic"``, ``"forward"``, ``"fold"`` (the whole
            chain folds untruncated, cut 0) or ``"split"`` (the head and tail
            of ``k*`` both untruncated); ``None`` if no classical value was
            computed.
        classical_frame: the Clifford frame of the classical value,
            ``"full"`` or ``"local"``. With ``"local"`` the cut and
            ``optimal_cuts`` of a classical verdict count the rotations of the
            local frame's chain (:attr:`telescopic_local`), not the HQSMPO's.
        telescopic_local: the telescopic scan in the local frame, with
            ``clifford_frame="auto"`` when the local frame differs from the
            full one. Only the classical verdict uses it.
    """

    verdict: str
    cut: int | None
    optimal_cuts: tuple[tuple[int, int], ...]
    profitable_cuts: tuple[tuple[int, int], ...]
    reason: str
    max_bond_dimension: int
    gamma: float
    epsilon: float
    n_rotations: int
    light_cone: tuple[int, ...]
    head_log2_bound: np.ndarray
    tail_log2_bound: np.ndarray
    classical_log2_bond: int
    first_exact_cut_bound: int
    first_exact_cut: int | None
    original_two_qubit_gates: int
    original_log_shots: float
    scores: tuple[CutScore, ...]
    within_shot_budget: bool | None
    original_two_qubit_gates_total: int | None = None
    classical_expectation: float | None = None
    classical_error: float | None = None
    classical_fidelity: float | None = None
    classical_seconds: float | None = None
    tail_bias_budget: float = 0.0
    telescopic: TelescopicScan | None = None
    certified: bool | None = None
    classical_method: str | None = None
    classical_frame: str | None = None
    telescopic_local: TelescopicScan | None = None

    @property
    def original_shots(self) -> float:
        """``N_shots^orig`` of the original circuit, ``inf`` on overflow."""
        return _exp(self.original_log_shots)

    def summary(self) -> str:
        """A short human-readable report of the verdict."""
        lines = [
            f"Verdict: {self.verdict}"
            + (
                ""
                if self.certified is None
                else (" (certified)" if self.certified else " (estimated)")
            ),
            self.reason,
            f"Chain: {self.n_rotations} dressed rotations, "
            f"{len(self.light_cone)} in the light cone of the observable.",
            f"Budget chi_max = {self.max_bond_dimension}; best classical cut "
            f"needs chi <= 2^{self.classical_log2_bond} "
            f"(bound, {_ranges_text(self._classical_cuts())}).",
        ]
        if self.classical_method == "exact_contraction":
            lines.append(
                f"Exact contraction ({self.classical_frame} frame): <O> = "
                f"{self.classical_expectation:.6g}, {self.classical_seconds:.3g} s."
            )
        if self.telescopic_local is not None:
            scan = self.telescopic_local
            lines.append(
                f"Telescopic check, local frame: best split at k = {scan.best_cut} "
                f"of {scan.n_rotations}, <O> = {scan.best_value:.6g}, estimated "
                f"error {scan.best_error:.3g}, {scan.seconds:.3g} s."
            )
        if self.telescopic is not None:
            scan = self.telescopic
            lines.append(
                f"Telescopic classical check: best split at k = {scan.best_cut}, "
                f"<O> = {scan.best_value:.6g}, estimated error {scan.best_error:.3g} "
                f"(head {scan.head_errors[scan.best_position]:.3g}, tail "
                f"{scan.tail_bias[scan.best_position]:.3g}, crossing "
                f"{scan.crossing_errors[scan.best_position]:.3g}), "
                f"{scan.seconds:.3g} s."
            )
        elif self.classical_method == "forward":
            lines.append(
                f"Forward classical check: <O> = {self.classical_expectation:.6g}, "
                f"|<O>_chi - <O>_chi/2| = {self.classical_error:.3g}, truncation "
                f"fidelity {self.classical_fidelity:.4g}, "
                f"{self.classical_seconds:.3g} s."
            )
        if self.first_exact_cut is not None:
            lines.append(
                f"First exact tail: k* = {self.first_exact_cut} "
                f"(bound: {self.first_exact_cut_bound})."
            )
        if self.scores:
            lines.append(
                f"Original circuit: {self.original_two_qubit_gates} two-qubit "
                f"gates in the causal cone of the observable "
                f"({self.original_two_qubit_gates_total} in all), "
                f"{self.original_shots:.3g} shots at epsilon = {self.epsilon:g}, "
                f"gamma = {self.gamma:g}."
            )
            lines.append(
                "  cut      Var(k)  measured  N_2q(k)  tail bias      shots  shots/orig"
            )
            for score in self.scores:
                span = (
                    f"{score.cut}"
                    if score.cut == score.last_equivalent_cut
                    else f"{score.cut}-{score.last_equivalent_cut}"
                )
                lines.append(
                    f"  {span:<8} {score.tail_variance:6.3g} "
                    f"{score.measurement:>9} {score.n_two_qubit_gates:8d} "
                    f"{score.tail_bias:10.2g} {score.shots:10.3g} "
                    f"{score.shot_ratio:10.3g}"
                )
        if self.cut is not None:
            lines.append(
                f"Cut to use: {self.cut}; optimal cuts: "
                f"{_ranges_text(self.optimal_cuts)}."
            )
        if self.within_shot_budget is False:
            lines.append("The best option needs more shots than max_shots.")
        return "\n".join(lines)

    def _classical_cuts(self) -> tuple[tuple[int, int], ...]:
        """The cuts both bounds certify at ``chi_max``."""
        budget = np.log2(self.max_bond_dimension)
        fits = np.maximum(self.head_log2_bound, self.tail_log2_bound) <= budget
        return _ranges(np.flatnonzero(fits))


def cut_bounds(
    generators: Sequence[str], nqubits: int, zero_state: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """
    A priori ``log2`` bounds on the bond dimension of the head MPS and of the
    tail MPO at every cut of a chain of Pauli rotations, whatever the angles.

    For a spatial cut ``b`` between qubits ``b`` and ``b + 1`` (left block
    ``L``, right block ``R``):

    - bound A: each generator acting on both sides at most doubles the state's
      Schmidt rank, and at most quadruples the operator's;
    - bound B (head, from ``|0...0>`` only): the state's rank is at most
      ``2**min(r_L, r_R)``, with ``r_L``, ``r_R`` the ranks over GF(2) of the
      X parts of the generators restricted to ``L`` and ``R``;
    - bound B_op (tail): the same with the full symplectic vectors (X and Z
      parts), since an operator has no ``|0>`` to absorb the Z parts;
    - a block of ``m`` qubits caps the state's ``log2`` rank at ``m`` and the
      operator's at ``2 m``.

    The head at cut ``k`` holds generators ``[0, k)`` and the tail
    ``[k, len(generators))``; the bound at ``k`` is the maximum over ``b`` of
    the smallest of these numbers. Both are monotone in ``k``.

    Args:
        generators: the Pauli strings of the rotations, in the order applied.
            Pass only the rotations that matter, e.g. those in the light cone
            of the observable, at their positions: use ``"I" * nqubits`` for a
            rotation to ignore.
        nqubits: the width of every string.
        zero_state: whether the head starts from ``|0...0>``. If not, bound B
            does not apply and the head uses bound A only.

    Returns:
        ``(head, tail)``: integer arrays of length ``len(generators) + 1``,
        the ``log2`` bounds at cuts ``k = 0..len(generators)``.

    Example::

        from mpstab.evolutors.recipe import cut_bounds

        head, tail = cut_bounds(["XXI", "IXX", "ZZZ"], 3)
        print(head, tail)
        # [0 1 1 1] [2 2 1 0]
    """
    n_rotations, nqubits = len(generators), int(nqubits)
    head = np.zeros(n_rotations + 1, dtype=int)
    tail = np.zeros(n_rotations + 1, dtype=int)
    if nqubits < 2:
        return head, tail
    x_bits, z_bits = _bit_masks(generators)
    n_cuts = nqubits - 1
    left_masks = [(1 << (b + 1)) - 1 for b in range(n_cuts)]
    left_size = np.arange(1, nqubits)
    smaller_side = np.minimum(left_size, nqubits - left_size)
    crosses = np.array(
        [
            [bool(support & mask) and bool(support & ~mask) for mask in left_masks]
            for support in (x | z for x, z in zip(x_bits, z_bits))
        ],
        dtype=int,
    ).reshape(n_rotations, n_cuts)

    # Head: prefixes, one generator added at a time.
    crossings = np.zeros(n_cuts, dtype=int)
    spans = [(_Span(), _Span()) for _ in range(n_cuts)]
    ranks = np.zeros((n_cuts, 2), dtype=int)
    for k in range(n_rotations):
        crossings += crosses[k]
        if zero_state:
            for b, mask in enumerate(left_masks):
                ranks[b, 0] += spans[b][0].add(x_bits[k] & mask)
                ranks[b, 1] += spans[b][1].add(x_bits[k] & ~mask)
            per_cut = np.minimum(crossings, ranks.min(axis=1))
        else:
            per_cut = crossings
        head[k + 1] = np.minimum(per_cut, smaller_side).max()

    # Tail: suffixes, one generator added at a time from the end.
    crossings = np.zeros(n_cuts, dtype=int)
    spans = [(_Span(), _Span()) for _ in range(n_cuts)]
    ranks = np.zeros((n_cuts, 2), dtype=int)
    for k in reversed(range(n_rotations)):
        crossings += crosses[k]
        vector = x_bits[k] | (z_bits[k] << nqubits)
        for b, mask in enumerate(left_masks):
            both = mask | (mask << nqubits)
            ranks[b, 0] += spans[b][0].add(vector & both)
            ranks[b, 1] += spans[b][1].add(vector & ~both)
        per_cut = np.minimum(2 * crossings, ranks.min(axis=1))
        tail[k] = np.minimum(per_cut, 2 * smaller_side).max()
    return head, tail


def run_recipe(
    model: HQSMPO,
    observable: Observable,
    max_bond_dimension: int,
    gamma: float,
    epsilon: float,
    variance: str,
    n_cuts: int | None,
    shot_tolerance: float,
    max_shots: float | None,
    classical_check: str = "telescopic",
    classical_safety: float | None = None,
    classical_min_fidelity: float = 0.99,
    tail_bias: float = 0.0,
    checkpoint: int | None = None,
    clifford_frame: str = "auto",
    exact_contraction: bool = True,
) -> CutRecipe:
    """
    The recipe on ``model``; see :meth:`~mpstab.evolutors.hqsmpo.HQSMPO.recipe`
    for the arguments.
    """
    if max_bond_dimension is None or max_bond_dimension < 1:
        raise ValueError(
            "The recipe needs a finite classical budget: pass max_bond_dimension "
            f">= 1, got {max_bond_dimension!r}."
        )
    if variance not in _VARIANCES:
        raise ValueError(
            f"Unknown variance {variance!r}, expected one of {_VARIANCES}."
        )
    if classical_check not in _CLASSICAL_CHECKS:
        raise ValueError(
            f"Unknown classical_check {classical_check!r}, expected one of "
            f"{_CLASSICAL_CHECKS}."
        )
    if classical_safety is None:
        classical_safety = _DEFAULT_SAFETY[classical_check]
    if gamma < 0 or epsilon <= 0 or shot_tolerance < 1 or classical_safety <= 0:
        raise ValueError(
            "Needs gamma >= 0, epsilon > 0, shot_tolerance >= 1 and "
            "classical_safety > 0."
        )
    if not 0 < classical_min_fidelity <= 1:
        raise ValueError(
            "Needs 0 < classical_min_fidelity <= 1, got " f"{classical_min_fidelity!r}."
        )
    if max_shots is not None and max_shots <= 0:
        raise ValueError(f"Needs max_shots > 0 or None, got {max_shots!r}.")
    if not 0 <= tail_bias < 1:
        raise ValueError(f"Needs 0 <= tail_bias < 1, got {tail_bias!r}.")
    if clifford_frame not in _CLIFFORD_FRAMES:
        raise ValueError(
            f"Unknown clifford_frame {clifford_frame!r}, expected one of "
            f"{_CLIFFORD_FRAMES}."
        )
    if tail_bias > 0 and classical_check != "telescopic":
        raise ValueError(
            "A truncated tail (tail_bias > 0) needs the telescopic estimate of "
            'its bias: pass classical_check="telescopic".'
        )
    pauli = _single_pauli(observable, model.nqubits)

    # Step 1: Clifford frame and light cone.
    rotations = model._dressed_rotations()
    n_rotations = len(rotations)
    backpropagated, _ = model.stab_engine.backpropagate(
        observable=pauli, clifford_circuit=model.clifford_circuit
    )
    light_cone = model._light_cone([backpropagated])
    in_cone = set(light_cone)
    identity = "I" * model.nqubits
    generators = [
        generator if index in in_cone else identity
        for index, (generator, _) in enumerate(rotations)
    ]

    # Step 2: bounds and the best classical cut.
    head_bound, tail_bound = cut_bounds(
        generators, model.nqubits, zero_state=not model.initial_state.queue
    )
    budget = np.log2(max_bond_dimension)
    classical = np.maximum(head_bound, tail_bound)
    classical_log2_bond = int(classical.min())
    first_exact_cut_bound = int(np.flatnonzero(tail_bound <= budget)[0])
    original_gates = _two_qubit_gates(
        model.ansatz.circuit,
        support=[qubit for qubit, letter in enumerate(pauli) if letter != "I"],
    )
    original_log_shots = _log_shots(1.0, original_gates, gamma, epsilon)
    common = dict(
        max_bond_dimension=max_bond_dimension,
        gamma=gamma,
        epsilon=epsilon,
        n_rotations=n_rotations,
        light_cone=light_cone,
        head_log2_bound=head_bound,
        tail_log2_bound=tail_bound,
        classical_log2_bond=classical_log2_bond,
        first_exact_cut_bound=first_exact_cut_bound,
        original_two_qubit_gates=original_gates,
        original_two_qubit_gates_total=_two_qubit_gates(model.ansatz.circuit),
        original_log_shots=original_log_shots,
    )
    if classical_log2_bond <= budget:
        certified = _ranges(np.flatnonzero(classical <= budget))
        return CutRecipe(
            verdict="classical",
            cut=int(np.argmin(classical)),
            optimal_cuts=certified,
            profitable_cuts=(),
            reason=(
                f"The bounds certify a classical cut exact at chi <= "
                f"2^{classical_log2_bond} <= chi_max: no device is needed."
            ),
            first_exact_cut=None,
            scores=(),
            within_shot_budget=None,
            certified=True,
            classical_method="bounds",
            classical_frame="full",
            **common,
        )

    # Step 2c: the light cone contracted exactly, when it fits the flop budget.
    # An exact value needs no estimate, so it settles the question.
    if exact_contraction:
        exact = _exact_check(model, pauli)
        if exact is not None:
            value, frame, seconds = exact
            common.update(
                classical_expectation=value,
                classical_error=0.0,
                classical_fidelity=1.0,
                classical_seconds=seconds,
            )
            return CutRecipe(
                verdict="classical",
                cut=None,
                optimal_cuts=(),
                profitable_cuts=(),
                reason=(
                    "The light cone of the observable contracts exactly within "
                    f"{contraction.EXACT_CONTRACTION_FLOP_BUDGET:.3g} flops "
                    f"({frame} frame): <O> = {value:.6g} on a laptop, with no "
                    "truncation."
                ),
                first_exact_cut=None,
                scores=(),
                within_shot_budget=None,
                certified=True,
                classical_method="exact_contraction",
                classical_frame=frame,
                **common,
            )

    bias_budget = tail_bias * epsilon
    common["tail_bias_budget"] = bias_budget
    if classical_check == "telescopic":
        # Steps 2b and 3 in one scan: the head forward and the tail backward at
        # chi_max, every truncation's jump on the value. The conservative sum
        # of the jumps estimates the error of the classical split at every cut,
        # and its smallest value is the best classical cut; the tail jumps
        # alone are the bias of a truncated tail with an exact head, and the
        # single-shot variance of every tail within the bias budget comes along.
        collector = _TailVariances(
            model.tn_engine,
            [rotations[index] for index in light_cone],
            variance,
            bias_budget,
        )
        scan = telescopic_scan(
            model, pauli, max_bond_dimension, checkpoint=checkpoint, on_tail=collector
        )
        scans = [scan]
        if (
            clifford_frame == "auto"
            and not scan.exact_positions.any()
            and _local_frame_affordable(model, pauli, len(light_cone))
        ):
            # The local frame, for the classical verdict only: the device heads
            # are resynthesised from the full frame's chain. Not when the full
            # frame already has an exact split: nothing to improve on, and the
            # local chain, one rotation per two-qubit Clifford, can be far
            # longer.
            local = telescopic_scan(
                model, pauli, max_bond_dimension, checkpoint=checkpoint, frame="local"
            )
            scans.append(local)
            common["telescopic_local"] = local
        reported = min(scans, key=lambda candidate: candidate.best_error)
        common.update(
            classical_expectation=reported.best_value,
            classical_error=reported.best_error,
            classical_fidelity=float(reported.head_fidelity[reported.best_position]),
            classical_seconds=sum(candidate.seconds for candidate in scans),
            first_exact_cut=scan.first_exact_cut,
            telescopic=scan,
            classical_method="telescopic",
            classical_frame=reported.frame,
        )
        # One reference, robust_errors, for the best classical cut and for its
        # threshold classical_safety * epsilon. An exact split (nothing
        # truncated, estimate 0) is preferred, the full frame first, then the
        # best classical cut of either frame, if within the threshold.
        splits = [
            (candidate,) + _classical_split(candidate, epsilon, classical_safety)
            for candidate in scans
        ]
        chosen = next((split for split in splits if split[2]), None)
        if chosen is None:
            accepted_splits = [split for split in splits if split[1] is not None]
            if accepted_splits:
                chosen = min(
                    accepted_splits,
                    key=lambda split: split[0].robust_errors[split[1]],
                )
        if chosen is not None:
            chosen_scan, best, certified, accepted = chosen
            errors = chosen_scan.robust_errors
            cut = chosen_scan.cut(best)
            where = (
                ""
                if chosen_scan.frame == "full"
                else f" of the local frame's {chosen_scan.n_rotations} rotations"
            )
            common.update(
                classical_expectation=float(chosen_scan.corrected_values[best]),
                classical_error=float(errors[best]),
                classical_fidelity=float(chosen_scan.head_fidelity[best]),
                classical_frame=chosen_scan.frame,
            )
            if certified:
                reason = (
                    f"At k = {cut}{where} neither the head MPS nor the tail MPO "
                    "truncates at chi_max: the split computes <O> = "
                    f"{chosen_scan.corrected_values[best]:.6g} exactly on a laptop."
                )
            else:
                reason = (
                    f"The classical split at k = {cut}{where} gives <O> = "
                    f"{chosen_scan.corrected_values[best]:.6g} (the split with its "
                    "jumps put back), with a telescopic error "
                    f"estimate of {errors[best]:.3g} (head "
                    f"{chosen_scan.head_errors[best]:.3g}, tail "
                    f"{chosen_scan.tail_bias[best]:.3g}, crossing "
                    f"{chosen_scan.crossing_errors[best]:.3g}) <= "
                    f"{classical_safety:g} * epsilon: "
                    "no device is needed (an estimate, not a certificate)."
                )
            supported = chosen_scan.exact_positions if certified else accepted
            return CutRecipe(
                verdict="classical",
                cut=cut,
                optimal_cuts=_ranges(np.flatnonzero(chosen_scan.at_cuts(supported))),
                profitable_cuts=(),
                reason=reason,
                scores=(),
                within_shot_budget=None,
                certified=certified,
                **common,
            )
        first_exact_cut = scan.first_exact_cut
        first_device_cut = (
            scan.first_biased_cut(bias_budget) if bias_budget > 0 else first_exact_cut
        )
        variances = collector.variances

        def bias_at(cut):
            return float(scan.tail_bias[scan.position(cut)])

    else:
        # Step 2b: the forward HSMPO at chi_max, held to the same accuracy as the
        # device: <O> within classical_safety * epsilon. The difference between
        # chi_max and chi_max / 2 estimates the error only while the truncation is
        # mild: two runs that both lose most of the state can agree on a wrong
        # value, so the run at chi_max must also keep classical_min_fidelity.
        if classical_check == "forward":
            value, error, fidelity, seconds, frame = _forward_check(
                model, pauli, max_bond_dimension
            )
            common.update(
                classical_expectation=value,
                classical_error=error,
                classical_fidelity=fidelity,
                classical_seconds=seconds,
                classical_method="forward",
                classical_frame=frame,
            )
            if (
                error <= classical_safety * epsilon
                and fidelity >= classical_min_fidelity
            ):
                return CutRecipe(
                    verdict="classical",
                    cut=n_rotations,
                    optimal_cuts=((n_rotations, n_rotations),),
                    profitable_cuts=(),
                    reason=(
                        f"HSMPO at chi_max gives <O> = {value:.6g}, within "
                        f"{error:.3g} <= {classical_safety:g} * epsilon of HSMPO at "
                        f"chi_max / 2, with truncation fidelity {fidelity:.4g}, in "
                        f"{seconds:.3g} s: no device is needed."
                    ),
                    first_exact_cut=None,
                    scores=(),
                    within_shot_budget=None,
                    certified=fidelity >= 1 - _LOST_WEIGHT_TOLERANCE,
                    **common,
                )

        # Step 3: one backward fold at chi_max, for k* and Var(k).
        first_exact_cut, variances = _backward_sweep(
            model, backpropagated, rotations, light_cone, max_bond_dimension, variance
        )
        common["first_exact_cut"] = first_exact_cut
        if first_exact_cut == 0:
            head_fits = np.flatnonzero(head_bound <= budget)
            return CutRecipe(
                verdict="classical",
                cut=0,
                optimal_cuts=_ranges(head_fits),
                profitable_cuts=(),
                reason=(
                    "The whole chain folds into the observable without truncation "
                    "at chi_max: the expectation is computed exactly on a laptop."
                ),
                scores=(),
                within_shot_budget=None,
                certified=True,
                **{**common, "classical_method": "fold", "classical_frame": "full"},
            )

        # Step 3b: the head of k* on the laptop too. With the tail exact, an
        # untruncated head makes the split exact.
        if classical_check == "forward":
            head_fidelity = _head_fidelity(
                model, rotations, light_cone, first_exact_cut, max_bond_dimension
            )
            if head_fidelity >= 1 - _LOST_WEIGHT_TOLERANCE:
                equivalent = _candidate_cuts(
                    first_exact_cut, light_cone, n_rotations, None
                )[0]
                return CutRecipe(
                    verdict="classical",
                    cut=first_exact_cut,
                    optimal_cuts=(equivalent,),
                    profitable_cuts=(),
                    reason=(
                        f"At k* = {first_exact_cut} both the head MPS and the tail "
                        "MPO fit in chi_max untruncated: the split computes the "
                        "expectation exactly on a laptop."
                    ),
                    scores=(),
                    within_shot_budget=None,
                    certified=True,
                    **{
                        **common,
                        "classical_method": "split",
                        "classical_frame": "full",
                    },
                )

        first_device_cut = first_exact_cut

        def bias_at(cut):
            return 0.0

    # Steps 4 and 5: price the heads of the cuts k >= k*, and decide.
    scores = tuple(
        _score(
            model,
            pauli,
            (cut, last),
            variances[sum(1 for index in light_cone if index >= cut)],
            max_bond_dimension,
            gamma,
            epsilon,
            original_log_shots,
            tail_bias=bias_at(cut),
        )
        for cut, last in _candidate_cuts(
            first_device_cut, light_cone, n_rotations, n_cuts
        )
    )
    best = min(scores, key=lambda score: score.log_shots)
    profitable = [score for score in scores if score.shot_ratio < 1]
    profitable_cuts = _score_ranges(profitable)
    if best.shot_ratio < 1:
        optimal = [
            score
            for score in profitable
            if score.log_shots <= best.log_shots + np.log(shot_tolerance)
        ]
        frame = best.last_equivalent_cut == n_rotations
        verdict = "frame" if frame else "hybrid"
        cut, log_shots = best.cut, best.log_shots
        optimal_cuts = _score_ranges(optimal)
        tail_text = f"the tail is exact from k* = {first_exact_cut}"
        if best.tail_bias > 0:
            tail_text = (
                f"the tail at k = {best.cut} is truncated with an estimated bias "
                f"of {best.tail_bias:.3g} (k* = {first_exact_cut})"
            )
        reason = (
            f"No classical computation reaches epsilon at chi_max, {tail_text}, and "
            + (
                "the whole chain compiled in the Clifford frame, nothing folded, "
                if frame
                else f"the head at k = {best.cut}, the rest folded, "
            )
            + f"needs {best.shot_ratio:.3g} times the shots of the original "
            "circuit."
        )
    else:
        verdict, cut, optimal_cuts = "quantum", None, ()
        log_shots = original_log_shots
        reason = (
            "No classical computation reaches epsilon at chi_max, and no cut "
            f"with a tail within the bias budget (k >= {first_device_cut}) needs fewer "
            f"shots than the original circuit (best ratio {best.shot_ratio:.3g} "
            f"at k = {best.cut}): run the original circuit."
        )
    certified = None if verdict == "quantum" else best.tail_bias == 0
    within_budget = None
    if max_shots is not None:
        within_budget = bool(log_shots <= np.log(max_shots))
        if not within_budget:
            reason = (
                f"Infeasible: the best option ({verdict}) needs "
                f"{_exp(log_shots):.3g} shots, more than max_shots = "
                f"{max_shots:.3g}, and no classical computation reaches "
                "epsilon at chi_max."
            )
            verdict = "infeasible"
    return CutRecipe(
        verdict=verdict,
        cut=cut,
        optimal_cuts=optimal_cuts,
        profitable_cuts=profitable_cuts,
        reason=reason,
        scores=scores,
        within_shot_budget=within_budget,
        certified=certified,
        **common,
    )


def _forward_check(model, pauli, max_bond_dimension):
    """
    Step 2b: ``<O>`` from the light-cone rotations evolved forward with HSMPO
    at ``max_bond_dimension``, in the Clifford frame ``"auto"`` picks.

    The MPS evolution is asked for explicitly: ``method="auto"`` could
    contract the light cone exactly instead, which step 2c already tried.

    Returns:
        ``(value, error, fidelity, seconds, frame)``: the expectation, the error
        estimate ``|<O>_chi - <O>_{chi/2}|`` (0 if the run at ``chi`` is
        untruncated, ``inf`` if ``chi = 1`` truncates), the truncation fidelity
        at ``chi``, the wall-clock seconds of the check and the frame of the
        run at ``chi``.
    """
    start = time.perf_counter()
    forward = HSMPO(
        model.ansatz,
        max_bond_dimension=max_bond_dimension,
        initial_state=model.initial_state,
        progress=False,
        stab_engine=model.stab_engine,
        tn_engine=model.tn_engine,
        clifford_frame="auto",
    )
    value, fidelity = forward.expectation(
        pauli, return_fidelity=True, method="mps_evolution"
    )
    value, fidelity = float(np.real(value)), float(np.real(fidelity))
    frame = forward.last_frame
    if fidelity >= 1 - _LOST_WEIGHT_TOLERANCE:
        error = 0.0
    elif max_bond_dimension < 2:
        error = float("inf")
    else:
        forward.max_bond_dimension = max_bond_dimension // 2
        half = forward.expectation(pauli, method="mps_evolution")
        error = abs(value - float(np.real(half)))
    return value, error, fidelity, time.perf_counter() - start, frame


def _exact_check(model, pauli):
    """
    Step 2c: ``<O>`` from the light cone contracted exactly
    (:mod:`~mpstab.evolutors.contraction`), if it fits
    :data:`~mpstab.evolutors.contraction.EXACT_CONTRACTION_FLOP_BUDGET`.

    The full frame is tried first, the local one only if the full one does not
    fit. A frame whose greedy order costs more than ``_SEARCH_GAIN`` times the
    budget is dropped without an order search, which on such a network can
    take minutes. Otherwise the cost is that of the order cotengra finds, and
    its search is bounded in time: near the budget, whether a circuit fits can
    depend on the machine. The value, when there is one, is exact either way.

    Returns:
        ``(value, frame, seconds)``, or ``None`` if no frame fits the budget.
    """
    start = time.perf_counter()
    budget = contraction.EXACT_CONTRACTION_FLOP_BUDGET
    vectors = model._initial_vectors()
    for frame in FRAMES:
        if frame != "full" and not _has_local_frame(model):
            continue
        rotations, clifford_circuit = _frame_chain(model, frame)
        backpropagated, sign = model.stab_engine.backpropagate(
            observable=pauli, clifford_circuit=clifford_circuit
        )
        kept = pauli_light_cone(
            [generator for generator, _ in rotations], [backpropagated], model.nqubits
        )
        network = contraction.light_cone_network(
            [rotations[index] for index in kept], backpropagated, vectors
        )
        greedy = network.contraction_tree(optimize="greedy", output_inds=())
        if greedy.total_flops() > _SEARCH_GAIN * budget:
            continue
        tree = contraction.plan_contraction(network, budget)
        if tree.total_flops() > budget:
            continue
        value = sign * float(np.real(contraction.contract(network, tree)))
        return value, frame, time.perf_counter() - start
    return None


def _local_frame_affordable(model, pauli, full_light_cone) -> bool:
    """
    Whether the telescopic check scans the local frame too: the circuit has
    two-qubit Clifford gates, and the local light cone has at most
    ``_LOCAL_FRAME_MAX_RATIO`` times the ``full_light_cone`` rotations.
    """
    if not _has_local_frame(model):
        return False
    rotations, clifford_circuit = _frame_chain(model, "local")
    backpropagated, _ = model.stab_engine.backpropagate(
        observable=pauli, clifford_circuit=clifford_circuit
    )
    local = pauli_light_cone(
        [generator for generator, _ in rotations], [backpropagated], model.nqubits
    )
    return len(local) <= _LOCAL_FRAME_MAX_RATIO * max(full_light_cone, 1)


def _has_local_frame(model) -> bool:
    """Whether the local frame differs from the full one: two-qubit Cliffords."""
    local_magic_gates, _ = _localize_cliffords(
        model.magic_gates, model.clifford_circuit
    )
    return len(local_magic_gates) != len(model.magic_gates)


def _classical_split(scan, epsilon, safety):
    """
    The classical split of a telescopic ``scan``: ``(position, certified,
    accepted)``. A split that truncates nothing comes first (its estimate is
    0); otherwise the best classical cut, ``scan.best_position``, the smallest
    ``robust_errors``, if within ``safety * epsilon``; ``position`` is ``None``
    if it is not. ``accepted`` marks every cut within the threshold.
    """
    errors = scan.robust_errors
    accepted = errors <= safety * epsilon
    exact = scan.exact_positions
    if exact.any():
        return int(np.flatnonzero(exact)[0]), True, accepted
    best = scan.best_position
    if accepted[best]:
        return best, False, accepted
    return None, False, accepted


def _head_fidelity(model, rotations, light_cone, cut, max_bond_dimension) -> float:
    """
    Step 3b: the squared norm of the head MPS of ``cut``, its light-cone
    rotations evolved at ``max_bond_dimension``.
    """
    engine = model.tn_engine
    state = engine.build_circuit_mps(
        n=model.nqubits,
        initial_state_circuit=model.initial_state,
        max_bond_dimension=max_bond_dimension,
    )
    head = [rotations[index] for index in light_cone if index < cut]
    engine.pauli_rots(state, head, max_bond_dimension)
    return float(np.real(engine.squared_norm(state)))


def _backward_sweep(
    model, backpropagated, rotations, light_cone, max_bond_dimension, variance
):
    """
    Step 3: fold the light-cone tail rotations into the observable one at a
    time, from the last, at ``max_bond_dimension``, until one loses weight.

    Returns:
        ``(k*, variances)``: the first cut whose tail folds untruncated (0 if
        the whole chain does), and ``{m: {measurement: Var}}``, the
        single-shot variance of the tail made of the last ``m`` light-cone
        rotations for each measurement ``variance`` asks for, for every
        untruncated ``m``. For Pauli sampling it is the bound
        ``prod_j (|cos theta_j| + |sin theta_j|)**2``, which :func:`_score`
        replaces with the variance of the measurement plan at the cuts it
        prices. The biased probabilities of each tail start from the previous
        tail's, one rotation shorter, so a few sweeps reach them.
    """
    engine = model.tn_engine
    operator = engine.pauli_mpo(backpropagated)
    pauli_variance = 1.0
    probabilities = None
    empty = "pauli" if variance in ("best", "pauli") else variance
    variances = {0: {empty: 1.0}}
    for position, index in enumerate(reversed(light_cone), start=1):
        generator, angle = rotations[index]
        operator = engine.conjugate_operator_many(
            operator, [(generator, angle)], max_bond_dimension
        )
        sites = engine.operator_site_arrays(operator)
        if 1.0 - fold_fidelity(sites, model.nqubits) > _LOST_WEIGHT_TOLERANCE:
            return index + 1, variances
        angle = float(angle)
        pauli_variance *= (abs(np.cos(angle)) + abs(np.sin(angle))) ** 2
        candidates = {}
        if variance in ("best", "pauli"):
            candidates["pauli"] = pauli_variance
        if variance != "pauli":
            uniform = float(shadow_variance_from_mpo(sites))
            if variance in ("best", "shadows"):
                candidates["shadows"] = uniform
            if variance in ("best", "biased_shadows"):
                probabilities = optimal_shadow_probabilities(
                    [sites], initial=probabilities
                )
                biased = float(shadow_variance_from_mpo(sites, probabilities))
                candidates["biased_shadows"] = min(uniform, biased)
        variances[position] = candidates
    return 0, variances


class _TailVariances:
    """
    The ``on_tail`` hook of the telescopic scan: the single-shot variance of
    every tail the backward sweep reaches, as :func:`_backward_sweep` records
    them, ``{m: {measurement: Var}}`` with ``m`` the light-cone rotations in
    the tail, until the tail's estimated bias exceeds ``max_bias``.
    """

    def __init__(self, engine, chain, variance, max_bias):
        self.engine = engine
        self.chain = chain
        self.variance = variance
        self.max_bias = max_bias
        self.pauli_variance = 1.0
        self.probabilities = None
        self.variances = {}

    def __call__(self, position, operator, bias):
        if bias > self.max_bias:
            return
        variance = self.variance
        count = len(self.chain) - position
        if count == 0:
            empty = "pauli" if variance in ("best", "pauli") else variance
            self.variances[0] = {empty: 1.0}
            return
        angle = float(self.chain[position][1])
        self.pauli_variance *= (abs(np.cos(angle)) + abs(np.sin(angle))) ** 2
        candidates = {}
        if variance in ("best", "pauli"):
            candidates["pauli"] = self.pauli_variance
        if variance != "pauli":
            sites = self.engine.operator_site_arrays(operator)
            uniform = float(shadow_variance_from_mpo(sites))
            if variance in ("best", "shadows"):
                candidates["shadows"] = uniform
            if variance in ("best", "biased_shadows"):
                self.probabilities = optimal_shadow_probabilities(
                    [sites], initial=self.probabilities
                )
                biased = float(shadow_variance_from_mpo(sites, self.probabilities))
                candidates["biased_shadows"] = min(uniform, biased)
        self.variances[count] = candidates


def _candidate_cuts(first_exact_cut, light_cone, n_rotations, n_cuts):
    """
    ``(cut, last_equivalent_cut)`` of each class of equivalent cuts ``>= k*``,
    subsampled evenly to at most ``n_cuts`` classes, the first and last kept.

    Cuts with the same light-cone rotations in their head are equivalent; a new
    class starts right after each light-cone rotation.
    """
    starts = [first_exact_cut] + [
        index + 1 for index in light_cone if index + 1 > first_exact_cut
    ]
    starts = sorted(set(starts))
    classes = [
        (start, (starts[i + 1] - 1) if i + 1 < len(starts) else n_rotations)
        for i, start in enumerate(starts)
    ]
    if n_cuts is not None and len(classes) > n_cuts:
        picks = np.unique(np.linspace(0, len(classes) - 1, max(n_cuts, 2)).round())
        classes = [classes[int(i)] for i in picks]
    return classes


def _score(
    model,
    pauli,
    cuts,
    variances,
    max_bond_dimension,
    gamma,
    epsilon,
    original_log_shots,
    tail_bias=0.0,
):
    """
    Steps 4 and 5 at one class ``cuts = (cut, last_equivalent_cut)``:
    resynthesise the head of ``cut`` and price its shots, with the cheapest of
    the tail ``variances = {measurement: Var}``.

    The Pauli-sampling variance is that of the plan
    :class:`~mpstab.qpu.measurement.pauli.PauliSampling` builds at this cut,
    ``(sum_G sqrt(V_G))**2`` over its qubit-wise-commuting groups after the
    residual fold, when its sampled strings keep at least
    ``_MIN_RETAINED_WEIGHT`` of the tail, with as few samples as do so, up to
    ``_MAX_STRING_SAMPLES``; otherwise the sampled plan would be biased, and
    the bound of the sweep stays. A tail with an estimated bias leaves
    ``epsilon - tail_bias`` to the statistical error.
    """
    cut, last = cuts
    resynthesis = model.resynthesize_head(cut, observable=pauli)
    variances = dict(variances)
    string_samples = None
    if variances.get("pauli", 1.0) > 1.0:
        planned, retained, samples = PauliSampling().tail_variance(
            model,
            {pauli: 1.0},
            cut,
            resynthesis,
            max_bond_dimension,
            seed=0,
            min_retained_weight=_MIN_RETAINED_WEIGHT,
            max_string_samples=_MAX_STRING_SAMPLES,
        )
        if retained >= _MIN_RETAINED_WEIGHT and planned < variances["pauli"]:
            variances["pauli"] = planned
            string_samples = samples
    # Ties go to the simpler measurement, first in this order.
    measurement = min(variances, key=variances.get)
    if measurement != "pauli":
        string_samples = None
    tail_variance = variances[measurement]
    n_two_qubit_gates = resynthesis.n_two_qubit_gates
    log_shots = _log_shots(tail_variance, n_two_qubit_gates, gamma, epsilon - tail_bias)
    return CutScore(
        cut=cut,
        last_equivalent_cut=last,
        tail_variance=float(tail_variance),
        measurement=measurement,
        n_two_qubit_gates=n_two_qubit_gates,
        log_shots=log_shots,
        shot_ratio=_exp(log_shots - original_log_shots),
        string_samples=string_samples,
        tail_bias=float(tail_bias),
    )


def _log_shots(tail_variance, n_two_qubit_gates, gamma, epsilon) -> float:
    """``ln(Var exp(2 gamma N_2q) / epsilon**2)``, the shots of Eq. (N)."""
    return float(
        np.log(tail_variance) + 2 * gamma * n_two_qubit_gates - 2 * np.log(epsilon)
    )


class _Span:
    """
    A subspace of GF(2)**m grown one vector at a time, the vectors as Python
    ints, kept in echelon form keyed by leading bit.
    """

    def __init__(self):
        self.basis = {}

    def add(self, vector: int) -> int:
        """Add ``vector``; return 1 if it raised the dimension, else 0."""
        while vector:
            lead = vector.bit_length() - 1
            pivot = self.basis.get(lead)
            if pivot is None:
                self.basis[lead] = vector
                return 1
            vector ^= pivot
        return 0


def _bit_masks(generators: Sequence[str]):
    """The X and Z parts of each Pauli string as ints, qubit ``q`` at bit ``q``."""
    x_bits, z_bits = [], []
    for generator in generators:
        x = z = 0
        for qubit, letter in enumerate(generator.upper()):
            if letter in "XY":
                x |= 1 << qubit
            if letter in "ZY":
                z |= 1 << qubit
        x_bits.append(x)
        z_bits.append(z)
    return x_bits, z_bits


def _single_pauli(observable: Observable, nqubits: int) -> str:
    """The observable as one Pauli string; the recipe prices a single string."""
    constant, terms = pauli_terms(observable, nqubits)
    if constant != 0 or len(terms) != 1:
        raise ValueError(
            "The recipe takes a single Pauli string; run it on each term of a "
            "Hamiltonian separately."
        )
    return next(iter(terms))


def _two_qubit_gates(circuit, support: Sequence[int] | None = None) -> int:
    """
    Gates acting on two or more qubits in a qibo circuit, measurements aside.
    With ``support``, only those in the backward causal cone of these qubits:
    walking the circuit backwards, a gate enters the cone if it touches a qubit
    of the cone, and its qubits join the cone.
    """
    cone = None if support is None else set(support)
    count = 0
    for gate in reversed(circuit.queue):
        if isinstance(gate, gates.M):
            continue
        if cone is not None:
            if cone.isdisjoint(gate.qubits):
                continue
            cone.update(gate.qubits)
        count += len(gate.qubits) >= 2
    return count


def _ranges(cuts) -> tuple[tuple[int, int], ...]:
    """Integers merged into sorted ``(first, last)`` runs of consecutive ones."""
    runs = []
    for cut in sorted(int(value) for value in cuts):
        if runs and cut == runs[-1][1] + 1:
            runs[-1][1] = cut
        else:
            runs.append([cut, cut])
    return tuple((first, last) for first, last in runs)


def _score_ranges(scores) -> tuple[tuple[int, int], ...]:
    """The cuts of the equivalence classes of ``scores``, merged into runs."""
    return _ranges(
        cut
        for score in scores
        for cut in range(score.cut, score.last_equivalent_cut + 1)
    )


def _ranges_text(ranges) -> str:
    """``(first, last)`` runs as text, e.g. ``"k in [3, 7] U [9, 9]"``."""
    if not ranges:
        return "no cut"
    return "k in " + " U ".join(f"[{first}, {last}]" for first, last in ranges)


def _exp(log_value: float) -> float:
    """``exp`` that returns ``inf`` instead of overflowing."""
    return float(np.exp(log_value)) if log_value < 709 else float("inf")
