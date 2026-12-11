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
   jumps estimates the error of each split. A split that truncates nothing is
   exact: the verdict is classical and ``certified``. Otherwise a split whose
   estimate is within ``classical_safety * epsilon`` (``classical_safety_both
   * epsilon`` where head and tail both truncate, since there the estimate can
   miss by a factor of a few) gives a classical verdict that is an estimate,
   not a certificate (``certified=False``). The
   tail jumps alone estimate the bias of a truncated tail with an exact head:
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
   with ``b(k)`` the estimated tail bias (0 for an exact tail) plus, for Pauli
   sampling, the weight of the strings its plan leaves out, against
   the original circuit's ``exp(2 gamma N_2q^orig) / epsilon**2``, with
   ``N_2q^orig`` the CNOTs of the original circuit (initial state included)
   on the part the observable sees (:mod:`mpstab.qpu.synthesis.cone`):
   frame or hybrid at the cut with the fewest shots if it beats
   the original, quantum otherwise, and infeasible if the winner exceeds
   ``max_shots``.

Run it through :meth:`mpstab.evolutors.hqsmpo.HQSMPO.recipe`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import numpy as np
from qibo import Circuit, gates
from scipy.special import logsumexp

from mpstab.evolutors.hsmpo import HSMPO
from mpstab.evolutors.initial_cut import initial_cut_rows
from mpstab.evolutors.telescopic import (
    TelescopicScan,
    telescopic_scan,
    with_strict_svd_cutoff,
)
from mpstab.hamiltonians import Observable, pauli_terms
from mpstab.models.noise import NoiseModel
from mpstab.qpu.measurement.diagonalize import Diagonalize
from mpstab.qpu.measurement.pauli import PauliSampling
from mpstab.qpu.measurement.pauli_expansion import (
    fold_fidelity,
    optimal_shadow_probabilities,
    shadow_variance_from_mpo,
)
from mpstab.qpu.pricing import (
    Mitigation,
    readout_scales,
    resolve_mitigation,
    string_fidelities,
)
from mpstab.qpu.synthesis.cone import observable_cone, two_qubit_cost
from mpstab.qpu.synthesis.utils import (
    PauliImage,
    count_two_qubit_gates,
    head_to_qibo_circuit,
)

if TYPE_CHECKING:
    from mpstab.evolutors.hqsmpo import HQSMPO

__all__ = ["CutRecipe", "CutScore", "cut_bounds", "run_recipe"]

#: Weight a backward fold step may lose, relative to the operator's norm, and
#: still count as untruncated. The recipe folds at the strict SVD cutoff
#: (:data:`~mpstab.evolutors.telescopic.STRICT_SVD_CUTOFF`), so roundoff stays
#: far below it and a step that loses more was cut by the bond cap.
_LOST_WEIGHT_TOLERANCE = 1e-10

#: Share of the statistical budget ``epsilon - tail_bias`` the Pauli strings a
#: sampling plan leaves out may take. Their weight ``sqrt(sum c_P**2)`` (exact,
#: from the folded MPO's norm) estimates the bias they leave: it is what the
#: bias would be if their expectations had random signs, and it was above the
#: exact bias on every circuit checked against a statevector, by 2 to 40 times.
#: The bound ``sum |c_P|`` is not computable. The recipe samples more strings
#: until their weight is within the share, and does not price Pauli sampling
#: at a cut where it never is.
_STRING_BIAS_SHARE = 0.25

#: Most Pauli strings the recipe samples per tail to reach
#: ``_STRING_BIAS_SHARE``, from PauliSampling's default up, four times more at
#: each attempt.
_MAX_STRING_SAMPLES = 12800

#: Variance proxies the recipe can price shots with.
_VARIANCES = ("best", "pauli", "shadows", "biased_shadows")

#: How the recipe decides whether a laptop is enough, besides the bounds.
_CLASSICAL_CHECKS = ("telescopic", "forward", "bounds")

#: How the recipe damps the signal of a measured string: by the two-qubit gate
#: count, ``exp(-gamma N_2q)``, or by its own fidelity under a noise model.
_DAMPINGS = ("gates", "strings")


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
            "optimal")``), the one the recipe's ``variance`` picked, or
            ``"diagonalize"`` (the recipe's ``diagonalize``, its rotations
            synthesised with the head).
        n_two_qubit_gates: two-qubit gates the device runs, ``N_2q(k)``: those
            of the resynthesised head, plus those of the residual for shadows
            that append it; for ``"diagonalize"``, those of the head
            synthesised together with ``D``.
        log_shots: ``ln N_shots(k)``, kept in logarithms since the shots
            overflow a float for long heads.
        shot_ratio: ``N_shots(k) / N_shots^orig``; below 1 the cut needs fewer
            shots than the original circuit.
        string_samples: for a cut priced with the Pauli-sampling plan, the
            strings sampled per term to build it: measure with
            ``PauliSampling(n_string_samples=string_samples)``; ``None``
            otherwise.
        tail_bias: the telescopic estimate of the bias of the truncated tail,
            ``sum_{s >= k} |t_s|``; 0 for an exact tail.
        string_bias: for a cut priced with the Pauli-sampling plan, the
            estimated bias of the strings it leaves out,
            ``sqrt(sum_{P not sampled} c_P**2)``; 0 otherwise. The shots are
            priced for a statistical error ``epsilon - tail_bias -
            string_bias``.
        gate_count_log_shots: ``ln N_shots(k)`` with the signal damped by the
            gate count, ``exp(-gamma N_2q(k))``, the pessimistic price; equal
            to ``log_shots`` with ``damping="gates"``.
        tail_handling: for shadows, how the device takes the Clifford
            residual: ``"fold"`` (folded into the tail, the device runs the
            head alone) or ``"append_to_head_circuit"`` (run after the head,
            its two-qubit gates counted in ``n_two_qubit_gates``), the
            cheaper; measure with ``ClassicalShadows(tail_handling=...)``.
            ``None`` for Pauli sampling, which folds it.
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
    string_bias: float = 0.0
    gate_count_log_shots: float | None = None
    tail_handling: str | None = None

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
        original_two_qubit_gates: CNOTs of the original circuit, initial
            state included, on the part the observable sees, ``N_2q^orig``
            (:func:`~mpstab.qpu.synthesis.cone.observable_cone`, then
            :func:`~mpstab.qpu.synthesis.cone.two_qubit_cost`).
        original_log_shots: ``ln N_shots^orig``, priced as the cuts are (the
            same damping, readout and mitigation).
        original_gate_count_log_shots: ``ln N_shots^orig`` with the signal
            damped by the gate count.
        initial_cut: with ``initial_cut_check``, one
            :class:`~mpstab.evolutors.initial_cut.InitialCutRow` per initial
            cut checked at the best priced cut; ``None`` otherwise.
        scores: the priced cuts, in increasing order (steps 4 and 5).
        within_shot_budget: whether the best device option fits in
            ``max_shots``; ``None`` if no budget was given or the verdict is
            classical.
        original_two_qubit_gates_total: all the two-qubit gates of the
            original circuit, as written.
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
        telescopic: the telescopic scan, with ``classical_check=
            "telescopic"``; then ``classical_expectation``,
            ``classical_error`` and ``classical_fidelity`` are those of its best
            classical cut, and ``first_exact_cut`` its ``k*``.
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
    original_gate_count_log_shots: float | None = None
    initial_cut: tuple | None = None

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
        if self.telescopic is not None:
            scan = self.telescopic
            lines.append(
                f"Telescopic classical check: best split at k = {scan.best_cut}, "
                f"<O> = {scan.best_value:.6g}, estimated error {scan.best_error:.3g} "
                f"(head {scan.head_errors[scan.best_position]:.3g}, tail "
                f"{scan.tail_bias[scan.best_position]:.3g}), {scan.seconds:.3g} s."
            )
        elif self.classical_error is not None:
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
                f"Original circuit: {self.original_two_qubit_gates} CNOTs "
                f"on the part the observable sees "
                f"({self.original_two_qubit_gates_total} two-qubit gates as "
                f"written), "
                f"{self.original_shots:.3g} shots at epsilon = {self.epsilon:g}, "
                f"gamma = {self.gamma:g}."
            )
            lines.append(
                "  cut      Var(k)            measured  N_2q(k)  tail bias  str. bias"
                "      shots  shots/orig"
            )
            for score in self.scores:
                span = (
                    f"{score.cut}"
                    if score.cut == score.last_equivalent_cut
                    else f"{score.cut}-{score.last_equivalent_cut}"
                )
                measured = score.measurement + (
                    "+residual"
                    if score.tail_handling == "append_to_head_circuit"
                    else ""
                )
                lines.append(
                    f"  {span:<8} {score.tail_variance:6.3g} "
                    f"{measured:>19} {score.n_two_qubit_gates:8d} "
                    f"{score.tail_bias:10.2g} {score.string_bias:10.2g} "
                    f"{score.shots:10.3g} "
                    f"{score.shot_ratio:10.3g}"
                )
        if self.initial_cut:
            lines.append(
                f"Initial cut, checked at k = {self.initial_cut[0].cut} "
                "(estimates; the verdict does not change):"
            )
            lines.append(
                "  k0    max chi  discarded  head  rest|0>  rest|?>  mode        N_2q"
                "  shots/cut"
            )
            for row in self.initial_cut:
                for mode in row.modes:
                    lines.append(
                        f"  {row.initial_cut:<5} {max(row.bond_dimensions):7d} "
                        f"{row.discarded_weight:10.2g} {row.head_gates:5d} "
                        f"{row.rest_gates_zero:8d} {row.rest_gates_unknown:8d}  "
                        f"{mode.name:<10} {mode.n_two_qubit_gates:5d} "
                        f"{mode.shot_ratio:10.3g}"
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


@with_strict_svd_cutoff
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
    classical_safety: float = 0.5,
    classical_min_fidelity: float = 0.99,
    tail_bias: float = 0.0,
    classical_safety_both: float = 0.25,
    checkpoint: int | None = None,
    noise: NoiseModel | None = None,
    damping: str = "gates",
    readout: NoiseModel | float | None = None,
    mitigation: Mitigation | str = "rescaling",
    replicas: int = 64,
    diagonalize: Diagonalize | str | None = None,
    initial_cut_check: bool = False,
    initial_cuts: Sequence[int] | None = None,
    initial_cut_discarded_weight: float = 1e-3,
    initial_cut_experimental: bool = False,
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
    if not 0 < classical_safety_both <= classical_safety:
        raise ValueError(
            "Needs 0 < classical_safety_both <= classical_safety, got "
            f"{classical_safety_both!r}."
        )
    if not 0 <= tail_bias < 1:
        raise ValueError(f"Needs 0 <= tail_bias < 1, got {tail_bias!r}.")
    if tail_bias > 0 and classical_check != "telescopic":
        raise ValueError(
            "A truncated tail (tail_bias > 0) needs the telescopic estimate of "
            'its bias: pass classical_check="telescopic".'
        )
    if damping not in _DAMPINGS:
        raise ValueError(f"Unknown damping {damping!r}, expected one of {_DAMPINGS}.")
    if damping == "strings" and noise is None:
        raise ValueError('damping="strings" needs a noise model: pass noise=.')
    if readout is not None and not isinstance(readout, NoiseModel):
        if not 0 <= readout < 0.5:
            raise ValueError(f"Needs 0 <= readout < 0.5, got {readout!r}.")
    if isinstance(diagonalize, str):
        diagonalize = Diagonalize(diagonalize)
    pricing = _Pricing(
        gamma=gamma,
        noise=noise,
        damping=damping,
        readout=noise if readout is None else readout,
        mitigation=resolve_mitigation(mitigation),
        replicas=replicas,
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
    original = Circuit(model.nqubits)
    original.add(model.initial_state.queue)
    original.add(model.ansatz.circuit.queue)
    original_cone = observable_cone(original, pauli)
    original_gates = two_qubit_cost(original_cone)
    original_log_shots, original_gate_count_log_shots = (
        float(pricing.log_factors(original_cone, [pauli], original_gates, kind)[0])
        - 2 * np.log(epsilon)
        for kind in (damping, "gates")
    )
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
        original_gate_count_log_shots=original_gate_count_log_shots,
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
        common.update(
            classical_expectation=scan.best_value,
            classical_error=scan.best_error,
            classical_fidelity=float(scan.head_fidelity[scan.best_position]),
            classical_seconds=scan.seconds,
            first_exact_cut=scan.first_exact_cut,
            telescopic=scan,
        )
        # Per-cut threshold: classical_safety * epsilon, tightened to
        # classical_safety_both * epsilon where head and tail both truncate,
        # since there the first-order estimate can miss by a factor of a few.
        # An exact split (nothing truncated) is preferred, then the smallest
        # estimate among the cuts within their threshold.
        errors = scan.conservative_errors
        both = scan.head_truncated_upto & scan.tail_truncated_from
        threshold = np.where(both, classical_safety_both, classical_safety) * epsilon
        accepted = errors <= threshold
        exact = scan.exact_positions
        if accepted.any():
            if exact.any():
                best = int(np.flatnonzero(exact)[0])
            else:
                candidates = np.flatnonzero(accepted)
                best = int(candidates[np.argmin(errors[candidates])])
            certified = bool(exact[best])
            cut = scan.cut(best)
            common.update(
                classical_expectation=float(scan.values[best]),
                classical_error=float(errors[best]),
                classical_fidelity=float(scan.head_fidelity[best]),
            )
            if certified:
                reason = (
                    f"At k = {cut} neither the head MPS nor the tail MPO "
                    "truncates at chi_max: the split computes <O> = "
                    f"{scan.values[best]:.6g} exactly on a laptop."
                )
            else:
                factor = classical_safety_both if both[best] else classical_safety
                reason = (
                    f"The classical split at k = {cut} gives <O> = "
                    f"{scan.values[best]:.6g}, with a telescopic error estimate "
                    f"of {errors[best]:.3g} (head {scan.head_errors[best]:.3g}, "
                    f"tail {scan.tail_bias[best]:.3g}) <= {factor:g} * epsilon: "
                    "no device is needed (an estimate, not a certificate)."
                )
            return CutRecipe(
                verdict="classical",
                cut=cut,
                optimal_cuts=_ranges(
                    np.flatnonzero(scan.at_cuts(exact if certified else accepted))
                ),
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
            value, error, fidelity, seconds = _forward_check(
                model, pauli, max_bond_dimension
            )
            common.update(
                classical_expectation=value,
                classical_error=error,
                classical_fidelity=fidelity,
                classical_seconds=seconds,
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
                **common,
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
                    **common,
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
            pricing,
            epsilon,
            original_log_shots,
            tail_bias=bias_at(cut),
            diagonalize=diagonalize,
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
    initial_cut = None
    if initial_cut_check:
        initial_cut = initial_cut_rows(
            model,
            best,
            light_cone,
            pricing,
            epsilon,
            initial_cuts=initial_cuts,
            discarded_weight=initial_cut_discarded_weight,
            experimental=initial_cut_experimental,
        )
    return CutRecipe(
        verdict=verdict,
        cut=cut,
        optimal_cuts=optimal_cuts,
        profitable_cuts=profitable_cuts,
        reason=reason,
        scores=scores,
        within_shot_budget=within_budget,
        certified=certified,
        initial_cut=initial_cut,
        **common,
    )


def _forward_check(model, pauli, max_bond_dimension):
    """
    Step 2b: ``<O>`` from the light-cone rotations evolved forward with HSMPO
    at ``max_bond_dimension``, in the Clifford frame ``"auto"`` picks.

    Returns:
        ``(value, error, fidelity, seconds)``: the expectation, the error
        estimate ``|<O>_chi - <O>_{chi/2}|`` (0 if the run at ``chi`` is
        untruncated, ``inf`` if ``chi = 1`` truncates), the truncation fidelity
        at ``chi``, and the wall-clock seconds of the check.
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
    value, fidelity = forward.expectation(pauli, return_fidelity=True)
    value, fidelity = float(np.real(value)), float(np.real(fidelity))
    if fidelity >= 1 - _LOST_WEIGHT_TOLERANCE:
        error = 0.0
    elif max_bond_dimension < 2:
        error = float("inf")
    else:
        forward.max_bond_dimension = max_bond_dimension // 2
        error = abs(value - float(np.real(forward.expectation(pauli))))
    return value, error, fidelity, time.perf_counter() - start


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
    pricing,
    epsilon,
    original_log_shots,
    tail_bias=0.0,
    diagonalize=None,
):
    """
    Steps 4 and 5 at one class ``cuts = (cut, last_equivalent_cut)``:
    resynthesise the head of ``cut`` and price its shots, with the cheapest of
    the measurements in ``variances``.

    The Pauli-sampling variance is that of the plan
    :class:`~mpstab.qpu.measurement.pauli.PauliSampling` builds at this cut,
    ``(sum_G sqrt(V_G))**2`` over its qubit-wise-commuting groups after the
    residual fold, with as few samples as leave out strings of weight within
    ``_STRING_BIAS_SHARE`` of ``epsilon - tail_bias``, up to
    ``_MAX_STRING_SAMPLES``; that weight is priced as a bias. Where it is never
    within the share, Pauli sampling is not priced, unless it is the only
    measurement asked for. Shadows are priced both ways the device can take
    the Clifford residual: folded into the tail and measured after the head
    alone, or run after the head with its two-qubit gates counted. With
    ``diagonalize``, the head synthesised together with ``D`` is priced with
    the plan of :class:`~mpstab.qpu.measurement.diagonalize.Diagonalize`,
    where ``D`` can be found: not on a tail that is not free-fermion for
    ``"gaussian"``, nor on one of more than ``max_strings`` strings.

    Noise enters string by string: each string's ``c_P**2`` is weighted by
    ``m(f_P) / r_P**2`` (:class:`_Pricing`), so the plan's variance is
    ``(sum_G sqrt(sum_{P in G} c_P**2 m(f_P) / r_P**2))**2``. Shadows take the
    readout per qubit in their variance and the ``c_P**2``-weighted mean of
    ``m(f_P)`` over the plan's strings. Each measurement is priced for the
    statistical error its biases leave, and the cut takes the one with the
    fewest shots.
    """
    cut, last = cuts
    resynthesis = model.resynthesize_head(cut, observable=pauli)
    n_two_qubit_gates = resynthesis.n_two_qubit_gates
    variances = dict(variances)
    budget = epsilon - tail_bias
    biases = dict.fromkeys(variances, 0.0)
    string_samples = None
    grouping = None
    if "pauli" in variances or pricing.damping == "strings":
        target = _STRING_BIAS_SHARE * budget
        grouping, string_bias, samples = PauliSampling().tail_grouping(
            model,
            {pauli: 1.0},
            cut,
            resynthesis,
            max_bond_dimension,
            seed=0,
            max_truncation_l2=target,
            max_string_samples=_MAX_STRING_SAMPLES,
        )
        if "pauli" in variances:
            if string_bias <= target or len(variances) == 1:
                # a bound of 1 is a single string: its variance is 1 exactly
                if variances["pauli"] > 1.0:
                    variances["pauli"] = grouping.shots_for_precision(1.0)
                biases["pauli"] = string_bias
                string_samples = samples
            else:
                del variances["pauli"]
    shadows = [measurement for measurement in variances if measurement != "pauli"]
    plan_strings = plan_weights = None
    if grouping is not None:
        plan_strings = [m for group in grouping.groups for m in group.members]
        plan_weights = np.array(
            [2 * _log(abs(grouping.coefficients[m])) for m in plan_strings]
        )
    # (measurement, tail handling) -> (Var, ln Var_eff for a damping kind, N_2q)
    candidates = {}
    if "pauli" in variances:
        candidates[("pauli", None)] = (
            variances["pauli"],
            lambda kind: pricing.log_plan_variance(
                grouping, resynthesis.circuit, n_two_qubit_gates, kind
            ),
            n_two_qubit_gates,
        )
    if shadows:
        residual_gates = list(resynthesis.residual_gates)
        appended = resynthesis.circuit + head_to_qibo_circuit(
            residual_gates, model.nqubits
        )
        n_appended = n_two_qubit_gates + count_two_qubit_gates(residual_gates)
        frame_strings = (
            None
            if plan_strings is None
            else [_through(string, residual_gates) for string in plan_strings]
        )
        tails = _shadow_variances(
            model, pauli, cut, resynthesis, max_bond_dimension, shadows, pricing
        )
        for (measurement, handling), (plain, readout) in tails.items():
            if handling == "fold":
                circuit, strings, gates_run = (
                    resynthesis.circuit,
                    plan_strings,
                    n_two_qubit_gates,
                )
            else:
                circuit, strings, gates_run = appended, frame_strings, n_appended
            candidates[(measurement, handling)] = (
                plain,
                lambda kind, readout=readout, circuit=circuit, strings=strings, gates_run=gates_run: (
                    np.log(readout)
                    + pricing.log_mean_factor(
                        strings, plan_weights, circuit, gates_run, kind
                    )
                ),
                gates_run,
            )
    if diagonalize is not None:
        try:
            diagonalization, expansion_bias, _ = diagonalize.diagonalize(
                model, {pauli: 1.0}, cut, max_bond_dimension
            )
        except ValueError:  # no D at this cut
            diagonalization = None
        if diagonalization is not None:
            joint = model.resynthesize_head(
                cut, observable=pauli, appended_rotations=diagonalization.rotations
            )
            joint_grouping, _ = diagonalize.measured_grouping(
                model, diagonalization, joint
            )
            biases["diagonalize"] = expansion_bias
            candidates[("diagonalize", None)] = (
                joint_grouping.shots_for_precision(1.0),
                lambda kind: pricing.log_plan_variance(
                    joint_grouping, joint.circuit, joint.n_two_qubit_gates, kind
                ),
                joint.n_two_qubit_gates,
            )
    log_shots, gate_count_log_shots = {}, {}
    for key, (_, log_variance, _) in candidates.items():
        bias = biases[key[0]]
        log_shots[key] = _log_shots(log_variance(pricing.damping), budget - bias)
        gate_count_log_shots[key] = _log_shots(log_variance("gates"), budget - bias)
    # Ties go to the simpler measurement, first in this order.
    key = min(log_shots, key=log_shots.get)
    measurement, handling = key
    if measurement != "pauli":
        string_samples = None
    return CutScore(
        cut=cut,
        last_equivalent_cut=last,
        tail_variance=float(candidates[key][0]),
        measurement=measurement,
        n_two_qubit_gates=candidates[key][2],
        log_shots=log_shots[key],
        shot_ratio=_exp(log_shots[key] - original_log_shots),
        string_samples=string_samples,
        tail_bias=float(tail_bias),
        string_bias=float(biases[measurement]),
        gate_count_log_shots=gate_count_log_shots[key],
        tail_handling=handling,
    )


def _through(string, gates_list) -> str:
    """``string`` conjugated forward through Clifford gates, ``U P U^dag``, sign aside."""
    image = PauliImage(string)
    for name, qubits in gates_list:
        image.after(name, qubits)
    return str(image)


def _shadow_variances(
    model, pauli, cut, resynthesis, max_bond_dimension, measurements, pricing
):
    """
    The single-snapshot variance of each shadow measurement of the tail of
    ``cut``, for both ways of handling the residual:
    ``{(measurement, handling): (Var, Var with the readout)}``. ``"fold"``
    measures the tail with the residual folded in after the head alone;
    ``"append_to_head_circuit"`` the tail as it is after the head and the
    residual. The readout scale ``r_q`` of each qubit divides its basis
    probabilities by ``r_q**2``. Biased shadows take the optimal
    probabilities, or the uniform ones if those are better.
    """
    handlings = {"append_to_head_circuit": None}
    if not model.stab_engine.is_identity(resynthesis.residual_circuit):
        handlings["fold"] = resynthesis.residual_circuit
    scale = pricing.qubit_readout_scales(model.nqubits)
    uniform = np.full((model.nqubits, 3), 1 / 3)
    result = {}
    for handling, residual in handlings.items():
        operator, _ = model.build_post_head_mpo(
            pauli, cut, max_bond_dimension, residual=residual
        )
        sites = model.tn_engine.operator_site_arrays(operator)
        options = {"shadows": uniform}
        if "biased_shadows" in measurements:
            optimal = optimal_shadow_probabilities([sites])
            options["biased_shadows"] = min(
                (optimal, uniform),
                key=lambda probs: float(shadow_variance_from_mpo(sites, probs)),
            )
        for measurement in measurements:
            probabilities = options[measurement]
            result[(measurement, "fold" if residual is not None else handling)] = (
                float(shadow_variance_from_mpo(sites, probabilities)),
                float(
                    shadow_variance_from_mpo(sites, probabilities * scale[:, None] ** 2)
                ),
            )
    if "fold" not in handlings:
        # an identity residual: the two handlings are the same circuit
        result = {
            (measurement, "fold"): value for (measurement, _), value in result.items()
        }
    return dict(sorted(result.items(), key=lambda item: item[0][1] != "fold"))


@dataclass(frozen=True)
class _Pricing:
    """
    The noise model of the recipe's prices: the variance factor
    ``m(f_P) / r_P**2`` of each measured string, in logarithms.

    Attributes:
        gamma: error rate per two-qubit gate of ``damping="gates"``.
        noise: the noise model of ``damping="strings"``.
        damping: ``"gates"`` (``f = exp(-gamma N_2q)`` for every string) or
            ``"strings"`` (:func:`~mpstab.qpu.pricing.string_fidelities`).
        readout: the readout errors, as a noise model or a symmetric
            probability; ``None`` for none.
        mitigation: the variance factor ``m``.
        replicas: Clifford paths of :func:`~mpstab.qpu.pricing.string_fidelities`.
    """

    gamma: float
    noise: NoiseModel | None
    damping: str
    readout: NoiseModel | float | None
    mitigation: Mitigation
    replicas: int

    def log_factors(self, circuit, strings, n_two_qubit_gates, damping) -> np.ndarray:
        """``ln(m(f_P) / r_P**2)`` of each string measured after ``circuit``."""
        return self._log_mitigation(
            circuit, strings, n_two_qubit_gates, damping
        ) - 2 * _log(readout_scales(list(strings), self.readout))

    def log_plan_variance(self, grouping, circuit, n_two_qubit_gates, damping):
        """``ln (sum_G sqrt(sum_{P in G} c_P**2 m(f_P) / r_P**2))**2``."""
        strings = [member for group in grouping.groups for member in group.members]
        factors = dict(
            zip(
                strings,
                self.log_factors(circuit, strings, n_two_qubit_gates, damping),
            )
        )
        per_group = [
            0.5
            * logsumexp(
                [
                    2 * _log(abs(grouping.coefficients[member])) + factors[member]
                    for member in group.members
                ]
            )
            for group in grouping.groups
        ]
        return 2 * float(logsumexp(per_group))

    def log_mean_factor(
        self, strings, log_weights, circuit, n_two_qubit_gates, damping
    ):
        """
        ``ln`` of the mean of ``m(f_P)`` over ``strings`` measured after
        ``circuit``, weighted by ``exp(log_weights)`` (their ``c_P**2``),
        readout aside; ``ln m(exp(-gamma N_2q))`` with ``damping="gates"`` or
        no strings.
        """
        if strings is None or damping == "gates":
            return float(self.mitigation.log_factor(-self.gamma * n_two_qubit_gates))
        factors = self._log_mitigation(circuit, strings, n_two_qubit_gates, damping)
        return float(logsumexp(log_weights + factors) - logsumexp(log_weights))

    def qubit_readout_scales(self, nqubits) -> np.ndarray:
        """``1 - p0 - p1`` of each qubit, ones without readout errors."""
        if self.readout is None:
            return np.ones(nqubits)
        if isinstance(self.readout, NoiseModel):
            return self.readout.readout_attenuation(nqubits)
        return np.full(nqubits, 1.0 - 2.0 * float(self.readout))

    def _log_mitigation(self, circuit, strings, n_two_qubit_gates, damping):
        if damping == "gates":
            log_fidelity = np.full(len(strings), -self.gamma * n_two_qubit_gates)
        else:
            log_fidelity = _log(
                string_fidelities(circuit, strings, self.noise, self.replicas)
            )
        return self.mitigation.log_factor(log_fidelity)


def _log(values):
    """``ln |values|``, ``-inf`` at zero."""
    with np.errstate(divide="ignore"):
        return np.log(np.abs(values))


def _log_shots(log_variance, epsilon) -> float:
    """
    ``ln(Var_eff / epsilon**2)``, the shots of Eq. (N), from ``ln Var_eff``;
    ``inf`` when biases leave no statistical budget, ``epsilon <= 0``.
    """
    if epsilon <= 0:
        return float("inf")
    return float(log_variance - 2 * np.log(epsilon))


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


def _two_qubit_gates(circuit) -> int:
    """Gates acting on two or more qubits in a qibo circuit, measurements aside."""
    return sum(
        len(gate.qubits) >= 2 for gate in circuit.queue if not isinstance(gate, gates.M)
    )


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
