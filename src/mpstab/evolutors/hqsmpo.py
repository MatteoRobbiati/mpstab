"""
The head/tail split of an HSMPO's dressed rotations, measured with finite shots.

The dressed-rotation chain is cut at ``cut_index``. The head is resynthesised
into a circuit a device can run; the tail is folded into the observable, leaving
an MPO. :meth:`HQSMPO.expectation_at_cut` then measures the head against that
observable with a shot budget, by one of the measurement methods of
:mod:`mpstab.qpu.measurement`, passed as an object or by name:

- :class:`~mpstab.qpu.measurement.pauli.PauliSampling` (``"pauli"``) samples
  Pauli strings from the tail MPO and groups them into qubit-wise-commuting
  measurement settings.
- :class:`~mpstab.qpu.measurement.shadows.ClassicalShadows` (``"shadows"``)
  measures random single-qubit Pauli bases and contracts each snapshot against
  the tail MPO directly.

The head is resynthesised by one of the synthesisers of
:mod:`mpstab.qpu.synthesis`, set as ``head_synthesis``.

Resynthesising the head leaves a Clifford residual, so a device prepares
``U(residual) U(head)|psi_0>`` rather than the exact head state the tail
coefficients were derived against. The ``"pauli"`` route corrects for this by
conjugating every sampled string through the residual. The ``"shadows"`` route
takes a ``tail_handling`` option:

- ``"append_to_head_circuit"`` (default) runs the residual as extra gates after
  the head: exact, with the shadow variance of the unfolded tail;
- ``"fold"`` conjugates the observable *and every tail generator* through the
  residual before folding the tail, so the device runs the head alone. A Pauli
  conjugated by a Clifford is a Pauli, so the tail stays a Pauli-rotation fold
  with the same MPO structure, and the result is exactly ``R^dag O' R``. It
  saves the residual's two-qubit gates, but the residual spreads Pauli weight,
  so the shadow variance ``sum_P c_P^2 3^w_P`` of the folded MPO can grow by
  orders of magnitude: whether it pays off depends on the device's two-qubit
  error.

:meth:`HQSMPO.expectation_at_cut` chains three stages that can also be run
separately, e.g. to execute the circuits on a real device and post-process the
results later: :meth:`HQSMPO.plan` builds the circuits and can save them as
OpenQASM, a device backend runs them, and the method's ``estimate`` (or
:func:`~mpstab.qpu.measurement.estimate`) recombines the frequencies using the
plan.

``expectation_at_cut(method="simulation")`` is the classical MPO-MPS
contraction of the same split, with the head as a truncated MPS. It is a
reference for validating the hardware methods, not a measurement route: this
class is meant for hardware, and the hardware methods are the recommended way
to use it.
"""

import warnings
from collections import OrderedDict, namedtuple
from dataclasses import dataclass
from datetime import datetime
from typing import List, Sequence, Tuple, Union

import numpy as np
from qibo import Circuit

from mpstab.evolutors.hsmpo import HSMPO
from mpstab.evolutors.recipe import CutRecipe, run_recipe
from mpstab.evolutors.telescopic import TelescopicScan, telescopic_scan
from mpstab.hamiltonians import Observable, pauli_terms
from mpstab.models.noise import NoiseModel
from mpstab.pauli import pauli_light_cone, validate_pauli_string
from mpstab.qibo_tools.utilized_backends.statevector_exact_simulator import (
    StatevectorExactSimulator,
)
from mpstab.qpu.execution import run_plan, save_circuits
from mpstab.qpu.measurement import (
    Diagonalize,
    ExpectationResult,
    MeasurementMethod,
    MeasurementPlan,
    resolve_method,
)
from mpstab.qpu.measurement.pauli_expansion import (
    fold_fidelity,
    fold_truncation_l2,
    operator_distance,
    operator_norm,
)
from mpstab.qpu.pricing import Mitigation
from mpstab.qpu.synthesis import (
    CnotLadderSynthesis,
    HeadSynthesis,
    RustiqSynthesis,
    count_two_qubit_gates,
    head_to_qibo_circuit,
    resolve_synthesis,
)
from mpstab.qpu.synthesis.blocks import consolidate_blocks
from mpstab.qpu.synthesis.hybrid import circuit_gates, original_then_extraction
from mpstab.qpu.synthesis.search import SearchSynthesis
from mpstab.qpu.synthesis.utils import (
    SymbolicAngle,
    decisions_hold,
    evaluate_angle,
    head_cost,
    product_state_rotations,
    qubit_state_rotations,
    record_decisions,
)

__all__ = [
    "HQSMPO",
    "CutRecipe",
    "ExpectationResult",
    "ResynthesizedHead",
    "TailTruncation",
]


@dataclass(frozen=True)
class ResynthesizedHead:
    """
    A head circuit resynthesised for hardware, plus its Clifford residual.

    Returned by :meth:`HQSMPO.resynthesize_head`.

    Attributes:
        circuit: a runnable qibo ``Circuit``, without measurement gates.
        residual_circuit: the Clifford residual as a qibo ``Circuit``, which a
            stabilizers engine conjugates observables through (``residual=``
            of :meth:`HQSMPO.build_post_head_mpo`).
        residual_gates: the same residual as a gate list, for
            ``tail_handling="append_to_head_circuit"``.
        n_gates: gates in the head.
        n_two_qubit_gates: two-qubit gates in the head.
        cut_index: the split point the head came from.
        method: the name of the synthesis that produced it, e.g.
            ``"extraction"``; ``"cnot_ladder"`` when rustiq was asked for but
            is not installed.
        trials: two-qubit gates of the head each trial of a
            :class:`~mpstab.qpu.synthesis.search.SearchSynthesis` found, before
            the two-qubit blocks are consolidated; one entry for the other
            syntheses.
        appended_rotations: Pauli rotations ``(pauli, angle)`` synthesised
            after the head rotations, as a measurement method asks for (e.g.
            :class:`~mpstab.qpu.measurement.diagonalize.Diagonalize`); empty
            otherwise.
    """

    circuit: object
    residual_circuit: object
    residual_gates: tuple
    n_gates: int
    n_two_qubit_gates: int
    cut_index: int
    method: str
    trials: tuple = ()
    appended_rotations: tuple = ()

    @property
    def spread(self) -> tuple:
        """``(min, median, max)`` of :attr:`trials`."""
        if not self.trials:
            return ()
        values = sorted(self.trials)
        return (values[0], float(np.median(values)), values[-1])


@dataclass(frozen=True)
class TailTruncation:
    """
    How closely the truncated tail fold approximates the exact one, cheapest view
    first. Returned by :meth:`HQSMPO.tail_truncation`.

    The first two fields compare operators only. They depend on the observable
    the tail is folded onto, not on the head state.

    Attributes:
        fidelity_estimate: ``||O_approx||_F**2 / 2**n``, a norm-ratio estimate
            needing only the working truncation, with no exact reference built.
        relative_frobenius_error: ``||O_approx - O_exact||_F / ||O_exact||_F``;
            ``None`` unless ``exact=True`` was requested.
        expval_abs_error: ``|<O_approx> - <O_exact>|`` on the exact head state;
            ``None`` unless ``with_expval=True`` was requested.
    """

    fidelity_estimate: float
    relative_frobenius_error: Union[float, None]
    expval_abs_error: Union[float, None]


@dataclass
class HQSMPO(HSMPO):
    """
    Hybrid Quantum Stabilizer Matrix Product Operator: an
    :class:`~mpstab.evolutors.hsmpo.HSMPO` whose dressed rotations are split
    into a resynthesised head and an MPO tail, with the head measured from a
    finite shot budget.

    The tail needs a tensor-network engine that can conjugate an operator and
    export it as site arrays
    (:meth:`~mpstab.engines.TensorNetworkEngine.conjugate_operator`,
    :meth:`~mpstab.engines.TensorNetworkEngine.operator_site_arrays`), such
    as :class:`~mpstab.engines.QuimbEngine`.

    Args:
        head_synthesis: how the head is resynthesised, a
            :class:`~mpstab.qpu.synthesis.abstract.HeadSynthesis` such as
            ``ExtractionSynthesis(connectivity="line")``, or the name of one
            with its default options: ``"extraction"`` (default), ``"search"``,
            ``"rustiq"`` or ``"cnot_ladder"``. A list of them runs each and
            keeps the cheapest head (fewest two-qubit gates, then the lowest
            two-qubit depth), e.g. ``["extraction", "rustiq"]``.
        light_cone: drop the rotations the observable cannot see, from the
            head the device runs and from the tail that is folded, see
            :meth:`relevant_rotations`. Exact, and off by default.
        original_prefix: also try heads that run a prefix of the original
            circuit and synthesise the rest
            (:func:`~mpstab.qpu.synthesis.hybrid.original_then_extraction`),
            keeping whichever head has the fewest two-qubit gates. With a light
            cone, the magic gates outside it are dropped from the original
            circuit too. Skipped for a synthesis bound to a connectivity and
            for the CNOT ladder, which is kept as built.
        initial_cut: experimental. The first ``initial_cut`` dressed
            rotations, ``k0``, are known to leave a product state: the head
            prepares that state with one-qubit rotations
            (:meth:`initial_cut_rotations`) instead of running them, and
            synthesises the rotations ``[k0:k)`` after it. 0 (default) runs
            them all.
        initial_cut_discarded_weight: the largest weight the state after
            ``initial_cut`` rotations may have outside its closest product
            state; above it, the head raises.
    """

    head_synthesis: Union[str, HeadSynthesis, Sequence] = "extraction"
    light_cone: bool = False
    original_prefix: bool = True
    initial_cut: int = 0
    initial_cut_discarded_weight: float = 1e-12

    def relevant_rotations(self, observable: Observable) -> Tuple[int, ...]:
        """
        Indices of the dressed rotations inside the light cone of ``observable``.

        Going backwards from the observable (a Pauli string in the dressed
        frame, per term), a rotation matters only if its string anticommutes
        with the observable or with a later rotation that matters. Any other
        rotation commutes with everything between itself and its own inverse
        in ``<psi| U^dag O U |psi>``, and cancels: removing it changes nothing.
        For an observable with several terms the union is returned, which is
        what a head shared by all the terms has to keep.

        Cheap (commutation of Pauli strings only) and exact. With a truncated
        tail it stays consistent with the truncation: the rotations removed
        are those that commute with the exact folded observable.
        """
        _, terms = pauli_terms(observable, self.nqubits)
        backpropagated = self.stab_engine.backpropagate_many(
            terms, self.clifford_circuit
        )
        return self._light_cone([pauli for pauli, _ in backpropagated])

    def _light_cone(self, backpropagated_paulis) -> Tuple[int, ...]:
        """Indices of the dressed rotations these Clifford-frame Paulis can see."""
        generators = [generator for generator, _ in self._dressed_rotations()]
        return tuple(
            int(k)
            for k in pauli_light_cone(generators, backpropagated_paulis, self.nqubits)
        )

    def recipe(
        self,
        observable: Observable,
        max_bond_dimension: Union[int, None] = -1,
        gamma: float = 0.018,
        epsilon: float = 1e-2,
        variance: str = "best",
        n_cuts: Union[int, None] = 32,
        shot_tolerance: float = 2.0,
        max_shots: Union[float, None] = 1e8,
        classical_check: str = "telescopic",
        classical_safety: float = 0.5,
        classical_min_fidelity: float = 0.99,
        tail_bias: float = 0.0,
        checkpoint: Union[int, None] = None,
        classical_safety_both: float = 0.25,
        noise: Union[NoiseModel, None] = None,
        damping: str = "gates",
        readout: Union[NoiseModel, float, None] = None,
        mitigation: Union[Mitigation, str] = "rescaling",
        replicas: int = 64,
        diagonalize: Union[Diagonalize, str, None] = None,
        initial_cut_check: bool = False,
        initial_cuts: Union[Sequence[int], None] = None,
        initial_cut_discarded_weight: float = 1e-3,
        initial_cut_experimental: bool = False,
    ) -> CutRecipe:
        """
        Decide whether ``observable`` on this circuit is best computed
        classically, on a device, or split between the two, and at which cuts.

        Runs the steps of :mod:`mpstab.evolutors.recipe`, all classical, and
        holds every option to the same standard, an error within
        ``epsilon``: the light cone of the observable; a priori bounds on the
        bond dimension of the head MPS and of the tail MPO at every cut
        (:func:`~mpstab.evolutors.recipe.cut_bounds`), which give a
        ``"classical"`` verdict if a classical cut fits in the budget; a
        forward HSMPO run at the budget and at half of it, which gives a
        ``"classical"`` verdict if they agree within
        ``classical_safety * epsilon`` and the run at the budget keeps a
        truncation fidelity of at least ``classical_min_fidelity``; one backward fold of the tail at the
        budget, which gives the first cut ``k*`` whose tail is exact and the
        single-shot variance ``Var(k)`` of every later cut, and a
        ``"classical"`` verdict if the head of ``k*`` is exact too; the
        resynthesis of the heads of the cuts ``k >= k*`` with
        ``head_synthesis``; and the shots of each cut,
        ``Var(k) exp(2 gamma N_2q(k)) / epsilon**2``, against the
        ``exp(2 gamma N_2q^orig) / epsilon**2`` of the original circuit, on
        the CNOTs of the part the observable sees
        (:mod:`mpstab.qpu.synthesis.cone`). The verdict
        is ``"frame"`` (the whole chain, cut ``K``) or ``"hybrid"`` (a split,
        ``k < K``) at the cut with the fewest shots if it beats the original
        circuit, and ``"quantum"`` otherwise; ``"infeasible"`` if that best
        option needs more than ``max_shots``.

        Everything is computed on the rotations in the light cone of the
        observable, so the head the recipe prices is the one
        ``HQSMPO(..., light_cone=True)`` runs.

        Args:
            observable: a single Pauli string (qubit-0-leftmost).
            max_bond_dimension: the classical budget ``chi_max``; ``-1`` means
                ``self.max_bond_dimension``. Must be finite.
            gamma: error rate per two-qubit gate of the device, in the model
                where noise damps the signal by ``exp(-gamma N_2q)``.
            epsilon: the target accuracy, for the laptop and the device alike;
                it scales every shot count by ``1 / epsilon**2``.
            variance: the single-shot variance of a tail: ``"pauli"`` (Pauli
                sampling, ``(sum_G sqrt(V_G))**2`` over the groups of the plan
                :class:`~mpstab.qpu.measurement.pauli.PauliSampling` builds at
                the cut, with enough strings that the ones left out weigh at
                most ``(epsilon - tail bias) / 4``, a bias the shots are priced
                for), ``"shadows"``
                (classical shadows, ``sum_P c_P**2 3**w_P`` of the folded MPO),
                ``"biased_shadows"`` (locally biased shadows,
                ``sum_P c_P**2 prod_q 1 / beta_q(P_q)`` at the optimal
                ``beta``) or ``"best"`` (default), the smallest of the three at
                each cut; each score records the measurement it priced.
            n_cuts: at most this many classes of equivalent cuts ``>= k*`` are
                resynthesised, evenly spread, the first and last always kept;
                ``None`` prices them all.
            shot_tolerance: a hybrid cut is optimal when its shots are within
                this factor of the fewest.
            max_shots: the shot budget; above it the verdict is
                ``"infeasible"``. ``None`` sets no budget.
            classical_check: ``"telescopic"`` (default) runs
                :meth:`telescopic_scan` at ``chi_max``: the classical split at
                every cut with an estimate of its error, the best classical
                cut, ``k*`` and the bias of every truncated tail, in one
                forward and one backward sweep. ``"forward"`` runs HSMPO at
                ``chi_max`` and ``chi_max // 2`` and the exact split at
                ``k*``; ``"bounds"`` relies on the bounds and the backward
                fold alone.
            classical_safety_both: the telescopic threshold at the cuts where
                head and tail both truncate, ``classical_safety_both *
                epsilon``: there the first-order estimate can miss the error by
                a factor of a few, so it is held to a tighter bound.
            classical_safety: the check is classical when its error estimate
                (telescopic: of the best classical cut; forward:
                ``|<O>_chi - <O>_{chi/2}|``) is at most
                ``classical_safety * epsilon``.
            classical_min_fidelity: the forward check also needs the
                truncation fidelity of the run at ``chi_max`` to be at least
                this. Two runs that both lose most of the state can agree on a
                wrong value; the fidelity says whether their difference
                measures the error. The telescopic check does not use it.
            tail_bias: the largest estimated bias of a truncated tail, as a
                fraction of ``epsilon``, that a device cut may carry; its
                shots are priced for the statistical error left,
                ``epsilon - bias``. ``0`` (default) keeps the cuts
                ``k >= k*``, whose tail is exact. Needs
                ``classical_check="telescopic"``. The bias is an estimate, not
                a certificate.
            checkpoint: memory of the telescopic scan, see
                :meth:`telescopic_scan`.
            noise: a :class:`~mpstab.models.noise.NoiseModel` of the device,
                for ``damping="strings"`` and, by default, the readout.
            damping: how noise damps the signal of each measured string:
                ``"gates"`` (default) by ``exp(-gamma N_2q)``, the gate count;
                ``"strings"`` by its own fidelity under ``noise``
                (:func:`~mpstab.qpu.pricing.string_fidelities`), through the
                head and, for the original circuit, through the part the
                observable sees. Every score also reports the gate-count
                price, ``gate_count_log_shots``, the pessimistic one.
            readout: the readout errors: a noise model, or the probability
                ``p`` of a symmetric flip on every qubit; ``None`` takes those
                of ``noise``, if any. A string measured on ``w`` qubits is
                rescaled by ``(1 - 2p)**w``, at a variance ``(1 - 2p)**(-2w)``.
            mitigation: how the damped signal is restored, a
                :class:`~mpstab.qpu.pricing.Mitigation` or its name:
                ``"rescaling"`` (default, ``m(f) = f**-2``, which with
                ``damping="gates"`` gives ``exp(2 gamma N_2q)``), ``"zne"``
                or ``"pec"``.
            replicas: Clifford paths per string for ``damping="strings"``.
            diagonalize: also price, at each cut, a unitary ``D`` appended to
                the head and synthesised with it, which rotates the tail onto
                few commuting strings: a
                :class:`~mpstab.qpu.measurement.diagonalize.Diagonalize` or
                its ``kind``, ``"gaussian"`` or ``"greedy"``. ``None`` (the
                default) does not.
            initial_cut_check: experimental. At the best priced cut, estimate
                whether preparing the state after the first ``k0`` light-cone
                rotations, instead of running them, would need fewer shots
                (:mod:`mpstab.evolutors.initial_cut`); the rows go to
                ``CutRecipe.initial_cut`` and the verdict does not change.
            initial_cuts: the ``k0`` to check; ``None`` takes the first three
                commutation layers of the light-cone rotations
                (:func:`~mpstab.evolutors.initial_cut.commutation_layer_ends`).
            initial_cut_discarded_weight: the weight the MPS of that state may
                leave out.
            initial_cut_experimental: also price the quasi-probability
                sampling of that state over product states.

        Returns:
            A :class:`~mpstab.evolutors.recipe.CutRecipe`; its ``verdict``,
            ``cut`` and ``optimal_cuts`` answer the question, and ``summary()``
            prints them with the numbers behind them.

        Raises:
            ValueError: for an observable that is not a single Pauli string, a
                missing budget, or an invalid ``gamma``, ``epsilon``,
                ``variance``, ``shot_tolerance``, ``max_shots``,
                ``classical_check``, ``classical_safety`` or
                ``classical_min_fidelity``.

        Example::

            from mpstab.evolutors.hqsmpo import HQSMPO

            result = HQSMPO(circuit, head_synthesis="extraction").recipe(
                "IIZII", max_bond_dimension=16
            )
            print(result.verdict, result.cut, result.optimal_cuts)
            print(result.summary())
        """
        return run_recipe(
            self,
            observable,
            max_bond_dimension=self._bond(max_bond_dimension),
            gamma=gamma,
            epsilon=epsilon,
            variance=variance,
            n_cuts=n_cuts,
            shot_tolerance=shot_tolerance,
            max_shots=max_shots,
            classical_check=classical_check,
            classical_safety=classical_safety,
            classical_min_fidelity=classical_min_fidelity,
            tail_bias=tail_bias,
            checkpoint=checkpoint,
            classical_safety_both=classical_safety_both,
            noise=noise,
            damping=damping,
            readout=readout,
            mitigation=mitigation,
            replicas=replicas,
            diagonalize=diagonalize,
            initial_cut_check=initial_cut_check,
            initial_cuts=initial_cuts,
            initial_cut_discarded_weight=initial_cut_discarded_weight,
            initial_cut_experimental=initial_cut_experimental,
        )

    def telescopic_scan(
        self,
        observable: str,
        max_bond_dimension: Union[int, None] = -1,
        checkpoint: Union[int, None] = None,
    ) -> TelescopicScan:
        """
        The classical split of ``observable`` at every cut, with a telescopic
        estimate of its error, from one forward and one backward sweep.

        The head of each cut is evolved at ``max_bond_dimension`` and its tail
        folded at the same cap, on the rotations in the light cone of the
        observable, as :meth:`split_scan` does; at every step that truncates,
        the same step taken exactly gives a jump of the value. The exact value
        minus the split at cut ``k`` is, to first order, the sum of the head
        jumps up to ``k`` and of the tail jumps from ``k`` on (an identity
        when either side is exact). Their absolute sum estimates the error of
        each classical split; the tail jumps alone estimate the bias of a
        truncated tail paired with an exact head, as in a hybrid run.

        See :mod:`mpstab.evolutors.telescopic`.

        Args:
            observable: a single Pauli string (qubit-0-leftmost).
            max_bond_dimension: the cap of head and tail; ``-1`` means
                ``self.max_bond_dimension``.
            checkpoint: keep one head MPS every ``checkpoint`` positions and
                recompute the rest, trading a second head evolution for
                memory; ``None`` (default) keeps them all.

        Returns:
            A :class:`~mpstab.evolutors.telescopic.TelescopicScan`.
        """
        validate_pauli_string(observable, self.nqubits)
        return telescopic_scan(
            self, observable, self._bond(max_bond_dimension), checkpoint=checkpoint
        )

    def build_post_head_mpo(
        self,
        observable: str,
        cut_index: int,
        max_bond_dimension: int = -1,
        residual: Union[Circuit, None] = None,
    ):
        """
        The observable with everything after the head folded in, as an MPO.

        Heisenberg picture: the Clifford part, the tail rotations ``[cut_index:]``
        and, optionally, a Clifford residual are moved into the observable, so
        that ``<O> = sign * <head| operator |head>``. The steps are:

        1. backpropagate ``observable`` through the Clifford part with the
           stabilizers engine,
           ``O -> sign * O'``, still a single Pauli string;
        2. if ``residual`` ``R`` is given, conjugate ``O'`` and every tail
           generator through it. Each one stays a Pauli string, and a
           generator's sign goes into its angle. This gives exactly
           ``R^dag T^dag O' T R`` without ever building ``R`` as an operator;
        3. turn ``O'`` into an MPO and conjugate it by the tail rotations,
           innermost first, truncating each step to ``max_bond_dimension``.

        Without ``residual`` the MPO pairs with the exact head state. With it,
        the MPO pairs with :attr:`ResynthesizedHead.circuit` run alone, so the
        device skips the residual's gates.

        Callers:

        - ``expectation_at_cut(method="simulation")`` and :meth:`tail_truncation`
          use it as the classical reference;
        - the ``"pauli"`` route passes no ``residual``. It samples Pauli strings
          from the MPO and folds each sampled string through ``R`` afterwards
          (:func:`~mpstab.qpu.measurement.pauli_expansion.fold_pool_through_residual`),
          which is cheaper and unaffected by truncation;
        - the ``"shadows"`` route passes ``residual`` under
          ``tail_handling="fold"``, because its estimator contracts the whole
          MPO, so ``R`` has to be inside it. The price is usually more Pauli
          weight, and therefore a higher shadow variance.

        Args:
            observable: a Pauli string (qubit-0-leftmost).
            cut_index: the split point; only rotations ``[cut_index:]`` are
                folded.
            max_bond_dimension: bond cap for each conjugation. ``-1`` means
                ``self.max_bond_dimension``, ``None`` means untruncated.
            residual: the Clifford residual ``R`` to fold in, typically
                :attr:`ResynthesizedHead.residual_circuit`. ``None`` leaves it
                out.

        Returns:
            ``(operator, sign)``: the folded MPO and the +-1 sign picked up by
            the Clifford backpropagation and, if given, the residual fold.
        """
        validate_pauli_string(observable, self.nqubits)
        max_bond_dimension = self._bond(max_bond_dimension)

        backpropagated, sign = self.stab_engine.backpropagate(
            observable=observable, clifford_circuit=self.clifford_circuit
        )
        tail = self._dressed_rotations()[cut_index:]
        if self.light_cone:  # the rotations this string cannot see fold to nothing
            tail = [
                self._dressed_rotations()[index]
                for index in self._light_cone([backpropagated])
                if index >= cut_index
            ]
        if residual is not None:
            # R^dag O R and R^dag G R for every tail generator G, in one pass
            # of the stabilizers engine; a generator's sign moves into its angle.
            images = self.stab_engine.backpropagate_many(
                [backpropagated] + [generator for generator, _ in tail], residual
            )
            (backpropagated, residual_sign), tail_images = images[0], images[1:]
            sign = sign * residual_sign
            tail = [
                (generator, image_sign * angle)
                for (generator, image_sign), (_, angle) in zip(tail_images, tail)
            ]

        operator = self.tn_engine.conjugate_operator_many(
            self.tn_engine.pauli_mpo(backpropagated),
            reversed(tail),  # outermost rotation folded last
            max_bond_dimension,
        )
        return operator, sign

    def _bond(self, max_bond_dimension):
        """Resolve the ``-1`` "same as the instance" bond cap."""
        if max_bond_dimension == -1:
            return self.max_bond_dimension
        return max_bond_dimension

    def _head_state_mps(self, head: List[Tuple[str, float]]):
        """The MPS after applying the head's dressed rotations."""
        state_mps = self.initial_mps()
        self._apply_rotations(state_mps, head, "building head MPS")
        return state_mps

    def _simulate_at_cut(
        self, terms: dict, constant: float, cut_index: int, max_bond_dimension
    ) -> ExpectationResult:
        """
        ``expectation_at_cut(method="simulation")``: the classical split, with
        the head applied to the state MPS and the tail folded into each term.

        The head MPS is built once and shared by every term. ``truncation_l2``
        estimates the tail truncation only, with the same norm-ratio proxy as the
        ``"shadows"`` route; the head truncation is reported separately as
        ``state_fidelity``, the head MPS's squared norm, and is not part of
        ``total_error``.
        """
        state_mps = self._head_state_mps(self._dressed_rotations()[:cut_index])

        value = constant
        truncation_l2 = 0.0
        for pauli, coefficient in terms.items():
            operator, sign = self.build_post_head_mpo(
                pauli, cut_index, max_bond_dimension
            )
            value += (
                coefficient
                * sign
                * np.real(
                    self.tn_engine.expval(state_circuit=state_mps, operator=operator)
                )
            )
            # Measured whatever the bond cap: the SVD cutoff truncates too.
            truncation_l2 += fold_truncation_l2(
                coefficient,
                self.tn_engine.operator_site_arrays(operator),
                self.nqubits,
            )

        return ExpectationResult(
            value=float(np.real(value)),
            stderr=0.0,
            truncation_l1=None,
            truncation_l2=float(truncation_l2),
            n_settings=0,
            n_shots=0,
            state_fidelity=float(np.real(self.tn_engine.squared_norm(state_mps))),
        )

    def tail_truncation(
        self,
        observable: str,
        cut_index: int,
        reference_max_bond: Union[int, None] = None,
        exact: bool = True,
        residual: Union[Circuit, None] = None,
        with_expval: bool = False,
        max_bond_dimension: Union[int, None] = -1,
    ) -> TailTruncation:
        """
        Quantify how closely the truncated tail fold approximates the exact one.

        By default only operators are compared: the tail fold truncated to
        ``max_bond_dimension`` against a reference fold truncated to
        ``reference_max_bond``, with no head state built. The truncation is
        strongly observable-dependent, because the tail is folded onto the
        target observable: the same circuit, cut and bond cap can be lossless
        for one observable (e.g. one outside the tail's backward light cone,
        which stays a single Pauli string) and heavily truncated for another.
        Re-assess it for every observable, or every Hamiltonian term.

        Args:
            observable: a Pauli string (qubit-0-leftmost).
            cut_index: the split point.
            reference_max_bond: bond cap for the reference fold when
                ``exact=True``; ``None`` means untruncated.
            exact: build the reference fold and report
                ``relative_frobenius_error``. When ``False``, report only the
                reference-free ``fidelity_estimate``.
            residual: forwarded to :meth:`build_post_head_mpo` for both folds, to
                assess the fold ``tail_handling="fold"`` actually measures.
            with_expval: also build the exact head state and report
                ``expval_abs_error``. Needs ``exact=True``.
            max_bond_dimension: bond cap for the fold under test. ``-1`` means
                ``self.max_bond_dimension``, ``None`` means untruncated.

        Returns:
            A :class:`TailTruncation`. ``fidelity_estimate`` is always set,
            ``relative_frobenius_error`` only with ``exact=True``, and
            ``expval_abs_error`` only with ``with_expval=True``; the others are
            ``None``.

        Raises:
            ValueError: for ``with_expval`` without ``exact``.
            NotImplementedError: for ``with_expval`` with ``residual``: the
                ``expval_abs_error`` of a folded tail needs the device head
                state ``R^dag |head>``, which is not built here.
        """
        validate_pauli_string(observable, self.nqubits)
        if with_expval and not exact:
            raise ValueError("tail_truncation(with_expval=True) needs exact=True.")
        if with_expval and residual is not None:
            raise NotImplementedError(
                "tail_truncation(residual=...) does not support with_expval=True."
            )

        operator_approx, sign = self.build_post_head_mpo(
            observable, cut_index, max_bond_dimension, residual=residual
        )
        approx_sites = self.tn_engine.operator_site_arrays(operator_approx)
        fidelity_estimate = fold_fidelity(approx_sites, self.nqubits)
        if not exact:
            return TailTruncation(fidelity_estimate, None, None)

        operator_exact, _ = self.build_post_head_mpo(
            observable, cut_index, reference_max_bond, residual=residual
        )
        exact_sites = self.tn_engine.operator_site_arrays(operator_exact)
        exact_norm = operator_norm(exact_sites)
        difference_norm = operator_distance(approx_sites, exact_sites)
        relative_frobenius_error = (
            difference_norm / exact_norm if exact_norm != 0 else 0.0
        )
        if not with_expval:
            return TailTruncation(fidelity_estimate, relative_frobenius_error, None)

        state_mps = self._head_state_mps(self._dressed_rotations()[:cut_index])

        def expval(operator):
            return (
                np.real(
                    self.tn_engine.expval(state_circuit=state_mps, operator=operator)
                )
                * sign
            )

        return TailTruncation(
            fidelity_estimate=fidelity_estimate,
            relative_frobenius_error=relative_frobenius_error,
            expval_abs_error=abs(expval(operator_approx) - expval(operator_exact)),
        )

    def resynthesize_head(
        self,
        cut_index: int,
        synthesis: Union[str, HeadSynthesis, Sequence, None] = None,
        observable: Union[Observable, None] = None,
        appended_rotations: Sequence = (),
    ) -> ResynthesizedHead:
        """
        Resynthesise the head rotations ``[0:cut_index)`` into a runnable circuit
        plus a pure-Clifford residual.

        The circuit runs on ``|0...0>`` and opens by preparing
        ``initial_state``: the synthesis receives that state as one-qubit
        rotations ahead of the dressed ones
        (:func:`~mpstab.qpu.synthesis.utils.product_state_rotations`), so it
        uses what it knows of ``|0...0>`` only where that is still true.

        If rustiq is asked for but not installed, this warns and falls back to
        :class:`~mpstab.qpu.synthesis.cnot_ladder.CnotLadderSynthesis`.

        Cached on the head's dressed rotations and the synthesis (see
        :func:`_resynthesize`), so repeated calls at the same cut, e.g. from
        :meth:`expectation_at_cut` for several observables or methods,
        resynthesise once, while new parameters give new rotations and hence a
        fresh resynthesis. Only an immutable description of the head is
        cached: every call returns a fresh ``circuit`` and ``residual_circuit``,
        so modifying them, or a plan circuit sharing their gates, never reaches
        a later call.

        Args:
            cut_index: the split point.
            synthesis: a :class:`~mpstab.qpu.synthesis.abstract.HeadSynthesis`,
                the name of one, or a list of them, of which the cheapest head
                is kept (default: the instance's
                ``head_synthesis``).
            observable: keep only the head rotations inside the light cone of
                this observable (:meth:`relevant_rotations`). The head is then
                valid for this observable only. ``None`` keeps them all.
            appended_rotations: Pauli rotations ``(pauli, angle)``, each
                ``exp(-i angle P / 2)`` in the dressed frame, to run right after
                the head rotations, synthesised together with them. The
                original-circuit heads of ``original_prefix`` are not tried
                then, since they cannot take the extra rotations.

        Raises:
            ValueError: on an unknown synthesis name.
        """
        synthesis = self.head_synthesis if synthesis is None else synthesis
        appended = tuple(
            (str(pauli), float(angle)) for pauli, angle in appended_rotations
        )
        if isinstance(synthesis, (list, tuple)):
            if not synthesis:
                raise ValueError("An empty list of head syntheses.")
            heads = [
                self._resynthesize_head(
                    cut_index, resolve_synthesis(s), observable, appended
                )
                for s in synthesis
            ]
            return min(heads, key=lambda pair: pair[1])[0]
        return self._resynthesize_head(
            cut_index, resolve_synthesis(synthesis), observable, appended
        )[0]

    def initial_cut_rotations(self) -> tuple:
        """
        The product state after the first :attr:`initial_cut` dressed
        rotations, as the one-qubit rotations that prepare it from
        ``|0...0>`` (:meth:`product_state_after`).

        Raises:
            ValueError: if the state is further than
                :attr:`initial_cut_discarded_weight` from a product state.
        """
        rotations, discarded = self.product_state_after(
            self._dressed_rotations()[: self.initial_cut]
        )
        if discarded > self.initial_cut_discarded_weight:
            raise ValueError(
                f"The state after initial_cut={self.initial_cut} rotations is not "
                f"a product state: {discarded:.3g} of its weight is outside the "
                "closest one, above initial_cut_discarded_weight="
                f"{self.initial_cut_discarded_weight:g}."
            )
        return rotations

    def product_state_after(self, rotations) -> tuple:
        """
        The closest product state to ``rotations`` applied to
        ``initial_state``: ``(one-qubit rotations that prepare it from
        |0...0>, discarded weight)``. The rotations are applied at bond
        dimension 1, and the weight the truncations discard is the state's
        distance from a product state
        (:func:`~mpstab.qpu.synthesis.utils.qubit_state_rotations`).
        """
        state = self.tn_engine.build_circuit_mps(
            n=self.nqubits,
            initial_state_circuit=self.initial_state,
            max_bond_dimension=1,
        )
        self.tn_engine.pauli_rots(state, list(rotations), 1)
        discarded = 1.0 - float(np.real(self.tn_engine.squared_norm(state)))
        sites, _ = self.tn_engine.site_arrays(state)
        states = {}
        for qubit, site in enumerate(sites):
            vector = np.asarray(site).reshape(-1)
            states[qubit] = vector / np.linalg.norm(vector)
        return qubit_state_rotations(states, self.nqubits), max(discarded, 0.0)

    def _resynthesize_head(self, cut_index, synthesis, observable, appended=()):
        """:meth:`resynthesize_head` for one synthesis: the head and its cost."""
        dressed = self._dressed_rotations()
        values = [float(angle) for _, angle in dressed]
        start, initial = 0, product_state_rotations(self.initial_state)
        if self.initial_cut:
            if not 0 < self.initial_cut <= cut_index:
                raise ValueError(
                    f"The head of cut {cut_index} cannot start after "
                    f"initial_cut={self.initial_cut}: needs a cut >= initial_cut."
                )
            start, initial = self.initial_cut, self.initial_cut_rotations()
        indices = range(start, cut_index)
        keep = None
        if observable is not None:
            relevant = self.relevant_rotations(observable)
            indices = keep = tuple(
                index for index in relevant if start <= index < cut_index
            )
        indices = tuple(indices)
        original = None
        if (
            self.original_prefix
            and not appended
            and not self.initial_cut
            and cut_index > 0
            and synthesis.optimize
            and getattr(synthesis, "connectivity", None) is None
        ):
            original = self._original_structure(cut_index, values)
            if original is None:
                warnings.warn(
                    "original_prefix is skipped: the circuit has a gate with no "
                    "gate-list form (e.g. GPI2), so only "
                    f"the {synthesis.name} head is tried.",
                    stacklevel=3,
                )
        cached = _resynthesize(
            tuple(dressed[index][0] for index in indices),
            indices,
            values,
            self.nqubits,
            cut_index,
            synthesis,
            original,
            keep,
            initial,
            appended,
        )
        head = _evaluate(cached.head, values)
        n_two_qubit_gates = cached.n_two_qubit_gates
        if getattr(synthesis, "consolidate", False):
            head = consolidate_blocks(head, getattr(synthesis, "seed", 0))
            n_two_qubit_gates = count_two_qubit_gates(head)
        resynthesized = ResynthesizedHead(
            circuit=head_to_qibo_circuit(head, self.nqubits),
            residual_circuit=head_to_qibo_circuit(cached.residual_gates, self.nqubits),
            residual_gates=cached.residual_gates,
            n_gates=len(head),
            n_two_qubit_gates=n_two_qubit_gates,
            cut_index=cut_index,
            method=cached.method,
            trials=cached.trials,
            appended_rotations=appended,
        )
        cost = head_cost(head, self.nqubits)
        return resynthesized, cost

    def _original_structure(self, cut_index: int, values):
        """
        The original circuit up to the cut as
        :func:`~mpstab.qpu.synthesis.hybrid.circuit_gates`, the angle of each
        magic gate written as the marker ``("angle", index, sign)`` of its
        dressed angle, so that it depends on the structure alone; ``None`` if
        it cannot be written so.
        """
        markers = []
        for index, (_, gate) in enumerate(self.magic_gates[:cut_index]):
            own = float(gate.parameters[0]) if gate.parameters else None
            if own is not None and np.isclose(own, values[index]):
                markers.append(("angle", index, 1))
            elif own is not None and np.isclose(own, -values[index]):
                markers.append(("angle", index, -1))
            else:
                markers.append(None)
        return circuit_gates(
            self.clifford_circuit.queue, self.magic_gates[:cut_index], markers
        )

    def expectation_at_cut(
        self,
        observable: Observable,
        cut_index: int,
        method: Union[str, MeasurementMethod] = "pauli",
        n_shots: Union[int, None] = None,
        epsilon: Union[float, None] = None,
        backend=None,
        max_bond_dimension: Union[int, None] = -1,
        seed: Union[int, None] = None,
        **method_options,
    ) -> ExpectationResult:
        """
        Resynthesise the head, build the measurement circuits, run them and
        recombine the results, in one call: :meth:`plan`, then
        :func:`~mpstab.qpu.execution.backend.run_plan` on ``backend``,
        then the method's ``estimate``. To run the circuits on a device and
        post-process later, call those three stages separately.

        This class is meant for hardware: use a measurement method, which runs
        the head exactly on a device (or simulator) and keeps only the tail
        classical. ``"simulation"`` instead contracts the
        head, as a truncated MPS, against the tail MPO, entirely classically. It
        is a reference for validating the hardware methods, or for comparing a
        device run against the classical split; it is not a measurement route,
        and at large scale it is exactly the computation the hardware methods
        exist to avoid.

        Args:
            observable: a Pauli string (qubit-0-leftmost) or a
                ``SymbolicHamiltonian``. A Hamiltonian folds one tail MPO per term
                but emits a single set of circuits, since the head does not depend
                on the observable, and pools Pauli strings shared between terms so
                each is measured once with the summed coefficient.
            cut_index: the split point.
            method: a :class:`~mpstab.qpu.measurement.abstract.MeasurementMethod`,
                e.g. ``ClassicalShadows(tail_handling="fold")``; or the name of
                one, ``"pauli"`` or ``"shadows"``, built with
                ``method_options``; or ``"simulation"``. ``"simulation"`` is
                classical, see above and
                :meth:`_simulate_at_cut`: it needs no resynthesis, backend or
                shots, and ignores ``seed``.
            n_shots: a fixed shot budget. Exactly one of this and ``epsilon``
                for the hardware methods; neither for ``"simulation"``.
            epsilon: a target standard error, which sizes the shot budget from the
                per-route variance predictor.
            backend: anything with ``execute_circuits(circuits, nshots)``.
                Defaults to
                :class:`~mpstab.qibo_tools.utilized_backends.statevector_exact_simulator.StatevectorExactSimulator`.
            max_bond_dimension: bond cap for every tail fold; ``-1`` means
                ``self.max_bond_dimension``. With ``"simulation"`` the head MPS
                is capped at ``self.max_bond_dimension``.
            seed: RNG seed for Pauli sampling and random shadow bases.
            method_options: options of a method given by name, e.g.
                ``n_string_samples`` for ``"pauli"`` or ``tail_handling`` for
                ``"shadows"``; see each method's class.

        Raises:
            ValueError: on an unknown ``method``, if neither or both of
                ``n_shots`` and ``epsilon`` are given for a hardware method, or
                if either is given with ``method="simulation"``.
            TypeError: on ``method_options`` the method does not take.
        """
        if method == "simulation":
            if n_shots is not None or epsilon is not None:
                raise ValueError(
                    "method='simulation' spends no shots; drop n_shots and epsilon."
                )
            if method_options:
                raise TypeError(
                    "method='simulation' takes no options; got "
                    f"{sorted(method_options)}."
                )
            constant, terms = pauli_terms(observable, self.nqubits)
            return self._simulate_at_cut(
                terms, constant, cut_index, self._bond(max_bond_dimension)
            )

        method = resolve_method(method, **method_options)
        plan = self.plan(
            observable,
            cut_index,
            method=method,
            n_shots=n_shots,
            epsilon=epsilon,
            max_bond_dimension=max_bond_dimension,
            seed=seed,
            out_folder=False,
        )
        frequencies = run_plan(plan, backend or StatevectorExactSimulator())
        return method.estimate(plan, frequencies, seed=seed)

    def plan(
        self,
        observable: Observable,
        cut_index: int,
        method: Union[str, MeasurementMethod] = "pauli",
        n_shots: Union[int, None] = None,
        epsilon: Union[float, None] = None,
        max_bond_dimension: Union[int, None] = -1,
        seed: Union[int, None] = None,
        out_folder=None,
        **method_options,
    ) -> MeasurementPlan:
        """
        Build the measurement circuits for ``observable`` at ``cut_index``,
        without running them, and save them as OpenQASM unless ``out_folder``
        is ``False``.

        This is the first of the three stages :meth:`expectation_at_cut` chains,
        exposed so the circuits can run anywhere, e.g. on a real device: run the
        saved circuits, then pass the counts and the returned plan to the
        method's ``estimate`` (or :func:`~mpstab.qpu.measurement.estimate`).

        Only the circuits and shots are saved, not the returned plan, which
        estimation needs. Building it
        again takes the same model, the same arguments and a fixed ``seed``.
        Even then the residual's gates can differ, so the saved circuits are
        the ones to run: never replace them with those of a rebuilt plan.

        Args:
            observable: as in :meth:`expectation_at_cut`.
            cut_index: as in :meth:`expectation_at_cut`.
            method: a :class:`~mpstab.qpu.measurement.abstract.MeasurementMethod`
                or the name of one, as in :meth:`expectation_at_cut` (but not
                ``"simulation"``).
            n_shots: as in :meth:`expectation_at_cut`.
            epsilon: as in :meth:`expectation_at_cut`.
            max_bond_dimension: as in :meth:`expectation_at_cut`.
            seed: as in :meth:`expectation_at_cut`.
            out_folder: where to save the circuits and shots, see
                :func:`~mpstab.qpu.execution.storage.save_circuits`.
                ``None`` (the default) saves them to a new folder
                ``planned_runs/plan_<method>_cut<cut_index>_<timestamp>``
                under the current directory and prints its path; ``False``
                saves nothing.
            method_options: as in :meth:`expectation_at_cut`.

        Returns:
            A :class:`~mpstab.qpu.measurement.abstract.MeasurementPlan`.

        Raises:
            ValueError: on an unknown ``method``, if neither or both of
                ``n_shots`` and ``epsilon`` are given, or if the circuits are
                saved (``out_folder`` is not ``False``) without a ``seed``.

        """
        if method == "simulation":
            raise ValueError(
                "method='simulation' builds no circuits; use expectation_at_cut."
            )
        method = resolve_method(method, **method_options)
        if (n_shots is None) == (epsilon is None):
            raise ValueError("Exactly one of n_shots or epsilon must be given.")
        if out_folder is not False and seed is None:
            raise ValueError(
                "plan() saves the circuits, so it needs a seed: the plan itself "
                "is not saved, and rebuilding it for estimate takes the same "
                "seed. Pass out_folder=False to build the plan without saving."
            )
        constant, terms = pauli_terms(observable, self.nqubits)
        resynthesis = self.resynthesize_head(
            cut_index,
            observable=observable if self.light_cone else None,
            appended_rotations=method.rotations_after_head(
                self, terms, cut_index, self._bond(max_bond_dimension)
            ),
        )

        plan = method.build_plan(
            self,
            terms=terms,
            constant=constant,
            cut_index=cut_index,
            resynthesis=resynthesis,
            max_bond_dimension=self._bond(max_bond_dimension),
            n_shots=n_shots,
            epsilon=epsilon,
            seed=seed,
        )
        if out_folder is None:
            # Local time with its UTC offset; microseconds, so plans built in
            # a loop do not collide.
            timestamp = datetime.now().astimezone().strftime("%Y%m%d-%H%M%S-%f%z")
            out_folder = f"planned_runs/plan_{method.name}_cut{cut_index}_{timestamp}"
            save_circuits(plan, out_folder)
            print(f"Circuits saved to {out_folder}")
        elif out_folder is not False:
            save_circuits(plan, out_folder)
        return plan


@dataclass(frozen=True)
class _CachedHead:
    """
    What :func:`_resynthesize` caches: a head and its residual as immutable
    gate tuples, from which every call builds its own circuits.
    """

    head: tuple
    residual_gates: tuple
    n_two_qubit_gates: int
    method: str
    trials: tuple


class _HeadCache:
    """
    The heads :meth:`HQSMPO.resynthesize_head` synthesised, by structure.

    A synthesis looks at the values of the angles only to tell whether some
    combinations of them are multiples of ``pi / 2``
    (:func:`~mpstab.qpu.synthesis.utils.quarter_turns`). It runs on symbolic
    angles (:class:`~mpstab.qpu.synthesis.utils.SymbolicAngle`) that record
    those decisions, and a head is reused for new angles whenever they answer
    every decision the same way: new parameters reuse the head, evaluated at
    the new angles, and a synthesis that spends a time budget spends it once.
    """

    def __init__(self, maxsize: int = 32):
        self.maxsize = maxsize
        self.cache_clear()

    def cache_clear(self):
        self._entries = OrderedDict()
        self.hits = self.misses = 0

    def cache_info(self):
        return _CacheInfo(self.hits, self.misses, len(self._entries))

    def __call__(self, key, values, compute):
        variants = self._entries.get(key, [])
        for decisions, head in variants:
            if decisions_hold(decisions, values):
                self.hits += 1
                self._entries.move_to_end(key)
                return head
        self.misses += 1
        with record_decisions() as decisions:
            head = compute()
        self._entries[key] = variants + [(frozenset(decisions), head)]
        self._entries.move_to_end(key)
        while len(self._entries) > self.maxsize:
            self._entries.popitem(last=False)
        return head


_CacheInfo = namedtuple("_CacheInfo", ["hits", "misses", "currsize"])
_HEADS = _HeadCache()


def _resynthesize(
    paulis: Tuple[str, ...],
    indices: Tuple[int, ...],
    values,
    nqubits: int,
    cut_index: int,
    synthesis: HeadSynthesis,
    original=None,
    keep=None,
    initial=(),
    appended=(),
) -> _CachedHead:
    """
    The synthesis behind :meth:`HQSMPO.resynthesize_head`, cached by structure
    (:class:`_HeadCache`): the dressed rotations ``paulis`` at the positions
    ``indices`` of the dressed angles ``values``, after the rotations
    ``initial`` that prepare the initial state from ``|0...0>`` and before the
    rotations ``appended``. The head's
    dressed angles are symbolic; the caller evaluates them at the current
    angles. The value is a :class:`_CachedHead`, which nobody outside
    :meth:`HQSMPO.resynthesize_head` sees: it builds the mutable objects it
    returns afresh from it.

    ``original``, the circuit from :meth:`HQSMPO._original_structure`, adds the
    heads that run a prefix of it to the candidates, its magic gates
    restricted to ``keep`` (the light cone) if given. A
    :class:`~mpstab.qpu.synthesis.search.SearchSynthesis` then spends its time
    budget improving the best head of all.
    """
    key = (
        paulis,
        indices,
        nqubits,
        cut_index,
        synthesis,
        original,
        keep,
        initial,
        appended,
    )
    return _HEADS(
        key,
        values,
        lambda: _synthesize_head(
            paulis,
            indices,
            values,
            nqubits,
            cut_index,
            synthesis,
            original,
            keep,
            initial,
            appended,
        ),
    )


_resynthesize.cache_clear = _HEADS.cache_clear
_resynthesize.cache_info = _HEADS.cache_info


def _synthesize_head(
    paulis,
    indices,
    values,
    nqubits,
    cut_index,
    synthesis,
    original,
    keep,
    initial,
    appended=(),
) -> _CachedHead:
    """One synthesis for :func:`_resynthesize`, on symbolic angles."""
    angles = [angle for _, angle in initial]
    angles += [_symbolic(index, values) for index in indices]
    angles += [angle for _, angle in appended]
    paulis = (
        tuple(pauli for pauli, _ in initial)
        + tuple(paulis)
        + tuple(pauli for pauli, _ in appended)
    )
    searching = isinstance(synthesis, SearchSynthesis)
    try:
        if searching:  # the search runs once, on the best start below
            head, residual_gates = (
                synthesis.initial(list(paulis), angles, nqubits) if paulis else ([], [])
            )
        else:
            head, residual_gates = synthesis.synthesize(list(paulis), angles, nqubits)
    except ImportError:
        if not isinstance(synthesis, RustiqSynthesis):
            raise
        warnings.warn(
            "rustiq is not installed; falling back to the CNOT-ladder "
            "resynthesis (no gate-count saving). Install it with "
            "pip install git+https://github.com/smartiel/rustiq.git for the "
            'optimized head, or use head_synthesis="extraction", which needs no '
            "extra dependency.",
            stacklevel=3,
        )
        synthesis = CnotLadderSynthesis()
        head, residual_gates = synthesis.synthesize(list(paulis), angles, nqubits)
    method = synthesis.name

    if original is not None:
        original = _with_symbols(original, values)
        points = 16 if searching else 8
        splits = {round(f * cut_index / points) for f in range(points)}
        hybrid = original_then_extraction(
            original,
            cut_index,
            nqubits,
            splits,
            keep,
            initial=[
                ("R" + pauli.strip("I"), [len(pauli) - len(pauli.lstrip("I"))], angle)
                for pauli, angle in initial
            ],
            state_aware=synthesis.state_aware,
            restarts=4 if searching else 0,
            beam_width=getattr(synthesis, "beam_width", 0),
        )
        if head_cost(hybrid[0], nqubits) < head_cost(head, nqubits):
            head, residual_gates = hybrid
            method = "original+" + method
    trials = (count_two_qubit_gates(head),)
    if searching and head:
        head, residual_gates, trials = synthesis.improve(head, residual_gates, nqubits)

    return _CachedHead(
        head=_frozen_gates(head),
        residual_gates=_frozen_gates(residual_gates),
        n_two_qubit_gates=count_two_qubit_gates(head),
        method=method,
        trials=trials,
    )


def _symbolic(index: int, values, sign: int = 1) -> SymbolicAngle:
    """``sign`` times dressed angle ``index``, as a symbolic angle."""
    return SymbolicAngle(sign * values[index], ((index, sign),))


def _with_symbols(circuit, values):
    """Replace the angle markers of :meth:`HQSMPO._original_structure`."""
    cliffords, magics = circuit

    def angle(entry):
        if len(entry) == 3 and isinstance(entry[2], tuple):
            _, index, sign = entry[2]
            return (*entry[:2], _symbolic(index, values, sign))
        return entry

    return cliffords, tuple(
        (breakpoint_index, tuple(angle(entry) for entry in gates))
        for breakpoint_index, gates in magics
    )


def _evaluate(head, values) -> list:
    """A cached head with its placeholder angles evaluated at ``values``."""
    return [
        (
            (entry[0], list(entry[1]), evaluate_angle(entry[2], values))
            if len(entry) == 3
            else (entry[0], list(entry[1]))
        )
        for entry in head
    ]


def _frozen_gates(gates_list) -> tuple:
    """A synthesised gate list as nested tuples, qubit lists included."""
    return tuple((entry[0], tuple(entry[1]), *entry[2:]) for entry in gates_list)
