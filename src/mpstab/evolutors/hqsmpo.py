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

import copy
import warnings
from bisect import bisect_left
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from typing import Callable, Dict, List, Mapping, Sequence, Tuple, Union

import numpy as np
from qibo import Circuit

from mpstab.evolutors.hsmpo import HSMPO
from mpstab.hamiltonians import Observable, pauli_terms
from mpstab.pauli import pauli_light_cone, validate_pauli_string
from mpstab.qibo_tools.utilized_backends.statevector_exact_simulator import (
    StatevectorExactSimulator,
)
from mpstab.qpu.execution import run_plan, save_circuits
from mpstab.qpu.measurement import (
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
from mpstab.qpu.synthesis import (
    CnotLadderSynthesis,
    HeadSynthesis,
    RustiqSynthesis,
    count_two_qubit_gates,
    head_to_qibo_circuit,
    resolve_synthesis,
)

__all__ = [
    "HQSMPO",
    "CutProfile",
    "ExpectationResult",
    "ResynthesizedHead",
    "SplitCandidate",
    "SplitProfile",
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
        frame: the Clifford frame of the rotations resynthesised, ``"full"``
            or ``"local"``. It sets the head's gates: the full frame's dressed
            rotations act on many qubits, the local frame's only where the
            circuit's own gates do.
    """

    circuit: object
    residual_circuit: object
    residual_gates: tuple
    n_gates: int
    n_two_qubit_gates: int
    cut_index: int
    method: str
    frame: str = "full"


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


@dataclass(frozen=True)
class SplitCandidate:
    """
    One head/tail cut, as evaluated by :meth:`HQSMPO.split_scan` and ranked by
    :meth:`HQSMPO.best_split`.

    Attributes:
        cut_index: rotations ``[0:cut_index)`` form the head, the rest the tail.
        result: the split's classical expectation value, the same
            :class:`ExpectationResult` as
            ``expectation_at_cut(observable, cut_index, method="simulation")``.
        coefficient_l1: ``sum |c_P|`` over the observable's non-identity Pauli
            terms, which scales the head truncation in :attr:`truncation_score`.
        frame: the Clifford frame of the split, ``"full"`` or ``"local"``.
            Head and tail are both in it, and ``cut_index`` counts its
            rotations; :meth:`HQSMPO.position_range` gives the place in the
            circuit, which compares cuts of different frames.
    """

    cut_index: int
    result: ExpectationResult
    coefficient_l1: float
    frame: str = "full"

    @property
    def truncation_score(self) -> float:
        """
        How much the split truncates, head and tail together, in the
        observable's units:
        ``truncation_l2 + coefficient_l1 * sqrt(1 - state_fidelity)``.

        It measures the weight the truncations discarded, not the error on the
        expectation value: discarded weight the observable cannot see, or
        errors that partly cancel, leave the value unchanged. A lower score
        therefore does not guarantee a lower error, and the score can be orders
        of magnitude above the true error.

        The tail term, ``truncation_l2``, sums over the Pauli terms ``|c_P|``
        times the L2 norm of the Pauli weight the tail fold discarded,
        ``sqrt(1 - ||O'||_F**2 / 2**n)``. The head term puts the head on the
        same footing: a head state at fidelity ``F`` with the exact one is at
        trace distance ``sqrt(1 - F)`` from it, so each term's expectation
        value moves by at most ``2 |c_P| sqrt(1 - F)``; the factor 2 is dropped
        to match the tail term, which is a scale rather than a bound too. The
        two add linearly, not in quadrature as in ``total_error``, because both
        are systematic biases that can add up, not independent noise.

        Neither term is a bound, and ``state_fidelity``, the head MPS's squared
        norm, is itself only an estimate of ``F``. Use the score to rank cuts,
        not as an error bar: it ranks them well when some cut keeps both sides
        nearly untruncated, and can rank them wrongly when every cut truncates.
        """
        head_loss = max(0.0, 1.0 - self.result.state_fidelity)
        return self.result.truncation_l2 + self.coefficient_l1 * float(
            np.sqrt(head_loss)
        )


@dataclass(frozen=True)
class CutProfile:
    """
    Upper bounds on the cost of one head/tail cut, computed without contracting
    anything. Returned, one per cut, inside the :class:`SplitProfile` of
    :meth:`HQSMPO.split_profile`.

    Every field comes from the dressed generators and angles alone: commutation
    checks and :meth:`~mpstab.engines.TensorNetworkEngine.bond_bound`. They are
    bounds, not the bond dimensions or norms a run reaches.

    Attributes:
        cut_index: rotations ``[0:cut_index)`` form the head, the rest the tail.
        head_bits: ``log2`` bound on the bond dimension of the head state, the
            largest over the spatial cuts: what the classical split's head MPS
            needs, and what a device run takes off the classical side.
        tail_bits: ``log2`` bound on the bond dimension of the tail MPO, the
            largest over the Pauli terms and the spatial cuts. Conjugating by a
            gate of operator Schmidt rank ``r`` multiplies an operator's rank by
            up to ``r**2``, so this is twice the state bound of each term's
            tail rotations.
        tail_l1: bound on ``sum |c_P|`` of the folded observable. A tail
            rotation by ``theta`` in a term's light cone splits each Pauli
            string into at most two, with coefficients ``cos(theta)`` and
            ``sin(theta)``, so it multiplies the term's ``l1`` norm by at most
            ``|cos(theta)| + |sin(theta)|`` (``sqrt(2)`` for a T gate, 1 for a
            Clifford rotation). The per-shot variance of Pauli sampling is at
            most ``tail_l1**2``.
        tail_weight: bound on the weight of the folded Pauli strings, the
            largest over the terms. The classical-shadow variance grows like
            ``3**weight``.
        frame: the Clifford frame of the cut, ``"full"`` or ``"local"``; head
            and tail are both in it, and ``cut_index`` counts its rotations.
    """

    cut_index: int
    head_bits: int
    tail_bits: int
    tail_l1: float
    tail_weight: int
    frame: str = "full"

    @property
    def classical_bits(self) -> int:
        """``max(head_bits, tail_bits)``: what the classical split at this cut
        needs, since the head MPS and the tail MPO must both fit the cap."""
        return max(self.head_bits, self.tail_bits)


@dataclass(frozen=True)
class SplitProfile:
    """
    The :class:`CutProfile` of every scanned cut, and what they say together.
    Returned by :meth:`HQSMPO.split_profile`.

    ``head_bits`` grows with the cut and ``tail_bits`` shrinks, so the
    classical split is cheapest near where the two cross. A device run pays no
    classical cost for the head: it only needs a cut whose tail fits the cap.

    A profile of both Clifford frames compares a device run against the best
    classical split in either frame, each split in one frame only.

    Attributes:
        cuts: one :class:`CutProfile` per cut and frame, sorted by frame
            (``"full"`` first), then ``cut_index``.
        cap_bits: ``log2`` of the bond cap the bounds are compared against, or
            ``None`` when uncapped.
    """

    cuts: Tuple[CutProfile, ...]
    cap_bits: Union[float, None]

    @property
    def best_classical(self) -> CutProfile:
        """The cut with the lowest :attr:`CutProfile.classical_bits`, over every
        frame profiled; ties go to the shorter head, then to the full frame."""
        return min(
            self.cuts,
            key=lambda point: (
                point.classical_bits,
                point.cut_index,
                _FRAMES.index(point.frame),
            ),
        )

    @property
    def classical_bits(self) -> int:
        """``min`` over the cuts of ``max(head_bits, tail_bits)``: a bound on
        the bond the best classical split needs. ``cut_index = K`` is an
        HSMPO, ``cut_index = 0`` the pure Heisenberg fold, so both count."""
        return self.best_classical.classical_bits

    @property
    def classically_exact(self) -> bool:
        """Whether some classical split stays within the cap at every cut, so
        no bond truncation happens (the SVD cutoff still can). ``True`` when
        uncapped."""
        return self.cap_bits is None or self.classical_bits <= self.cap_bits

    @property
    def hqsmpo_window(self) -> Tuple[CutProfile, ...]:
        """
        The cuts where a device run keeps the classical side within the cap
        although no classical split does, in any frame profiled:
        ``tail_bits <= cap_bits`` while :attr:`classical_bits` ``> cap_bits``.
        Empty when the circuit is :attr:`classically_exact`. A cut in the
        window still has to be weighed against its head's two-qubit gates on
        the device (:meth:`HQSMPO.resynthesize_head` in its frame) and its
        :attr:`CutProfile.tail_l1` or :attr:`CutProfile.tail_weight`.
        """
        if self.classically_exact:
            return ()
        return tuple(point for point in self.cuts if point.tail_bits <= self.cap_bits)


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
            with its default options: ``"rustiq"`` (default), ``"extraction"``
            or ``"cnot_ladder"``.
        light_cone: drop the rotations the observable cannot see, from the
            head the device runs and from the tail that is folded, see
            :meth:`relevant_rotations`. Exact, and off by default.
    """

    head_synthesis: Union[str, HeadSynthesis] = "rustiq"
    light_cone: bool = False

    def relevant_rotations(
        self, observable: Observable, frame: Union[str, None] = None
    ) -> Tuple[int, ...]:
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

        Args:
            observable: a Pauli string or a ``SymbolicHamiltonian``.
            frame: ``"full"`` or ``"local"``, the frame whose rotations the
                indices count, whichever :attr:`frame` the instance is in.
                ``None`` means :attr:`frame`.
        """
        view = self._in_frame(frame)
        if view is not self:
            return view.relevant_rotations(observable)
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

    def build_post_head_mpo(
        self,
        observable: str,
        cut_index: int,
        max_bond_dimension: int = -1,
        residual: Union[Circuit, None] = None,
        light_cone: Union[bool, None] = None,
        frame: Union[str, None] = None,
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
            light_cone: skip the tail rotations ``observable`` cannot see, see
                :meth:`relevant_rotations`. ``None`` means ``self.light_cone``.
            frame: the Clifford frame of the cut, ``"full"`` or ``"local"``,
                whichever :attr:`frame` the instance is in: ``cut_index``
                counts that frame's rotations, as in the
                :class:`SplitCandidate` of a scan with ``frame="auto"``.
                ``None`` means :attr:`frame`.

        Returns:
            ``(operator, sign)``: the folded MPO and the +-1 sign picked up by
            the Clifford backpropagation and, if given, the residual fold.
        """
        view = self._in_frame(frame)
        if view is not self:
            return view.build_post_head_mpo(
                observable, cut_index, max_bond_dimension, residual, light_cone
            )
        validate_pauli_string(observable, self.nqubits)
        max_bond_dimension = self._bond(max_bond_dimension)

        backpropagated, sign = self.stab_engine.backpropagate(
            observable=observable, clifford_circuit=self.clifford_circuit
        )
        tail = self._dressed_rotations()[cut_index:]
        if light_cone is None:
            light_cone = self.light_cone
        if light_cone:  # the rotations this string cannot see fold to nothing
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
        The single-cut case of :meth:`_simulate_at_cuts`.

        ``truncation_l2`` estimates the tail truncation only, with the same
        norm-ratio proxy as the ``"shadows"`` route; the head truncation is
        reported separately as ``state_fidelity``, the head MPS's squared norm,
        and is not part of ``total_error``.
        """
        results = self._simulate_at_cuts(
            terms, constant, [cut_index], max_bond_dimension
        )
        return results[cut_index]

    def _simulate_at_cuts(
        self,
        terms: dict,
        constant: float,
        cuts: List[int],
        max_bond_dimension,
        light_cone: Union[bool, None] = None,
    ) -> Dict[int, ExpectationResult]:
        """
        The classical split at several cuts, sharing the work between them:
        the engine behind :meth:`_simulate_at_cut` and :meth:`split_scan`.

        The head grows forwards (``head_{k+1} = R_k head_k``) and the tail
        backwards (``O_k = R_k^dag O_{k+1} R_k``), so one side has to wait for
        the other. Undoing a rotation instead is not an option: truncation is
        not invertible, so the result would differ from a fold built from
        scratch. The heads are the side stored, since they do not depend on
        the observable and serve every term:

        1. forward pass up to the last cut, storing the head MPS at each cut.
           The rotations update the MPS in place, so every stored head but the
           last is a copy (:meth:`~mpstab.engines.TensorNetworkEngine.copy_state`),
           and a single cut makes no copy at all. With ``light_cone`` the
           head skips the rotations no term can see
           (:meth:`relevant_rotations`), as a device head does: they cancel
           in the exact value, so skipping them only spares their
           truncation;
        2. per term, a backward pass from the last cut down to the first:
           start from :meth:`build_post_head_mpo` at the last cut, contract
           with the stored head at each cut, then fold the rotations between
           it and the previous cut. The fold order is the one
           :meth:`build_post_head_mpo` uses, last rotation first, and with
           ``light_cone`` the same rotations are skipped, so each cut gets
           the MPS and MPO of a call at that cut alone, up to rounding.

        Args:
            terms: ``{pauli_string: coefficient}``, as from
                :func:`~mpstab.hamiltonians.pauli_terms`.
            constant: the observable's identity offset.
            cuts: sorted, distinct split points in ``[0, K]``. Not checked:
                the caller validates them.
            max_bond_dimension: bond cap for every tail fold; ``None`` means
                untruncated. The head MPS is capped at
                ``self.max_bond_dimension``.
            light_cone: skip, per term, the tail rotations it cannot see, and
                from the head those no term can see. ``None`` means
                ``self.light_cone``.

        Returns:
            ``{cut_index: ExpectationResult}`` for every cut in ``cuts``.
        """
        if light_cone is None:
            light_cone = self.light_cone
        rotations = self._dressed_rotations()
        last = cuts[-1]
        head_cone = None
        if light_cone:
            backpropagated = self.stab_engine.backpropagate_many(
                terms, self.clifford_circuit
            )
            head_cone = set(self._light_cone([pauli for pauli, _ in backpropagated]))

        heads = {}
        state_mps = self.initial_mps()
        previous = 0
        for k in cuts:
            head = [
                rotations[index]
                for index in range(previous, k)
                if head_cone is None or index in head_cone
            ]
            self._apply_rotations(state_mps, head, "building head MPS")
            # The last cut takes the MPS itself; any other needs a copy, since
            # the rotations still to come update it in place.
            heads[k] = (
                state_mps if k == last else self.tn_engine.copy_state(state_mps)
            )
            previous = k

        values = dict.fromkeys(cuts, constant)
        truncation_l2 = dict.fromkeys(cuts, 0.0)
        for pauli, coefficient in terms.items():
            operator, sign = self.build_post_head_mpo(
                pauli, last, max_bond_dimension, light_cone=light_cone
            )
            cone = None
            if light_cone:
                backpropagated, _ = self.stab_engine.backpropagate(
                    observable=pauli, clifford_circuit=self.clifford_circuit
                )
                cone = set(self._light_cone([backpropagated]))
            for position in range(len(cuts) - 1, -1, -1):
                k = cuts[position]
                values[k] += (
                    coefficient
                    * sign
                    * np.real(
                        self.tn_engine.expval(state_circuit=heads[k], operator=operator)
                    )
                )
                # Measured whatever the bond cap: the SVD cutoff truncates too.
                truncation_l2[k] += fold_truncation_l2(
                    coefficient,
                    self.tn_engine.operator_site_arrays(operator),
                    self.nqubits,
                )
                if position > 0:
                    segment = [
                        rotations[index]
                        for index in range(k - 1, cuts[position - 1] - 1, -1)
                        if cone is None or index in cone
                    ]
                    if segment:
                        operator = self.tn_engine.conjugate_operator_many(
                            operator, segment, max_bond_dimension
                        )

        return {
            k: ExpectationResult(
                value=float(np.real(values[k])),
                stderr=0.0,
                truncation_l1=None,
                truncation_l2=float(truncation_l2[k]),
                n_settings=0,
                n_shots=0,
                state_fidelity=float(np.real(self.tn_engine.squared_norm(heads[k]))),
            )
            for k in cuts
        }

    def tail_truncation(
        self,
        observable: str,
        cut_index: int,
        reference_max_bond: Union[int, None] = None,
        exact: bool = True,
        residual: Union[Circuit, None] = None,
        with_expval: bool = False,
        max_bond_dimension: Union[int, None] = -1,
        frame: Union[str, None] = None,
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
            frame: the Clifford frame of the cut, ``"full"`` or ``"local"``,
                whichever :attr:`frame` the instance is in: ``cut_index``
                counts that frame's rotations, as in the
                :class:`SplitCandidate` of a scan with ``frame="auto"``.
                ``None`` means :attr:`frame`.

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
        view = self._in_frame(frame)
        if view is not self:
            return view.tail_truncation(
                observable,
                cut_index,
                reference_max_bond,
                exact,
                residual,
                with_expval,
                max_bond_dimension,
            )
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

    def split_scan(
        self,
        observable: Observable,
        cuts: Union[Sequence[int], Mapping[str, Sequence[int]], None] = None,
        max_bond_dimension: Union[int, None] = -1,
        light_cone: Union[bool, None] = None,
        frame: Union[str, None] = None,
    ) -> List[SplitCandidate]:
        """
        Evaluate the classical split at many cuts at once.

        At each cut this returns what
        ``expectation_at_cut(observable, cut, method="simulation")`` would (up
        to rounding), but shares the work: a forward pass applies the head
        rotations to the state MPS once, keeping a copy at each cut, and a
        backward pass per Pauli term folds the tail rotations into the
        observable segment by segment, contracting it with the stored head
        whenever it reaches a cut. That costs ``K`` head rotations and about
        ``T * K`` tail conjugations for ``T`` terms, instead of about
        ``T * K * C`` for ``C`` separate calls. One head MPS is held per cut,
        so ``cuts`` also bounds the memory.

        The scan runs in one Clifford frame, or in both with ``frame="auto"``.
        Each frame's scan is a classical split of its own, head and tail in
        that frame: the frames are never mixed within a split. Scanning both
        lets :meth:`best_split` find the best classical split whichever frame
        it needs, the fair baseline for a device run. The local frame has more
        rotations (``RZZ(-pi/2)`` for each CZ, CNOT, CY and SWAP), so its scan
        costs more.

        Classical only, like ``"simulation"``: meant for choosing a cut (see
        :meth:`best_split`), not as a measurement route.

        Args:
            observable: a Pauli string (qubit-0-leftmost) or a
                ``SymbolicHamiltonian``, as for :meth:`expectation_at_cut`.
            cuts: the split points to evaluate, each in ``[0, K]`` with ``K`` the
                number of dressed rotations of the frame; order and duplicates
                do not matter. Defaults to all ``K + 1``. A cut index counts
                one frame's rotations, so with ``frame="auto"`` give
                ``{frame: cuts}``, where a frame left out is not scanned, or
                ``None``. :meth:`cut_at` turns a place in the circuit into
                each frame's cut.
            max_bond_dimension: bond cap for every tail fold; ``-1`` means
                ``self.max_bond_dimension``. The head MPS is capped at
                ``self.max_bond_dimension``.
            light_cone: fold, per term, only the tail rotations it can see,
                and build the head from the rotations some term can see
                (:meth:`relevant_rotations`). Exact, and cheaper the more local
                the terms are. ``None`` (the default) follows
                ``self.light_cone``, so the candidates are scored with the same
                fold :meth:`expectation_at_cut` will use on this instance; under
                truncation the two settings can rank the cuts differently,
                since skipping rotations also skips their truncation.
            frame: ``"full"``, ``"local"`` or ``"auto"`` (both). ``None``
                follows ``clifford_frame``: ``"auto"`` scans both, otherwise
                the instance's frame.

        Returns:
            One :class:`SplitCandidate` per distinct cut and frame, sorted by
            frame (``"full"`` first), then ``cut_index``.

        Raises:
            ValueError: if ``cuts`` is empty or has a cut outside ``[0, K]``,
                if ``frame="auto"`` gets a plain sequence of cuts, or on an
                unknown frame.
            NotImplementedError: if the tensor-network engine cannot conjugate
                an operator, see the class docstring.
        """
        frame_cuts = self._frame_cuts(frame, cuts)
        max_bond_dimension = self._bond(max_bond_dimension)
        constant, terms = pauli_terms(observable, self.nqubits)
        coefficient_l1 = float(sum(abs(c) for c in terms.values()))

        candidates = []
        for name, frame_cut_list in frame_cuts.items():
            view = self._frame_view(name)
            cut_list = view._validated_cuts(frame_cut_list)
            results = view._simulate_at_cuts(
                terms, constant, cut_list, max_bond_dimension, light_cone=light_cone
            )
            candidates.extend(
                SplitCandidate(k, results[k], coefficient_l1, frame=name)
                for k in cut_list
            )
        return candidates

    def _frame_cuts(
        self,
        frame: Union[str, None],
        cuts: Union[Sequence[int], Mapping[str, Sequence[int]], None],
    ) -> Dict[str, Union[Sequence[int], None]]:
        """
        ``{frame: cuts}`` for :meth:`split_scan`, ``"full"`` first, from its
        ``frame`` and ``cuts`` arguments.

        Raises:
            ValueError: on an unknown frame, a plain sequence of cuts with
                ``"auto"``, a ``{frame: cuts}`` naming a frame outside
                ``frame``, or one naming none.
        """
        if frame is None:
            frame = "auto" if self.clifford_frame == "auto" else self.frame
        if frame not in ("full", "local", "auto"):
            raise ValueError(
                f"Unknown frame {frame!r}, expected 'full', 'local' or 'auto'."
            )
        frames = _FRAMES if frame == "auto" else (frame,)
        if cuts is None:
            return dict.fromkeys(frames)
        if isinstance(cuts, Mapping):
            unknown = set(cuts) - set(frames)
            if unknown:
                raise ValueError(
                    f"cuts names the frames {sorted(unknown)}, but the scan "
                    f"covers {list(frames)}."
                )
            if not cuts:
                raise ValueError("cuts names no frame.")
            return {name: cuts[name] for name in frames if name in cuts}
        if frame == "auto":
            raise ValueError(
                "A cut index counts the rotations of one frame: with "
                "frame='auto', pass cuts as {frame: cuts} or None."
            )
        return {frame: cuts}

    def _in_frame(self, frame: Union[str, None]) -> "HQSMPO":
        """
        This instance in the Clifford frame of one cut: ``self`` for ``None``
        or :attr:`frame`, :meth:`_frame_view` otherwise.

        Raises:
            ValueError: on anything but ``None``, ``"full"`` and ``"local"``;
                ``"auto"`` too, since one cut is in one frame.
        """
        if frame is None or frame == self.frame:
            return self
        if frame not in _FRAMES:
            raise ValueError(
                f"Unknown frame {frame!r} for one cut, expected 'full' or 'local'."
            )
        return self._frame_view(frame)

    def _frame_view(self, frame: str) -> "HQSMPO":
        """
        This instance in Clifford frame ``frame``, ``"full"`` or ``"local"``:
        ``self`` if it is already in it, otherwise a shallow copy holding that
        frame's partition, with the current settings and engines.

        The copy has no MPS of the whole circuit yet, so it builds one in its
        own frame only if asked. Its dressed rotations are computed once per
        partition of the circuit and kept here for the next copy.
        """
        if frame == self.frame:
            return self
        partition = self._frame_partition(frame)
        view = copy.copy(self)
        view.__dict__.pop("original_circuit_mps", None)
        view._stale_mps, view._state_replaced = True, False
        view.frame = view.clifford_frame = frame
        view.magic_gates = partition.magic_gates
        view.clifford_circuit = partition.clifford_circuit
        view._local = None
        cache = self.__dict__.setdefault("_frame_dressed", {})
        cached_partition, dressed = cache.get(frame, (None, None))
        if cached_partition is not partition:
            dressed = tuple(view._dress(view.magic_gates, view.clifford_circuit))
            cache[frame] = (partition, dressed)
        view._dressed = dressed
        return view

    def reference_scan(
        self,
        observable: Observable,
        cuts: Union[Sequence[int], Mapping[str, Sequence[int]], None] = None,
        max_bond_dimension: Union[int, None] = -1,
        light_cone: Union[bool, None] = None,
        bond_factor: int = 2,
        svd_cutoff: float = 1e-12,
        frame: Union[str, None] = None,
    ) -> List[SplitCandidate]:
        """
        :meth:`split_scan` with a looser truncation, as the reference
        :meth:`best_split` ranks the cuts against.

        Head and tail bond caps are multiplied by ``bond_factor``, and the
        tensor-network engine's SVD cutoff is lowered to ``svd_cutoff`` (when
        it has one, as :class:`~mpstab.engines.QuimbEngine` does). Both matter:
        the cutoff also truncates, and over a long fold its discarded weight
        adds up to errors a larger bond alone does not remove. The instance is
        left unchanged.

        Args:
            observable: forwarded to :meth:`split_scan`.
            cuts: forwarded to :meth:`split_scan`.
            max_bond_dimension: the tail cap of the scan being referenced
                (``-1`` means ``self.max_bond_dimension``), before scaling.
            light_cone: forwarded to :meth:`split_scan`.
            bond_factor: how much larger the reference's bond caps are. An
                uncapped (``None``) bond stays uncapped.
            svd_cutoff: the reference engine's SVD cutoff.
            frame: forwarded to :meth:`split_scan`.

        Returns:
            One :class:`SplitCandidate` per distinct cut, as from
            :meth:`split_scan`.

        Raises:
            ValueError: if ``bond_factor < 1``, or from :meth:`split_scan`.
            NotImplementedError: from :meth:`split_scan`.
        """
        if bond_factor < 1:
            raise ValueError("bond_factor must be at least 1.")

        def scaled(bond):
            return None if bond is None else int(bond_factor * bond)

        tail_bond = scaled(self._bond(max_bond_dimension))
        # A shallow copy shares the dressed rotations; only the head bond and
        # the engine change. Its cached MPS was built for the original
        # settings, so it is dropped rather than left stale.
        view = copy.copy(self)
        view.max_bond_dimension = scaled(self.max_bond_dimension)
        view.original_circuit_mps = None
        if hasattr(self.tn_engine, "svd_cutoff"):
            view.tn_engine = copy.copy(self.tn_engine)
            view.tn_engine.svd_cutoff = svd_cutoff
        return view.split_scan(
            observable, cuts, tail_bond, light_cone=light_cone, frame=frame
        )

    def best_split(
        self,
        observable: Union[Observable, None] = None,
        cuts: Union[Sequence[int], None] = None,
        key: Union[Callable[[SplitCandidate], float], None] = None,
        scan: Union[List[SplitCandidate], None] = None,
        max_bond_dimension: Union[int, None] = -1,
        light_cone: Union[bool, None] = None,
        reference: Union[bool, List[SplitCandidate]] = False,
        frame: Union[str, None] = None,
    ) -> SplitCandidate:
        """
        The cut minimising ``key`` over :meth:`split_scan`.

        With ``reference``, the key is ``|value - reference value|``, cut by
        cut: how far each cut moves when the truncation is loosened
        (:meth:`reference_scan`). It is the more reliable choice: on 84
        10-qubit brickwork, kicked-Ising and Trotter cases checked against the
        exact state vector, it always picked a cut within 7.4x of the lowest
        error, where :attr:`SplitCandidate.truncation_score` was off by up to
        ~2000x. It costs a second scan, at twice the bond.

        Without ``reference``, the default key is
        :attr:`SplitCandidate.truncation_score`, which needs no second scan.
        Both rank the cuts of the classical split, where the head is a
        truncated MPS. On hardware the head runs exactly, so a device run is
        better ranked by a custom ``key``, e.g. trading ``result.truncation_l2``
        against ``resynthesize_head(cut_index).n_two_qubit_gates``. To maximise
        a quantity, negate it.

        With ``frame="auto"`` (or ``clifford_frame="auto"``) the scan covers
        both Clifford frames, each split in one frame only, and the best is
        taken over both: the best classical split whichever frame suits the
        circuit. Its :attr:`SplitCandidate.frame` says which.

        Args:
            observable: forwarded to :meth:`split_scan`; not needed with
                ``scan`` (and a ``reference`` list).
            cuts: forwarded to :meth:`split_scan`.
            key: maps a :class:`SplitCandidate` to the value to minimise. Defaults
                to :attr:`SplitCandidate.truncation_score`.
            scan: a :meth:`split_scan` result to reuse; ``observable``,
                ``cuts``, ``max_bond_dimension`` and ``light_cone`` are then
                ignored.
            max_bond_dimension: forwarded to :meth:`split_scan`.
            light_cone: forwarded to :meth:`split_scan`.
            reference: ``True`` to rank against :meth:`reference_scan` with its
                defaults, or a reference scan to reuse (e.g. one from
                :meth:`reference_scan` with other settings), which must cover
                every cut and frame of the scan.
            frame: forwarded to :meth:`split_scan`, and to
                :meth:`reference_scan` with ``reference=True``.

        Returns:
            The best :class:`SplitCandidate`; ties go to the shorter head, then
            to the full frame.

        Raises:
            ValueError: if neither ``observable`` nor ``scan`` is given, if
                ``scan`` is empty, if both ``key`` and ``reference`` are given,
                or if ``reference`` misses a cut of the scan.
            NotImplementedError: from :meth:`split_scan`.
        """
        if key is not None and reference is not False:
            raise ValueError("best_split takes a key or a reference, not both.")
        if scan is None:
            if observable is None:
                raise ValueError("best_split needs an observable or a scan.")
            scan = self.split_scan(
                observable,
                cuts,
                max_bond_dimension,
                light_cone=light_cone,
                frame=frame,
            )
        if not scan:
            raise ValueError("best_split got an empty scan.")
        if reference is True:
            if observable is None:
                raise ValueError("reference=True needs the observable.")
            scanned = {}
            for point in scan:
                scanned.setdefault(point.frame, []).append(point.cut_index)
            reference = self.reference_scan(
                observable,
                scanned,
                max_bond_dimension,
                light_cone=light_cone,
                frame="auto" if len(scanned) > 1 else next(iter(scanned)),
            )
        if reference is not False:
            reference_values = {
                (point.frame, point.cut_index): point.result.value
                for point in reference
            }
            missing = {(point.frame, point.cut_index) for point in scan} - set(
                reference_values
            )
            if missing:
                raise ValueError(
                    f"reference misses the (frame, cut) pairs {sorted(missing)} "
                    "of the scan."
                )
            key = lambda point: abs(  # noqa: E731
                point.result.value - reference_values[(point.frame, point.cut_index)]
            )
        if key is None:
            key = lambda point: point.truncation_score  # noqa: E731
        return min(
            scan,
            key=lambda point: (
                key(point),
                point.cut_index,
                _FRAMES.index(point.frame),
            ),
        )

    def _validated_cuts(self, cuts: Union[Sequence[int], None]) -> List[int]:
        """``cuts`` sorted and deduplicated, all ``K + 1`` if ``None``.

        Raises:
            ValueError: if ``cuts`` is empty or has a cut outside ``[0, K]``.
        """
        n_rotations = len(self._dressed_rotations())
        cut_list = sorted(
            set(range(n_rotations + 1) if cuts is None else (int(c) for c in cuts))
        )
        if not cut_list:
            raise ValueError("cuts is empty.")
        if not 0 <= cut_list[0] <= cut_list[-1] <= n_rotations:
            raise ValueError(f"cuts must lie in [0, {n_rotations}].")
        return cut_list

    def cut_positions(self, frame: Union[str, None] = None) -> Tuple[int, ...]:
        """
        The position in the circuit of each dressed rotation of ``frame``.

        A position counts the gates of the circuit HSMPO simulates: the
        Clifford part with the magic gates put back where they were, so for a
        plain circuit it is the gate's index in it. The local frame turns each
        CZ, CNOT, CY and SWAP into ``RZZ(-pi/2)`` rotations, which take that
        gate's position. A cut is thus a place in the circuit, the same in
        every frame, while ``cut_index`` counts rotations and differs between
        frames: :meth:`cut_at` and :meth:`position_range` go between the two.

        Args:
            frame: ``"full"`` or ``"local"``; ``None`` means :attr:`frame`,
                the frame of :meth:`split_scan` and the other cut methods.

        Returns:
            One non-decreasing position per rotation, in ``[0, L)`` for a
            circuit of ``L`` gates.

        Raises:
            ValueError: on a frame other than ``"full"`` and ``"local"``.
        """
        partition = self._frame_partition(self.frame if frame is None else frame)
        return partition.rotation_positions

    def cut_at(self, position: int, frame: Union[str, None] = None) -> int:
        """
        The ``cut_index`` of ``frame`` that puts the first ``position`` gates of
        the circuit in the head: the number of rotations before it.

        Cuts at the same ``position`` split the circuit in the same place in
        every frame, so they compare the frames on the same head. Rotations
        sharing a position, such as the three of a SWAP in the local frame,
        are never cut apart.

        Args:
            position: the number of circuit gates in the head, in ``[0, L]``
                (see :meth:`cut_positions`).
            frame: ``"full"`` or ``"local"``; ``None`` means :attr:`frame`.

        Raises:
            ValueError: if ``position`` is outside ``[0, L]``, or on an unknown
                frame.
        """
        partition = self._frame_partition(self.frame if frame is None else frame)
        if not 0 <= position <= partition.n_positions:
            raise ValueError(
                f"position must lie in [0, {partition.n_positions}], got {position}."
            )
        return bisect_left(partition.rotation_positions, position)

    def position_range(
        self, cut_index: int, frame: Union[str, None] = None
    ) -> Tuple[int, int]:
        """
        The positions ``(first, last)`` at which :meth:`cut_at` gives
        ``cut_index``: every place in the circuit this cut of ``frame`` can
        stand for, since the Clifford gates between two rotations go to
        whichever side. Two cuts of different frames split the circuit in the
        same place when their ranges overlap.

        Args:
            cut_index: the split point in ``frame``, in ``[0, K]``.
            frame: ``"full"`` or ``"local"``; ``None`` means :attr:`frame`.

        Raises:
            ValueError: if ``cut_index`` is outside ``[0, K]``, or no position
                gives it (it would split rotations sharing a position), or on
                an unknown frame.
        """
        partition = self._frame_partition(self.frame if frame is None else frame)
        positions = partition.rotation_positions
        if not 0 <= cut_index <= len(positions):
            raise ValueError(f"cut_index must lie in [0, {len(positions)}].")
        first = positions[cut_index - 1] + 1 if cut_index > 0 else 0
        last = (
            positions[cut_index]
            if cut_index < len(positions)
            else partition.n_positions
        )
        if first > last:
            raise ValueError(
                f"cut_index {cut_index} splits rotations at the same position "
                f"{last}; no place in the circuit gives it."
            )
        return first, last

    def split_profile(
        self,
        observable: Observable,
        cuts: Union[Sequence[int], Mapping[str, Sequence[int]], None] = None,
        max_bond_dimension: Union[int, None] = -1,
        light_cone: Union[bool, None] = None,
        frame: Union[str, None] = None,
    ) -> SplitProfile:
        """
        Bound the cost of every head/tail cut without contracting anything.

        A cheap companion to :meth:`split_scan`: per cut, a bound on the bond
        the head MPS and the tail MPO need, on the ``l1`` norm and the Pauli
        weight of the folded observable. Together they say where the classical
        split is cheapest and where only a device run of the head keeps the
        classical side within ``max_bond_dimension``
        (:attr:`SplitProfile.hqsmpo_window`).

        The tail bounds always use each term's light cone, whatever
        ``light_cone`` says: a rotation outside it leaves the exact folded
        observable unchanged, so leaving it out keeps the bound valid and
        tightens it. The head is a state, and a rotation outside the light cone
        does change it, so the head bound counts it unless ``light_cone`` drops
        it from the head as well.

        Each cut costs one :meth:`~mpstab.engines.TensorNetworkEngine.bond_bound`
        for the head and one per term for the tail, each linear in the number
        of rotations: a scan of all ``K + 1`` cuts is quadratic in ``K``. Pass
        ``cuts`` to thin it out.

        With ``frame="auto"`` each Clifford frame is profiled on its own, as
        :meth:`split_scan` scans it, and :attr:`SplitProfile.classical_bits`
        is the best over both.

        Args:
            observable: a Pauli string (qubit-0-leftmost) or a
                ``SymbolicHamiltonian``, as for :meth:`split_scan`.
            cuts: the split points to bound, each in ``[0, K]``; order and
                duplicates do not matter. Defaults to all ``K + 1``. With
                ``frame="auto"``, ``{frame: cuts}`` or ``None``, as for
                :meth:`split_scan`.
            max_bond_dimension: the bond cap the bounds are compared against;
                ``-1`` means ``self.max_bond_dimension``, ``None`` uncapped.
            light_cone: drop the rotations no term can see from the head too
                (:meth:`relevant_rotations`), as the head of a device run and
                of :meth:`split_scan` does with ``light_cone``: pass the
                ``light_cone`` of the run the bounds are for. ``None`` follows
                ``self.light_cone``.
            frame: ``"full"``, ``"local"`` or ``"auto"`` (both), as for
                :meth:`split_scan`; ``None`` follows ``clifford_frame``.

        Returns:
            A :class:`SplitProfile` with one :class:`CutProfile` per distinct
            cut and frame, sorted by frame (``"full"`` first), then
            ``cut_index``.

        Raises:
            ValueError: if ``cuts`` is empty or has a cut outside ``[0, K]``,
                or as :meth:`split_scan` on ``frame`` and ``cuts``.
        """
        if light_cone is None:
            light_cone = self.light_cone
        cap = self._bond(max_bond_dimension)
        _, terms = pauli_terms(observable, self.nqubits)
        profiles = []
        for name, frame_cuts in self._frame_cuts(frame, cuts).items():
            profiles.extend(
                self._frame_view(name)._cut_profiles(terms, frame_cuts, light_cone)
            )
        cap_bits = None if cap is None else float(np.log2(cap))
        return SplitProfile(cuts=tuple(profiles), cap_bits=cap_bits)

    def _cut_profiles(
        self, terms: dict, cuts: Union[Sequence[int], None], light_cone: bool
    ) -> List[CutProfile]:
        """:meth:`split_profile` in :attr:`frame`, one :class:`CutProfile` per
        cut, sorted by ``cut_index``."""
        cut_list = self._validated_cuts(cuts)
        rotations = self._dressed_rotations()
        supports = [
            frozenset(q for q, letter in enumerate(generator) if letter not in "Ii")
            for generator, _ in rotations
        ]
        growth = [
            abs(np.cos(float(angle))) + abs(np.sin(float(angle)))
            for _, angle in rotations
        ]

        term_data = []
        for pauli, coefficient in terms.items():
            backpropagated, _ = self.stab_engine.backpropagate(
                observable=pauli, clifford_circuit=self.clifford_circuit
            )
            cone = sorted(self._light_cone([backpropagated]))
            support = frozenset(
                q for q, letter in enumerate(backpropagated) if letter not in "Ii"
            )
            term_data.append((abs(coefficient), support, cone))

        if light_cone:
            head_pool = sorted(set().union(*(cone for _, _, cone in term_data)))
        else:
            head_pool = list(range(len(rotations)))

        def bits(indices) -> int:
            chain = [rotations[index] for index in indices]
            return self.tn_engine.bond_bound(chain)[0] if chain else 0

        profiles = []
        for k in cut_list:
            tail_bits, tail_l1, tail_weight = 0, 0.0, 0
            for coefficient, support, cone in term_data:
                tail = [index for index in cone if index >= k]
                tail_bits = max(tail_bits, 2 * bits(tail))
                tail_l1 += coefficient * float(np.prod([growth[i] for i in tail]))
                # Backwards from the observable, a rotation can only spread the
                # strings if its support overlaps theirs.
                reach = set(support)
                for index in reversed(tail):
                    if reach & supports[index]:
                        reach |= supports[index]
                tail_weight = max(tail_weight, len(reach))
            profiles.append(
                CutProfile(
                    cut_index=k,
                    head_bits=bits(index for index in head_pool if index < k),
                    tail_bits=tail_bits,
                    tail_l1=tail_l1,
                    tail_weight=tail_weight,
                    frame=self.frame,
                )
            )
        return profiles

    def resynthesize_head(
        self,
        cut_index: int,
        synthesis: Union[str, HeadSynthesis, None] = None,
        observable: Union[Observable, None] = None,
        frame: Union[str, None] = None,
    ) -> ResynthesizedHead:
        """
        Resynthesise the head rotations ``[0:cut_index)`` into a runnable circuit
        plus a pure-Clifford residual.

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
            synthesis: a :class:`~mpstab.qpu.synthesis.abstract.HeadSynthesis`
                or the name of one (default: the instance's
                ``head_synthesis``).
            observable: keep only the head rotations inside the light cone of
                this observable (:meth:`relevant_rotations`). The head is then
                valid for this observable only. ``None`` keeps them all.
            frame: the Clifford frame of the cut, ``"full"`` or ``"local"``,
                whichever :attr:`frame` the instance is in: ``cut_index``
                counts that frame's rotations, as in the
                :class:`SplitCandidate` of a scan with ``frame="auto"``.
                ``None`` means :attr:`frame`.

        Raises:
            ValueError: on an unknown synthesis name.
        """
        view = self._in_frame(frame)
        if view is not self:
            return view.resynthesize_head(cut_index, synthesis, observable)
        synthesis = resolve_synthesis(
            self.head_synthesis if synthesis is None else synthesis
        )
        # float() so the key hashes by value whatever the backend returns as an
        # angle (a framework tensor would hash by identity, or not at all).
        dressed = self._dressed_rotations()[:cut_index]
        if observable is not None:
            relevant = self.relevant_rotations(observable)
            dressed = [dressed[index] for index in relevant if index < cut_index]
        rotations = tuple((generator, float(angle)) for generator, angle in dressed)
        cached = _resynthesize(rotations, self.nqubits, cut_index, synthesis)
        return ResynthesizedHead(
            circuit=head_to_qibo_circuit(cached.head, self.nqubits),
            residual_circuit=head_to_qibo_circuit(cached.residual_gates, self.nqubits),
            residual_gates=cached.residual_gates,
            n_gates=len(cached.head),
            n_two_qubit_gates=cached.n_two_qubit_gates,
            cut_index=cut_index,
            method=cached.method,
            frame=self.frame,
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
        frame: Union[str, None] = None,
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
            frame: the Clifford frame of the cut, ``"full"`` or ``"local"``,
                whichever :attr:`frame` the instance is in: ``cut_index``
                counts that frame's rotations, as in the
                :class:`SplitCandidate` of a scan with ``frame="auto"``.
                ``None`` means :attr:`frame`.

        Raises:
            ValueError: on an unknown ``method``, if neither or both of
                ``n_shots`` and ``epsilon`` are given for a hardware method, or
                if either is given with ``method="simulation"``.
            TypeError: on ``method_options`` the method does not take.
        """
        view = self._in_frame(frame)
        if view is not self:
            return view.expectation_at_cut(
                observable,
                cut_index,
                method,
                n_shots,
                epsilon,
                backend,
                max_bond_dimension,
                seed,
                **method_options,
            )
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
        frame: Union[str, None] = None,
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
            frame: the Clifford frame of the cut, ``"full"`` or ``"local"``,
                whichever :attr:`frame` the instance is in: ``cut_index``
                counts that frame's rotations, as in the
                :class:`SplitCandidate` of a scan with ``frame="auto"``.
                ``None`` means :attr:`frame`.

        Returns:
            A :class:`~mpstab.qpu.measurement.abstract.MeasurementPlan`.

        Raises:
            ValueError: on an unknown ``method``, if neither or both of
                ``n_shots`` and ``epsilon`` are given, or if the circuits are
                saved (``out_folder`` is not ``False``) without a ``seed``.

        """
        view = self._in_frame(frame)
        if view is not self:
            return view.plan(
                observable,
                cut_index,
                method,
                n_shots,
                epsilon,
                max_bond_dimension,
                seed,
                out_folder,
                **method_options,
            )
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
            cut_index, observable=observable if self.light_cone else None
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


#: The Clifford frames a split can run in, in the order scans report them.
_FRAMES = ("full", "local")


@lru_cache(maxsize=32)
def _resynthesize(
    rotations: Tuple[Tuple[str, float], ...],
    nqubits: int,
    cut_index: int,
    synthesis: HeadSynthesis,
) -> _CachedHead:
    """
    The synthesis behind :meth:`HQSMPO.resynthesize_head`, cached on its
    arguments.

    The key holds the head's dressed rotations and the (hashable) synthesis
    rather than the evolutor, so a repeated call with the same rotations does
    not synthesise again, and changing the circuit's parameters changes the
    angles, hence the key: the cache never serves a stale head and needs no
    invalidation. The value is a :class:`_CachedHead`, which nobody outside
    :meth:`HQSMPO.resynthesize_head` sees: it builds the mutable objects it
    returns afresh from it.
    """
    paulis = [pauli for pauli, _ in rotations]
    angles = [angle for _, angle in rotations]
    try:
        head, residual_gates = synthesis.synthesize(paulis, angles, nqubits)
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
        head, residual_gates = synthesis.synthesize(paulis, angles, nqubits)

    return _CachedHead(
        head=_frozen_gates(head),
        residual_gates=_frozen_gates(residual_gates),
        n_two_qubit_gates=count_two_qubit_gates(head),
        method=synthesis.name,
    )


def _frozen_gates(gates_list) -> tuple:
    """A synthesised gate list as nested tuples, qubit lists included."""
    return tuple((entry[0], tuple(entry[1]), *entry[2:]) for entry in gates_list)
