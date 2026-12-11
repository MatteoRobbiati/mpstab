"""
The ``"pauli"`` method: measure the sampled Pauli strings of the tail-folded
observable, grouped into qubit-wise-commuting settings.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from mpstab.qpu.measurement.abstract import (
    ExpectationResult,
    MeasurementMethod,
    MeasurementPlan,
    basis_measurement,
    weighted_mean_and_variance,
)
from mpstab.qpu.measurement.pauli_expansion import (
    fold_pool_through_residual,
    fold_truncation_l2,
    pool_pauli_terms,
    sample_pauli_strings,
    truncation_error_estimate,
)

#: ``"I"`` as a byte, in the byte arrays :func:`group_qwc` compares.
_IDENTITY = ord("I")


@dataclass(frozen=True)
class QWCGroup:
    """One measurement setting: a merged basis string and its Pauli members."""

    setting: str
    members: tuple


def group_qwc(strings, weights=None) -> tuple:
    """
    Group Pauli strings into qubit-wise-commuting sets, largest coefficient first.

    Only qubit-wise commutation is exploited, not the more general "fully
    commuting" partition, because the latter needs an entangling Clifford basis
    change that would add two-qubit gates to the very head circuit this scheme
    exists to keep cheap. Minimising the number of QWC groups is NP-hard, so this
    greedy count is an upper bound on the true number of settings.

    Args:
        strings: Pauli strings to group.
        weights: optional per-string sort key, e.g. ``|c_P|``.

    Returns:
        A tuple of :class:`QWCGroup`, with leftover ``I`` in each merged setting
        resolved to ``Z``.
    """
    strings = list(strings)
    if not strings:
        return ()
    order = (
        range(len(strings))
        if weights is None
        else sorted(range(len(strings)), key=lambda i: -abs(weights[i]))
    )

    # Greedy first fit: each string joins the first setting it qubit-wise
    # commutes with (they agree wherever neither is I), filling in that
    # setting's I's, else opens a new one. Every open setting is tested at
    # once, on byte arrays.
    letters = np.frombuffer("".join(strings).encode("ascii"), dtype=np.uint8)
    letters = letters.reshape(len(strings), -1)
    settings = np.empty_like(letters)  # at most one setting per string
    members: list = []
    for i in order:
        row = letters[i]
        support = row != _IDENTITY
        open_settings = settings[: len(members), support]
        fits = np.all(
            (open_settings == _IDENTITY) | (open_settings == row[support]), axis=1
        )
        group = int(np.argmax(fits)) if members else 0
        if members and fits[group]:
            settings[group, support] = row[support]
            members[group].append(strings[i])
        else:
            settings[len(members)] = row
            members.append([strings[i]])

    return tuple(
        QWCGroup(
            setting=settings[g].tobytes().decode("ascii").replace("I", "Z"),
            members=tuple(group_members),
        )
        for g, group_members in enumerate(members)
    )


@dataclass(frozen=True)
class PauliMeasurementPlan:
    """QWC groups plus the Pauli coefficients they were built from."""

    groups: tuple
    coefficients: dict

    @property
    def group_variances(self) -> tuple:
        """
        Per-group a-priori variance, ``sum_{P in group} |c_P|**2``.

        Each member's single-shot parity variance is bounded by 1, saturated when
        ``<P> = 0``, and covariance between members of a group is neglected.
        Needs no sampling and no state, which is what lets shot allocation and
        shot budgeting be decided up front.
        """
        return tuple(
            float(sum(abs(self.coefficients[m]) ** 2 for m in group.members))
            for group in self.groups
        )

    def shots_for_precision(self, epsilon: float) -> float:
        """
        Total shots predicted for standard error ``epsilon`` under
        variance-proportional (Neyman-optimal) allocation across groups,
        ``(sum_G sqrt(V_G))**2 / epsilon**2``.

        By Cauchy-Schwarz ``sqrt(V_G) <= sum_{P in G} |c_P|``, so this is never
        above the ungrouped ``||c||_1**2 / epsilon**2``: the difference is what
        grouping saves.
        """
        return float(sum(np.sqrt(v) for v in self.group_variances)) ** 2 / epsilon**2


def build_measurement_plan(coefficients: dict) -> PauliMeasurementPlan:
    """QWC-group a ``{pauli_string: c_P}`` map into a :class:`PauliMeasurementPlan`."""
    strings = list(coefficients)
    weights = [abs(coefficients[s]) for s in strings]
    return PauliMeasurementPlan(
        groups=group_qwc(strings, weights=weights), coefficients=dict(coefficients)
    )


def allocate_shots_by_variance(plan: PauliMeasurementPlan, n_shots: int) -> tuple:
    """
    Split ``n_shots`` across groups proportionally to ``sqrt(V_G)``, respecting
    ``n_shots`` exactly.

    This is the Neyman-optimal allocation, and matches the variance model
    :meth:`PauliMeasurementPlan.shots_for_precision` sizes the total against.
    Every group needs at least one shot to be measured at all, so one shot is
    reserved for each group first; the remainder is allocated by weight and
    rounded with the largest-remainder method, so the returned shot counts
    always sum to exactly ``n_shots`` (rounding a raw fractional allocation
    per group, as a naive ``round()`` would, can drift the total away from
    ``n_shots`` in either direction).

    Raises:
        ValueError: if ``n_shots`` is smaller than the number of groups, since
            every group needs at least one shot.
    """
    n_groups = len(plan.groups)
    if n_shots < n_groups:
        raise ValueError(
            f"n_shots={n_shots} is smaller than the number of measurement "
            f"settings ({n_groups}); every setting needs at least one shot. "
            "Raise n_shots, or the epsilon target that sizes it."
        )

    weights = np.sqrt(np.asarray(plan.group_variances))
    if weights.sum() == 0:
        weights = np.ones(n_groups)

    remaining = n_shots - n_groups
    raw = remaining * weights / weights.sum()
    base = np.floor(raw).astype(int)
    leftover = remaining - int(base.sum())
    if leftover > 0:
        # Largest-remainder method: give the leftover shots, one each, to the
        # groups whose floor() discarded the largest fraction.
        remainder = raw - base
        for index in np.argsort(-remainder)[:leftover]:
            base[index] += 1

    return tuple(int(x) + 1 for x in base)  # +1: the one shot reserved above


@dataclass(frozen=True)
class PauliSampling(MeasurementMethod):
    """
    The ``"pauli"`` method: sample Pauli strings from each term's tail MPO,
    pool them, fold the Clifford residual into them, and measure them grouped
    into qubit-wise-commuting settings.

    Args:
        n_string_samples: Pauli strings sampled per Hamiltonian term.
    """

    n_string_samples: int = 200

    name: ClassVar[str] = "pauli"

    def build_plan(
        self,
        model,
        terms,
        constant,
        cut_index,
        resynthesis,
        max_bond_dimension,
        n_shots,
        epsilon,
        seed,
    ) -> MeasurementPlan:
        """
        Sample each term's tail MPO, pool the strings, fold the residual, group.

        Two truncations are reported, of different origin. ``truncation_l1`` /
        ``truncation_l2`` count the Pauli strings of each folded MPO that
        ``n_string_samples`` left out. ``bond_truncation_l2`` is the bias of
        truncating the fold (bond cap or SVD cutoff), estimated from each
        folded MPO's norm (see
        :func:`~mpstab.qpu.measurement.pauli_expansion.fold_fidelity`) as in the
        ``"shadows"`` method: the string truncation is measured against the
        already truncated MPO, so it cannot see it. ``antihermitian_l2`` is the
        size of the anti-Hermitian part that truncation leaves in the pooled
        coefficients, projected out by :func:`_real_coefficients`.
        """
        grouping, pooled, diagnostics, bond_truncation_l2 = self._grouping(
            model,
            self._fold(model, terms, cut_index, max_bond_dimension),
            resynthesis,
            max_bond_dimension,
            seed,
        )
        truncation_l1, truncation_l2, retained_weight = _aggregate_truncation(
            diagnostics
        )
        if epsilon is not None:
            n_shots = int(np.ceil(grouping.shots_for_precision(epsilon)))

        return MeasurementPlan(
            method=self.name,
            circuits=tuple(
                resynthesis.circuit + basis_measurement(group.setting, model.nqubits)
                for group in grouping.groups
            ),
            shots=allocate_shots_by_variance(grouping, n_shots),
            recombination=(grouping.groups, grouping.coefficients),
            constant=constant,
            truncation_l1=truncation_l1,
            truncation_l2=truncation_l2,
            retained_weight=retained_weight,
            bond_truncation_l2=float(bond_truncation_l2),
            antihermitian_l2=_antihermitian_norm(pooled),
        )

    def tail_variance(
        self,
        model,
        terms,
        cut_index,
        resynthesis,
        max_bond_dimension,
        seed,
        max_truncation_l2=None,
        max_string_samples=None,
    ) -> tuple:
        """
        The single-shot variance this method pays at ``cut_index``, without
        building circuits: ``(sum_G sqrt(V_G))**2`` over the
        qubit-wise-commuting groups :meth:`build_plan` would measure, the same
        strings, residual fold and grouping for the same ``seed``.

        Args:
            max_truncation_l2: if given, sample four times as many strings
                until the ones left out weigh at most this,
                ``sqrt(sum_{P not sampled} c_P**2) <= max_truncation_l2``,
                starting from ``n_string_samples``. The tails are folded once
                for all the attempts.
            max_string_samples: the most strings to sample per term when
                ``max_truncation_l2`` asks for more; ``n_string_samples`` by
                default.

        Returns:
            ``(variance, truncation_l2, n_string_samples)``: the variance, the
            weight of the strings left out (``truncation_l2`` of the plan, a
            bias the variance does not see), and the samples per term that
            gave them: build the plan with
            ``PauliSampling(n_string_samples=...)`` to measure as priced.
        """
        grouping, truncation_l2, samples = self.tail_grouping(
            model,
            terms,
            cut_index,
            resynthesis,
            max_bond_dimension,
            seed,
            max_truncation_l2,
            max_string_samples,
        )
        return grouping.shots_for_precision(1.0), truncation_l2, samples

    def tail_grouping(
        self,
        model,
        terms,
        cut_index,
        resynthesis,
        max_bond_dimension,
        seed,
        max_truncation_l2=None,
        max_string_samples=None,
    ) -> tuple:
        """
        The groups :meth:`tail_variance` prices, as ``(grouping,
        truncation_l2, n_string_samples)``: ``grouping`` is the
        :class:`PauliMeasurementPlan` of the strings measured on the device,
        after the residual fold.
        """
        folded = self._fold(model, terms, cut_index, max_bond_dimension)
        samples = self.n_string_samples
        limit = samples if max_string_samples is None else max_string_samples
        while True:
            method = dataclasses.replace(self, n_string_samples=samples)
            grouping, _, diagnostics, _ = method._grouping(
                model, folded, resynthesis, max_bond_dimension, seed
            )
            _, truncation_l2, _ = _aggregate_truncation(diagnostics)
            if (
                max_truncation_l2 is None
                or truncation_l2 <= max_truncation_l2
                or 4 * samples > limit
            ):
                return grouping, truncation_l2, samples
            samples *= 4

    def _fold(self, model, terms, cut_index, max_bond_dimension) -> list:
        """Each term's tail MPO: ``[(coefficient, sign, site arrays)]``."""
        folded = []
        for pauli, coefficient in terms.items():
            operator, sign = model.build_post_head_mpo(
                pauli, cut_index, max_bond_dimension
            )
            folded.append(
                (coefficient, sign, model.tn_engine.operator_site_arrays(operator))
            )
        return folded

    def _grouping(self, model, folded, resynthesis, max_bond_dimension, seed) -> tuple:
        """
        Sample each folded term, pool the strings, fold the residual, and
        group them: ``(grouping, pooled, diagnostics, bond_truncation_l2)``.
        """
        rng = np.random.default_rng(seed)
        ensembles, diagnostics = [], []
        bond_truncation_l2 = 0.0
        for coefficient, sign, operator in folded:
            # Measured whatever the bond cap: the SVD cutoff truncates too.
            bond_truncation_l2 += fold_truncation_l2(
                coefficient, operator, model.nqubits
            )
            ensemble = sample_pauli_strings(
                operator,
                n_samples=self.n_string_samples,
                seed=int(rng.integers(0, 2**32 - 1)),
            )
            ensembles.append((coefficient * sign, ensemble))
            l1, l2 = truncation_error_estimate(ensemble)
            diagnostics.append((abs(coefficient), l1, l2, ensemble.retained_weight))

        pooled = pool_pauli_terms(ensembles)
        if not model.stab_engine.is_identity(resynthesis.residual_circuit):
            pooled = fold_pool_through_residual(
                pooled, resynthesis.residual_circuit, model.stab_engine
            )
        # A fold that lost weight beyond rounding, by bond cap or SVD cutoff,
        # is not Hermitian: project, do not raise.
        truncated = max_bond_dimension is not None or bond_truncation_l2 > 0.0
        grouping = build_measurement_plan(
            _real_coefficients(pooled, check=not truncated)
        )
        return grouping, pooled, diagnostics, bond_truncation_l2

    def estimate(self, plan, frequencies, seed=None) -> ExpectationResult:
        """:func:`estimate_groups`; ``seed`` is unused, nothing is random."""
        return estimate_groups(plan, frequencies)


def estimate_groups(plan, frequencies) -> ExpectationResult:
    """
    Sum each setting's mean of ``sum_P c_P parity_P(bitstring)``, with its
    standard error from the same per-bitstring values, which carry the
    members' full covariance: the estimate of a plan whose ``recombination``
    is ``(groups, coefficients)``.
    """
    groups, coefficients = plan.recombination
    value, variance, n_shots = plan.constant, 0.0, 0
    for group, freq in zip(groups, frequencies):
        supports = [
            (
                [q for q, label in enumerate(member) if label != "I"],
                coefficients[member],
            )
            for member in group.members
        ]
        values = [
            sum(
                c * (-1) ** sum(int(bitstring[q]) for q in support)
                for support, c in supports
            )
            for bitstring in freq
        ]
        counts = list(freq.values())
        mean, per_shot_variance = weighted_mean_and_variance(values, counts)
        shots = sum(counts)
        value += mean
        if shots > 1:
            variance += per_shot_variance / shots
        n_shots += shots
    return plan.result(value, np.sqrt(variance), n_shots, len(frequencies))


def _aggregate_truncation(diagnostics: list) -> tuple:
    """
    Combine per-term ``(|coeff|, l1, l2, retained_weight)`` truncation
    diagnostics.

    L1 adds by the triangle inequality, rigorous for any combination of terms;
    L2 adds in quadrature, assuming the terms' errors are independent;
    retained_weight is the ``|coeff|``-weighted average of each term's own
    :attr:`~mpstab.qpu.measurement.pauli_expansion.PauliEnsemble.retained_weight`
    -- a diagnostic for whether ``n_string_samples`` covered enough of the
    observable, not a rigorous combination of the per-term fractions.
    """
    if not diagnostics:
        return 0.0, 0.0, 1.0
    total_weight = sum(weight for weight, _, _, _ in diagnostics)
    l1 = sum(weight * term_l1 for weight, term_l1, _, _ in diagnostics)
    l2 = float(
        np.sqrt(sum((weight * term_l2) ** 2 for weight, _, term_l2, _ in diagnostics))
    )
    retained_weight = (
        sum(weight * retained for weight, _, _, retained in diagnostics) / total_weight
        if total_weight > 0
        else 1.0
    )
    return l1, l2, retained_weight


def _antihermitian_norm(pooled: dict) -> float:
    """
    ``sqrt(sum_P Im(c_P)**2)`` of a pooled ``{pauli: complex coefficient}`` map:
    the Frobenius norm, per ``2**(n/2)``, of the anti-Hermitian part of the
    operator the map describes. It is what :func:`_real_coefficients` drops
    when the tail was truncated, restricted to the sampled strings.
    """
    return float(np.sqrt(sum(np.imag(c) ** 2 for c in pooled.values())))


def _real_coefficients(pooled: dict, check: bool = True, tolerance: float = 1e-8):
    """
    The real parts of a pooled ``{pauli: complex coefficient}`` map.

    The tail-folded, Clifford-backpropagated observable is Hermitian, so with an
    exact fold every coefficient is real up to rounding, and with ``check`` a
    larger imaginary part raises: it points to a bug upstream (backpropagation,
    tableau folding, or a non-Hermitian input observable) that silently dropping
    it would hide.

    A truncated tail (bond cap or SVD cutoff) need not be Hermitian:
    Pauli-structured operators have degenerate singular values, so a
    compression can pick an arbitrary subspace of them.
    There, pass ``check=False``: the real part is exactly the projection
    ``(O + O^dag) / 2``, the closest Hermitian operator, and the size of what is
    dropped is :func:`_antihermitian_norm`.

    Raises:
        ValueError: with ``check``, if an imaginary part exceeds ``tolerance``
            relative to its coefficient's magnitude.
    """
    for pauli, coefficient in pooled.items():
        if check and abs(np.imag(coefficient)) > tolerance * max(abs(coefficient), 1.0):
            raise ValueError(
                f"Pooled coefficient for {pauli!r} is not real within tolerance "
                f"({coefficient!r}); the tail-folded observable should be "
                "Hermitian, so this points to a bug upstream rather than "
                "floating-point noise."
            )
    return {pauli: float(np.real(c)) for pauli, c in pooled.items()}
