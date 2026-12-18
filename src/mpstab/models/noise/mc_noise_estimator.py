"""Noisy expectation values as averages over sign patterns of the rotation chain.

Every set of faults maps to a sign pattern over the dressed rotations and the
observable terms (:mod:`mpstab.models.noise.compile`), so the noisy expectation value
of Pauli noise is a probability-weighted average of noiseless HSMPO
expectation values with some angles negated. A coherence ``(A, B)`` of a
non-Pauli channel flips the ket's and the bra's angles differently, and
contributes the transition amplitude ``<phi_B| B' O A' |phi_A>`` between the
two patterns with the complex weight ``chi[A, B]``.

The sum over configurations is stratified by the number ``k`` of locations
that do something, each configuration weighted by the product of its entries:
the no-fault probability, a fault's probability or a coherence's complex
weight.

- ``k = 0`` and ``k = 1`` are summed exactly;
- ``k >= 2`` is sampled from its conditional distribution, with coherences
  drawn by ``|chi|`` and their phases carried as a weight, and its mean is
  multiplied by the total weight of that stratum.

For Pauli noise the weights are probabilities. Coherences make them a
quasi-probability, whose total exceeds 1 by about their summed ``|chi|``.

Before any of this, the circuit is restricted to the light cone of the
observable and the coherences
(:meth:`~mpstab.models.noise.CompiledNoise.restricted_to`): rotations that cannot
affect them are dropped, and so are faults that then do nothing. The locations
whose faults only flip the signs of observable terms are then integrated out
exactly (:meth:`~mpstab.models.noise.CompiledNoise.fold_observable_faults`),
and each ``k >= 2`` sample is compared with two models of its value built from
the ``k = 1`` values, whose sums over the stratum are known in closed form, so
that only the residual is sampled (control variates). Patterns are
deduplicated, then evaluated in lexicographic order, each one restarting from
the MPS checkpoint before its first rotation that differs from the previous
pattern; the bra of a transition branches off the ket's checkpoint at their
first difference.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from typing import NamedTuple

import numpy as np

from mpstab.hamiltonians import Observable, pauli_terms
from mpstab.models.noise.compile import CompiledNoise
from mpstab.pauli import POWERS_OF_I, multiply_codes, pauli_codes, pauli_labels
from mpstab.randomness import random_generator


@dataclass(frozen=True)
class MonteCarloNoiseSampling:
    """
    The Monte Carlo method of :meth:`~mpstab.HSMPO.noisy_expectation`: the
    noisy value as an average over realizations of the noise.

    Each realization, a set of faults, is a noiseless circuit whose
    expectation value HSMPO computes exactly, with no shots. Realizations with
    zero and one fault are summed exactly, those with two or more are sampled,
    and only these give the statistical error
    :attr:`NoisyExpectation.stderr`. A non-Pauli channel, such as amplitude
    damping, makes the weights a quasi-probability.

    Attributes:
        n_samples: realizations sampled with two or more faults. With ``0``
            they are dropped, which biases the mean by at most
            ``stratum_weights[2]`` times the sum of the absolute coefficients.
        seed: seed of the sampler.
        target_stderr: stop sampling once the standard error should reach this
            value, estimated on a first batch of :data:`PILOT_SAMPLES`, with
            ``n_samples`` as the most; ``None`` draws ``n_samples``.
        n_workers: processes evaluating the realizations in parallel. The
            result does not depend on it; each extra process costs about a
            second to start, so use it for large runs.
    """

    n_samples: int = 1000
    seed: int | None = None
    target_stderr: float | None = None
    n_workers: int = 1


@dataclass
class NoisyExpectation:
    """
    Full result of :func:`monte_carlo_expectation` and of
    :func:`~mpstab.models.noise.noise_mpo.noise_mpo_expectation`.

    Attributes:
        mean: the noisy expectation value.
        stderr: its standard error, from the sampled ``k >= 2`` stratum only:
            the lower strata are exact. Zero when nothing was sampled.
        n_patterns: distinct rotation sign patterns evaluated on the MPS as
            expectation values.
        fidelities: truncation fidelity of the MPS of each of those patterns,
            shape ``(n_patterns,)``; ``nan`` for an engine that does not expose
            a norm.
        stratum_weights: total weight of the configurations with ``k = 0``,
            ``k = 1`` and ``k >= 2`` locations doing something, counting only
            the faults and coherences that can affect the observable. For Pauli
            noise these are probabilities summing to 1; coherences count with
            ``|chi|``.
        n_samples: configurations sampled for the ``k >= 2`` stratum.
        n_transitions: transition amplitudes evaluated for coherences, exact
            and sampled.
        operator_bond: largest bond dimension of the MPOs of
            :class:`~mpstab.models.noise.noise_mpo.NoiseMPO`; ``0`` for the
            Monte Carlo estimate.
        operator_fidelity: product of the squared-norm fractions the
            truncations of those MPOs kept; ``nan`` for the Monte Carlo
            estimate.
        variance_reduction: variance of the ``k >= 2`` samples over that of
            their residuals after the control variates; ``1`` when nothing is
            sampled.
        truncation_error: estimate of the bias the truncation of the MPOs
            leaves in ``mean`` with
            :class:`~mpstab.models.noise.noise_mpo.NoiseMPO`, kept apart from
            the statistical ``stderr``: by default the sum of the absolute
            coefficients of the observable times ``sqrt(1 -
            operator_fidelity)``, which on circuits checked against the
            density matrix was never below the true error and typically ten
            times above it; with ``NoiseMPO(error_estimate="doubled_bond")``
            the change of ``mean`` when the bond cap is doubled. ``0`` with
            :class:`MonteCarloNoiseSampling`, whose truncation shows in
            ``fidelities``.
    """

    mean: float
    stderr: float
    n_patterns: int
    fidelities: np.ndarray
    stratum_weights: tuple[float, float, float]
    n_samples: int
    n_transitions: int = 0
    operator_bond: int = 0
    operator_fidelity: float = float("nan")
    variance_reduction: float = 1.0
    truncation_error: float = 0.0

    @property
    def total_error(self) -> float:
        """
        The error to compare against: ``stderr`` and ``truncation_error``
        in quadrature, ``sqrt(stderr**2 + truncation_error**2)``.
        """
        return float(np.hypot(self.stderr, self.truncation_error))


def monte_carlo_expectation(
    compiled: CompiledNoise,
    observable: Observable,
    n_samples: int = 1000,
    seed: int | None = None,
    target_stderr: float | None = None,
    n_workers: int = 1,
) -> NoisyExpectation:
    """
    Expectation value of ``observable`` on the noisy circuit, by
    :class:`MonteCarloNoiseSampling`.

    Args:
        compiled: the noisy circuit, from :func:`~mpstab.models.noise.compile_noise`.
        observable: a Pauli string or any other format
            :func:`~mpstab.hamiltonians.pauli_terms` accepts.
        n_samples: configurations to sample for the ``k >= 2`` stratum. With
            ``0`` that stratum is dropped, which biases the mean by at most
            ``stratum_weights[2]`` times the sum of the absolute coefficients.
        seed: seed of the sampler.
        target_stderr: stop sampling once the standard error should reach
            this value: the variance is estimated on a first batch of
            :data:`PILOT_SAMPLES` samples and only as many more are drawn as
            it needs, with ``n_samples`` as the most. ``None`` draws
            ``n_samples``.
        n_workers: processes evaluating the sign patterns of Pauli faults. The
            distinct patterns are split into contiguous blocks, so the result is
            identical for any value; each extra process costs a start-up of
            about a second, so it pays off only when there are many patterns or
            the MPS is large. Transition amplitudes are evaluated in this
            process. Workers start the way the tensor-network engine asks
            (:attr:`~mpstab.engines.TensorNetworkEngine.process_start_method`):
            ``"spawn"`` for a GPU engine, which needs the calling script's
            ``if __name__ == "__main__":`` guard.

    Returns:
        The :class:`NoisyExpectation`. ``stratum_weights`` count only the
        locations left after the light cone and the folding of the
        observable-only faults; the weights of the control variates are
        fitted on the samples, which biases the mean by ``O(1 / n_samples)``,
        far below the standard error.

    Example::

        from qibo import Circuit, gates
        from mpstab import HSMPO
        from mpstab.models.noise.compile import compile_noise
        from mpstab.models.noise.mc_noise_estimator import monte_carlo_expectation
        from mpstab.models.noise.events import PauliChannel

        circuit = Circuit(2)
        circuit.add(gates.RY(0, theta=0.4))
        circuit.add(gates.CNOT(0, 1))
        events = [
            PauliChannel(after_gate=g, qubits=(0, 1), probs={"XX": 0.02, "ZI": 0.01})
            for g in range(2)
        ]
        compiled = compile_noise(HSMPO(circuit), events)
        result = monte_carlo_expectation(
            compiled=compiled,
            observable="ZZ",
            n_samples=200,  # realizations with two or more faults
            seed=0,
        )
        print(f"{result.mean:.4f} +- {result.stderr:.4f}")
    """
    constant, terms = pauli_terms(observable, compiled.nqubits)
    dressed = compiled.dress_observables(terms)
    coefficients = np.array(list(terms.values()), dtype=float)
    compiled = compiled.restricted_to([pauli for pauli, _ in dressed])
    compiled, factors = compiled.fold_observable_faults([pauli for pauli, _ in dressed])
    coefficients = coefficients * factors
    observable_flips = compiled.observable_flips([pauli for pauli, _ in dressed])

    weights = _stratum_weights(compiled)
    stratum_weights = weights.stratum_weights

    n_rotations, n_terms = len(compiled.generators), len(terms)
    n_faults = len(compiled.fault_probs)
    n_coherences = len(compiled.coherence_weights)
    rng = random_generator(seed)
    sampling = n_samples > 0 and stratum_weights[2] > 0
    first_batch = n_samples if target_stderr is None else min(n_samples, PILOT_SAMPLES)
    if sampling:
        samples = _sample_two_or_more(
            compiled, observable_flips, weights.tail_weights, first_batch, rng
        )
    else:
        samples = _Samples.empty(n_rotations, n_terms)

    # One pass of the chains for the noiseless pattern, each single fault and
    # coherence, and the first samples.
    single_coherence_jobs = [
        (
            compiled.ket_flips[coherence_index],
            compiled.bra_flips[coherence_index],
            [compiled.coherence_ket[coherence_index]],
            [compiled.coherence_bra[coherence_index]],
        )
        for coherence_index in range(n_coherences)
    ]
    patterns, observable_patterns, sample_jobs = _sample_rows(samples)
    outcomes, transitions, fidelities = _evaluate_patterns_and_transitions(
        compiled,
        dressed,
        coefficients,
        constant,
        n_workers,
        np.vstack([np.zeros((1, n_rotations), bool), compiled.flips, patterns]),
        np.vstack(
            [np.zeros((1, n_terms), bool), observable_flips, observable_patterns]
        ),
        single_coherence_jobs + sample_jobs,
    )
    # outcomes: the noiseless pattern, one per single fault, then the samples.
    noiseless_value = outcomes[0]
    fault_values = outcomes[1 : 1 + n_faults]
    coherence_values = transitions[:n_coherences]
    sample_values = _sampled_values(
        samples, outcomes[1 + n_faults :], transitions[n_coherences:]
    )
    n_transitions = len(single_coherence_jobs) + len(sample_jobs)

    # The k = 0 and k = 1 strata, exactly.
    mean = stratum_weights[0] * noiseless_value
    mean += weights.single_fault_weights @ fault_values
    mean += float(np.real(weights.single_coherence_weights @ coherence_values))

    stderr, variance_reduction = 0.0, 1.0
    if sampling:
        control_variates = _ControlVariates(
            compiled,
            weights.no_fault_weights,
            noiseless_value,
            fault_values,
            coherence_values,
            stratum_weights[2],
        )
        estimate, variance = _stratum_mean_and_variance(
            samples, sample_values, control_variates
        )
        if target_stderr is not None and len(sample_values) > 1:
            # Draw what the pilot's variance says the target needs.
            n_samples_needed = int(
                np.ceil(stratum_weights[2] ** 2 * variance / target_stderr**2)
            )
            n_extra_samples = min(n_samples_needed, n_samples) - len(sample_values)
            if n_extra_samples > 0:
                extra_samples = _sample_two_or_more(
                    compiled,
                    observable_flips,
                    weights.tail_weights,
                    n_extra_samples,
                    rng,
                )
                patterns, observable_patterns, sample_jobs = _sample_rows(extra_samples)
                outcomes, transitions, extra_fidelities = (
                    _evaluate_patterns_and_transitions(
                        compiled,
                        dressed,
                        coefficients,
                        constant,
                        n_workers,
                        patterns,
                        observable_patterns,
                        sample_jobs,
                    )
                )
                samples = samples.extended(extra_samples)
                sample_values = np.concatenate(
                    [
                        sample_values,
                        _sampled_values(extra_samples, outcomes, transitions),
                    ]
                )
                fidelities = np.concatenate([fidelities, extra_fidelities])
                n_transitions += len(sample_jobs)
                estimate, variance = _stratum_mean_and_variance(
                    samples, sample_values, control_variates
                )
        mean += stratum_weights[2] * estimate
        stderr = stratum_weights[2] * np.sqrt(variance / len(sample_values))
        plain_variance = sample_values.var(ddof=1) if len(sample_values) > 1 else 0.0
        variance_reduction = plain_variance / variance if variance > 0 else float("inf")

    return NoisyExpectation(
        mean=float(np.real(mean)),
        stderr=float(stderr),
        n_patterns=len(fidelities),
        fidelities=fidelities,
        stratum_weights=stratum_weights,
        n_samples=len(sample_values) if sampling else 0,
        n_transitions=n_transitions,
        variance_reduction=float(variance_reduction),
    )


def _stratum_mean_and_variance(samples, sample_values, control_variates):
    """
    Mean and variance of one sample of the ``k >= 2`` stratum, corrected by
    the control variates once there are enough samples to fit them.
    """
    if len(sample_values) > 3:
        estimate, variance, _ = _control_variate_estimate(
            sample_values,
            control_variates.controls(samples),
            control_variates.expected_control_means,
        )
        return estimate, variance
    variance = sample_values.var(ddof=1) if len(sample_values) > 1 else 0.0
    return float(sample_values.mean()), float(variance)


class _StratumWeights(NamedTuple):
    """The weights of the strata of :class:`NoisyExpectation`, and their parts."""

    no_fault_weights: np.ndarray  # each location's no-fault weight
    single_fault_weights: np.ndarray  # the k = 1 weight of each fault
    single_coherence_weights: np.ndarray  # of each coherence, both orientations
    tail_weights: np.ndarray  # :func:`_tail_weights`
    stratum_weights: tuple[float, float, float]  # k = 0, k = 1, k >= 2


def _stratum_weights(compiled: CompiledNoise) -> _StratumWeights:
    """The stratum weights of a compiled circuit, as :class:`_StratumWeights`."""
    no_fault_weights = 1.0 - compiled.location_probs
    acting_weights = compiled.location_probs + compiled.coherence_mass
    others_idle = _leave_one_out_products(no_fault_weights)
    single_fault_weights = compiled.fault_probs * others_idle[compiled.fault_location]
    single_coherence_weights = (
        2 * compiled.coherence_weights * others_idle[compiled.coherence_location]
    )
    tail_weights = _tail_weights(acting_weights, no_fault_weights)
    stratum_weights = (
        float(np.prod(no_fault_weights)),
        float(single_fault_weights.sum() + np.abs(single_coherence_weights).sum()),
        float(tail_weights[0, 2]),
    )
    return _StratumWeights(
        no_fault_weights,
        single_fault_weights,
        single_coherence_weights,
        tail_weights,
        stratum_weights,
    )


def _sample_rows(samples: _Samples):
    """
    The rotation and observable sign patterns of the samples without
    coherences, and the transition jobs of the others.
    """
    diagonal = ~samples.coherent
    jobs = [
        (samples.ket[s], samples.bra[s], *samples.operators[s])
        for s in np.flatnonzero(samples.coherent)
    ]
    return samples.ket[diagonal], samples.observable[diagonal], jobs


def _evaluate_patterns_and_transitions(
    compiled,
    dressed,
    coefficients,
    constant,
    n_workers,
    rotation_patterns,
    observable_sign_flips,
    transition_jobs,
):
    """
    ``(outcomes, transitions, fidelities)``: the observable's value for each
    rotation sign pattern with its observable sign flips, and the transition
    amplitude of each job.
    """
    if len(rotation_patterns) == 0:
        values, fidelities = np.zeros((0, len(dressed))), np.zeros(0)
    else:
        values, fidelities = _pattern_values(
            compiled, rotation_patterns, dressed, n_workers
        )
    outcomes = constant + ((1.0 - 2.0 * observable_sign_flips) * values) @ coefficients
    transitions = _transition_values(
        compiled, transition_jobs, dressed, coefficients, constant
    )
    return outcomes, transitions, fidelities


def _sampled_values(samples: _Samples, outcomes, transitions) -> np.ndarray:
    """Each sample's value: its outcome, or its phase times its transition."""
    sampled = np.empty(len(samples.coherent))
    sampled[~samples.coherent] = outcomes
    sampled[samples.coherent] = np.real(samples.phase[samples.coherent] * transitions)
    return sampled


#: Samples drawn before the variance is estimated, with ``target_stderr``.
PILOT_SAMPLES = 64


class _ControlVariates:
    """
    Two models of a ``k >= 2`` sample's value built from the ``k = 1`` values
    ``f_e`` of its faults and coherences and the noiseless value ``v0``, with
    their exact means over the stratum:

    - additive, ``v0 + sum_e (f_e - v0)`` for a sample of faults only, zero
      for one with a coherence;
    - multiplicative, ``v0 prod_e (f_e / v0)``, times the sample's phase,
      with a swapped coherence's ratio conjugated. Its stratum sum factorizes
      over locations; it is left out when ``v0`` is zero.

    Both sums are polynomials in the per-location weights, evaluated with the
    recursion of :func:`_tail_weights` so they stay accurate at weak noise.
    """

    def __init__(
        self,
        compiled,
        no_fault_weights,
        noiseless_value,
        fault_values,
        coherence_values,
        stratum_weight,
    ):
        self.noiseless_value = float(noiseless_value)
        fault_values = np.asarray(fault_values, dtype=float)
        #: ``f_e - v0`` for each fault.
        self.single_fault_shifts = fault_values - self.noiseless_value
        ratio_denominator = (
            self.noiseless_value if abs(self.noiseless_value) > 1e-12 else np.inf
        )
        self.fault_ratio = fault_values / ratio_denominator
        self.coherence_ratio = (
            np.asarray(coherence_values, dtype=complex) / ratio_denominator
        )
        #: Mean of each model over the samples' distribution.
        self.expected_control_means = (
            np.array(
                [
                    self._additive_model_sum(compiled, no_fault_weights),
                    self._multiplicative_model_sum(compiled, no_fault_weights),
                ]
            )
            / stratum_weight
        )

    def _additive_model_sum(self, compiled, no_fault_weights) -> float:
        """
        The additive model summed over the configurations of two or more
        faults: ``v0`` times their weight, plus each fault's ``f_e - v0``
        times the weight of the configurations it is in, those where at least
        one other location faults.
        """
        n_locations = len(no_fault_weights)
        fault_probabilities = compiled.fault_probs
        fault_locations = compiled.fault_location
        fault_weight_per_location = np.bincount(
            fault_locations, weights=fault_probabilities, minlength=n_locations
        )
        # For each location: the weight of the others, at least one faulting.
        other_locations_weight_difference = _leave_one_out_products(
            no_fault_weights + fault_weight_per_location
        ) - _leave_one_out_products(no_fault_weights)
        total = (
            self.noiseless_value
            * _tail_weights(fault_weight_per_location, no_fault_weights)[0, 2]
        )
        total += float(
            (fault_probabilities * self.single_fault_shifts)
            @ other_locations_weight_difference[fault_locations]
        )
        return total

    def _multiplicative_model_sum(self, compiled, no_fault_weights) -> float:
        """
        The multiplicative model summed over the stratum: a product over the
        acting locations, each weighing ``sum p_e f_e / v0`` over its faults
        plus ``2 Re(chi r)`` over its coherences.
        """
        n_locations = len(no_fault_weights)
        ratio_weight_per_location = np.bincount(
            compiled.fault_location,
            weights=compiled.fault_probs * self.fault_ratio,
            minlength=n_locations,
        ) + np.bincount(
            compiled.coherence_location,
            weights=2 * np.real(compiled.coherence_weights * self.coherence_ratio),
            minlength=n_locations,
        )
        return (
            self.noiseless_value
            * _tail_weights(ratio_weight_per_location, no_fault_weights)[0, 2]
        )

    def controls(self, samples: _Samples) -> np.ndarray:
        """The two models' values for each sample, shape ``(n_samples, 2)``."""
        controls = np.zeros((len(samples.acting_events), 2))
        for sample_index, (acting_events, phase) in enumerate(
            zip(samples.acting_events, samples.phase)
        ):
            ratio = 1.0 + 0j
            for event in acting_events:
                if event.is_fault:
                    ratio *= self.fault_ratio[event.index]
                else:
                    coherence_ratio = self.coherence_ratio[event.index]
                    ratio *= (
                        np.conj(coherence_ratio) if event.swapped else coherence_ratio
                    )
            controls[sample_index, 1] = np.real(phase * self.noiseless_value * ratio)
            if all(event.is_fault for event in acting_events):
                fault_indices = [event.index for event in acting_events]
                controls[sample_index, 0] = (
                    self.noiseless_value + self.single_fault_shifts[fault_indices].sum()
                )
        return controls


def _control_variate_estimate(
    values: np.ndarray, controls: np.ndarray, expected_control_means: np.ndarray
):
    """
    Mean of ``values`` corrected by controls of known means,
    ``mean(values - controls @ beta) + expected_control_means @ beta`` with
    ``beta`` the least-squares fit, as ``(estimate, residual variance,
    beta)``.
    """
    varying_controls = controls.std(axis=0) > 0
    control_coefficients = np.zeros(controls.shape[1])
    if varying_controls.any() and len(values) > varying_controls.sum() + 2:
        centered = controls[:, varying_controls] - controls[:, varying_controls].mean(
            axis=0
        )
        control_coefficients[varying_controls] = np.linalg.lstsq(
            centered, values - values.mean(), rcond=None
        )[0]
    residual = values - controls @ control_coefficients
    degrees_of_freedom = max(len(values) - 1 - int(varying_controls.sum()), 1)
    variance = float(((residual - residual.mean()) ** 2).sum() / degrees_of_freedom)
    estimate = float(residual.mean() + expected_control_means @ control_coefficients)
    return estimate, variance, control_coefficients


def _leave_one_out_products(values: np.ndarray) -> np.ndarray:
    """``prod(values[m] for m != l)`` for every ``l``, without dividing by zero."""
    prefix = np.concatenate([[1.0], np.cumprod(values)[:-1]])
    suffix = np.concatenate([np.cumprod(values[::-1])[::-1][1:], [1.0]])
    return prefix * suffix


def _tail_weights(acting_weights: np.ndarray, idle_weights: np.ndarray) -> np.ndarray:
    """
    ``tails[l, j]``: total weight of the configurations of locations
    ``l, l+1, ...`` in which at least ``j`` of them act, for ``j = 0, 1, 2``,
    where a location weighs ``acting_weights[l]`` when it acts and
    ``idle_weights[l]`` when it does not. A backward recursion with only
    positive terms, so it stays accurate when the weights are tiny. For Pauli
    noise, ``acting_weights + idle_weights = 1`` and these are probabilities.
    """
    tails = np.zeros((len(acting_weights) + 1, 3))
    tails[-1, 0] = 1.0
    for location in range(len(acting_weights) - 1, -1, -1):
        acting, idle = acting_weights[location], idle_weights[location]
        rest = tails[location + 1]
        tails[location, 0] = (acting + idle) * rest[0]
        tails[location, 1] = acting * rest[0] + idle * rest[1]
        tails[location, 2] = acting * rest[1] + idle * rest[2]
    return tails


class _ActingEvent(NamedTuple):
    """A fault, or a coherence in one of its two orientations, that acted."""

    is_fault: bool
    index: int  # of the fault or coherence in the compiled circuit
    swapped: bool  # a coherence acting as (B, A)


@dataclass
class _Samples:
    """
    Configurations sampled from the ``k >= 2`` stratum.

    ``ket`` and ``bra`` are their rotation sign patterns and ``observable``
    the observable sign flips of their faults. A sample with a coherence
    (``coherent``) has a complex ``phase`` and its Paulis in ``operators``:
    ``(ket Paulis, bra Paulis)`` in circuit order, faults included.
    ``acting_events`` lists, for every sample, the faults and coherences
    that acted, in circuit order, as :class:`_ActingEvent`.
    """

    ket: np.ndarray
    bra: np.ndarray
    observable: np.ndarray
    coherent: np.ndarray
    phase: np.ndarray
    operators: dict[int, tuple[list[str], list[str]]]
    acting_events: list = field(default_factory=list)

    def extended(self, other: _Samples) -> _Samples:
        """These samples followed by ``other``'s."""
        offset = len(self.coherent)
        return _Samples(
            ket=np.vstack([self.ket, other.ket]),
            bra=np.vstack([self.bra, other.bra]),
            observable=np.vstack([self.observable, other.observable]),
            coherent=np.concatenate([self.coherent, other.coherent]),
            phase=np.concatenate([self.phase, other.phase]),
            operators={
                **self.operators,
                **{s + offset: ops for s, ops in other.operators.items()},
            },
            acting_events=self.acting_events + other.acting_events,
        )

    @classmethod
    def empty(cls, n_rotations: int, n_terms: int) -> _Samples:
        return cls(
            ket=np.zeros((0, n_rotations), dtype=bool),
            bra=np.zeros((0, n_rotations), dtype=bool),
            observable=np.zeros((0, n_terms), dtype=bool),
            coherent=np.zeros(0, dtype=bool),
            phase=np.ones(0, dtype=complex),
            operators={},
        )


def _sample_two_or_more(compiled, observable_flips, tails, n_samples, rng) -> _Samples:
    """
    Sample configurations conditioned on at least two locations doing
    something.

    Locations are visited in order; each one acts with its weight
    conditioned on the actions still needed being reachable from the
    locations left, so every sample is accepted. An acting location picks
    one of its faults by probability or one of its coherences by ``2 |chi|``,
    in either orientation with equal odds.
    """
    n_locations = len(compiled.location_probs)
    fault_starts = np.searchsorted(compiled.fault_location, np.arange(n_locations + 1))
    coherence_starts = np.searchsorted(
        compiled.coherence_location, np.arange(n_locations + 1)
    )
    coherence_mass = 2 * np.abs(compiled.coherence_weights)
    unit_phase = np.divide(
        compiled.coherence_weights,
        np.abs(compiled.coherence_weights),
        out=np.ones_like(compiled.coherence_weights),
        where=coherence_mass > 0,
    )
    mass = compiled.location_probs + compiled.coherence_mass

    samples = _Samples.empty(compiled.flips.shape[1], observable_flips.shape[1])
    samples.ket = np.zeros((n_samples, compiled.flips.shape[1]), dtype=bool)
    samples.bra = samples.ket.copy()
    samples.observable = np.zeros((n_samples, observable_flips.shape[1]), dtype=bool)
    samples.coherent = np.zeros(n_samples, dtype=bool)
    samples.phase = np.ones(n_samples, dtype=complex)
    counts = np.zeros(n_samples, dtype=int)
    # Per acting location: (samples, is_fault, fault or coherence index, swapped).
    log = []

    for location in range(n_locations):
        if mass[location] == 0:
            continue
        needed = np.maximum(2 - counts, 0)
        reachable_after = tails[location + 1, np.maximum(needed - 1, 0)]
        reachable_now = tails[location, needed]
        conditional = np.divide(
            mass[location] * reachable_after,
            reachable_now,
            out=np.zeros(n_samples),
            where=reachable_now > 0,
        )
        hits = np.flatnonzero(rng.random(n_samples) < conditional)
        if hits.size == 0:
            continue

        faults = np.arange(fault_starts[location], fault_starts[location + 1])
        coherences = np.arange(
            coherence_starts[location], coherence_starts[location + 1]
        )
        options = np.concatenate(
            [compiled.fault_probs[faults], coherence_mass[coherences]]
        )
        cumulative = np.cumsum(options)
        choice = np.searchsorted(
            cumulative, rng.random(hits.size) * cumulative[-1], side="right"
        )
        choice = np.minimum(choice, len(options) - 1)
        is_fault = choice < len(faults)
        swapped = rng.random(hits.size) < 0.5

        fault_hits, fault = hits[is_fault], faults[choice[is_fault]]
        samples.ket[fault_hits] ^= compiled.flips[fault]
        samples.bra[fault_hits] ^= compiled.flips[fault]
        samples.observable[fault_hits] ^= observable_flips[fault]

        coherence_hits = hits[~is_fault]
        coherence = coherences[choice[~is_fault] - len(faults)]
        swap = swapped[~is_fault, None]
        samples.ket[coherence_hits] ^= np.where(
            swap, compiled.bra_flips[coherence], compiled.ket_flips[coherence]
        )
        samples.bra[coherence_hits] ^= np.where(
            swap, compiled.ket_flips[coherence], compiled.bra_flips[coherence]
        )
        phase = unit_phase[coherence]
        samples.phase[coherence_hits] *= np.where(swap[:, 0], phase.conj(), phase)
        samples.coherent[coherence_hits] = True

        acting_index = np.empty(hits.size, dtype=int)
        acting_index[is_fault] = fault
        acting_index[~is_fault] = coherence
        log.append((hits, is_fault, acting_index, swapped))
        counts[hits] += 1

    coherent = set(np.flatnonzero(samples.coherent).tolist())
    samples.acting_events = [[] for _ in range(n_samples)]
    for hits, is_fault, acting_index, swapped in log:
        for sample_index, fault_acts, index, swap in zip(
            hits.tolist(), is_fault.tolist(), acting_index.tolist(), swapped.tolist()
        ):
            samples.acting_events[sample_index].append(
                _ActingEvent(fault_acts, index, swap and not fault_acts)
            )
            if sample_index not in coherent:
                continue
            kets, bras = samples.operators.setdefault(sample_index, ([], []))
            if fault_acts:
                kets.append(compiled.fault_paulis[index])
                bras.append(compiled.fault_paulis[index])
            else:
                ket = compiled.coherence_ket[index]
                bra = compiled.coherence_bra[index]
                kets.append(bra if swap else ket)
                bras.append(ket if swap else bra)
    return samples


def _pattern_values(compiled, patterns, dressed, n_workers: int = 1):
    """
    Each observable term's dressed expectation value for each rotation sign
    pattern, as ``(values, fidelities)`` with ``values`` shaped
    ``(len(patterns), len(dressed))``, and fidelities one per distinct pattern.

    Distinct patterns are sorted lexicographically and split into
    ``n_workers`` contiguous blocks, each evaluated by
    :func:`_evaluate_patterns` in its own process (in this one if
    ``n_workers == 1``).
    """
    hsmpo = compiled.hsmpo
    n_rotations = len(compiled.generators)
    if n_rotations == 0:
        unique = np.zeros((1, 0), dtype=bool)
        inverse = np.zeros(len(patterns), dtype=int)
    else:
        unique, inverse = np.unique(patterns, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)

    args = (
        hsmpo.tn_engine,
        hsmpo.initial_mps(),
        list(compiled.generators),
        np.asarray(compiled.angles),
        hsmpo.max_bond_dimension,
        [pauli for pauli, _ in dressed],
        np.array([sign for _, sign in dressed], dtype=float),
    )
    n_workers = max(1, min(int(n_workers), len(unique)))
    if n_workers == 1:
        values, fidelities = _evaluate_patterns(*args, unique)
    else:
        blocks = np.array_split(unique, n_workers)
        context = hsmpo.tn_engine.worker_context()
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=context) as pool:
            results = list(
                pool.map(_evaluate_patterns, *zip(*[(*args, b) for b in blocks]))
            )
        values = np.concatenate([v for v, _ in results])
        fidelities = np.concatenate([f for _, f in results])
    return values[inverse], fidelities


class _Chain:
    """
    MPS checkpoints along the rotation chain, for sign patterns visited in
    lexicographic order: ``checkpoints[j]`` is the state after the first ``j``
    rotations of the current pattern, so consecutive patterns share their
    common prefix. Each rotation's operator is built once per sign.
    """

    def __init__(
        self, engine, initial_mps, generators, angles, max_bond, operators=None
    ):
        self.engine, self.generators, self.angles = engine, generators, angles
        self.max_bond = max_bond
        self.operators = {} if operators is None else operators
        self.checkpoints = [initial_mps]
        self.current = None

    def _rotation(self, j: int, flipped: bool):
        if (j, flipped) not in self.operators:
            angle = -self.angles[j] if flipped else self.angles[j]
            self.operators[j, flipped] = self.engine.rotation_operator(
                self.generators[j], angle
            )
        return self.operators[j, flipped]

    def _evolve(self, state, pattern, start: int, record: bool):
        for j in range(start, len(self.generators)):
            state = self.engine.copy_state(state)
            self.engine.apply_rotation(
                state, self._rotation(j, bool(pattern[j])), self.max_bond
            )
            if record:
                self.checkpoints.append(state)
        return state

    def state(self, pattern):
        """The final state of ``pattern``, which becomes the current one."""
        if self.current is not None and np.array_equal(pattern, self.current):
            return self.checkpoints[-1]
        start = 0 if self.current is None else _first_difference(pattern, self.current)
        del self.checkpoints[start + 1 :]
        self.current = np.array(pattern, dtype=bool)
        return self._evolve(self.checkpoints[-1], pattern, start, record=True)

    def follow(self, pattern, other: _Chain):
        """
        Like :meth:`state`, but restarting from ``other``'s checkpoints when
        ``pattern`` shares a longer prefix with ``other``'s current pattern
        than with this chain's own.
        """
        n = len(self.generators)

        def shared(current):
            if current is None:
                return -1
            if np.array_equal(pattern, current):
                return n
            return _first_difference(pattern, current)

        own, theirs = shared(self.current), shared(other.current)
        if own == n:
            return self.checkpoints[-1]
        if theirs > own:
            self.checkpoints = other.checkpoints[: theirs + 1]
            start = theirs
        else:
            del self.checkpoints[own + 1 :]
            start = own
        self.current = np.array(pattern, dtype=bool)
        return self._evolve(self.checkpoints[-1], pattern, start, record=True)


def _first_difference(a, b) -> int:
    return int(np.argmax(np.asarray(a) != np.asarray(b)))


def _evaluate_patterns(
    engine, initial_mps, generators, angles, max_bond, paulis, signs, patterns
):
    """
    Evaluate sorted, distinct sign ``patterns`` along one :class:`_Chain`.
    """
    chain = _Chain(engine, initial_mps, generators, angles, max_bond)
    values = np.zeros((len(patterns), len(paulis)))
    fidelities = np.zeros(len(patterns))
    for row, pattern in enumerate(patterns):
        state = chain.state(pattern)
        if paulis:
            expvals = engine.pauli_expvals(state, paulis)
            values[row] = np.real(np.asarray(expvals, dtype=complex)) * signs
        fidelities[row] = engine.squared_norm(state)
    return values, fidelities


def _transition_values(compiled, jobs, dressed, coefficients, constant):
    """
    ``<phi_bra| B^dag O A |phi_ket>`` for each job ``(ket pattern, bra
    pattern, ket Paulis, bra Paulis)``, with ``A`` and ``B`` the products of
    the Paulis in circuit order and ``O`` the dressed observable, its
    constant included.

    Jobs are visited in lexicographic order of their ket patterns, then of
    their bra patterns, the kets along one :class:`_Chain` and the bras along
    another, which restarts from whichever of the previous bra and the
    current ket shares the longer prefix.
    """
    values = np.zeros(len(jobs), dtype=complex)
    if not jobs:
        return values
    hsmpo = compiled.hsmpo
    engine = hsmpo.tn_engine
    n = compiled.nqubits
    observable_codes = pauli_codes([pauli for pauli, _ in dressed] + ["I" * n])
    observable_signs = np.array([sign for _, sign in dressed] + [1], dtype=float)
    weights = np.append(coefficients, constant).astype(complex)

    args = (
        engine,
        hsmpo.initial_mps(),
        list(compiled.generators),
        np.asarray(compiled.angles),
        hsmpo.max_bond_dimension,
    )
    ket_chain = _Chain(*args)
    bra_chain = _Chain(*args, operators=ket_chain.operators)
    kets = np.array([job[0] for job in jobs], dtype=bool).reshape(len(jobs), -1)
    bras = np.array([job[1] for job in jobs], dtype=bool).reshape(len(jobs), -1)
    if kets.shape[1]:
        order = np.lexsort(np.vstack([bras.T[::-1], kets.T[::-1]]))
    else:
        order = np.arange(len(jobs))
    for k in order:
        ket_pattern, bra_pattern, ket_paulis, bra_paulis = jobs[k]
        ket_state = ket_chain.state(ket_pattern)
        bra_state = bra_chain.follow(bra_pattern, ket_chain)

        # a = K_k ... K_1 and b = B_k ... B_1, then b^dag O a for every O.
        a, a_phase = _ordered_product(ket_paulis, n)
        b, b_phase = _ordered_product(bra_paulis, n)
        inner, inner_phase = multiply_codes(observable_codes, a)
        outer, outer_phase = multiply_codes(b, inner)
        phases = (
            observable_signs
            * POWERS_OF_I[(a_phase - b_phase + inner_phase + outer_phase) % 4]
        )
        labels = pauli_labels(outer)
        amplitudes = np.asarray(
            engine.pauli_transitions(bra_state, ket_state, labels), dtype=complex
        )
        values[k] = np.sum(weights * phases * amplitudes)
    return values


def _ordered_product(paulis, n: int):
    """
    ``P_k ... P_2 P_1`` of the Paulis in the order given, each new one on the
    left, as ``(codes, phase)`` with the phase a power of ``i``. The adjoint
    of the product has the same codes and the opposite phase.
    """
    codes, phase = np.zeros(n, dtype=np.int8), 0
    for pauli in paulis:
        codes, step = multiply_codes(pauli_codes(pauli), codes)
        phase += int(step)
    return codes, phase % 4
