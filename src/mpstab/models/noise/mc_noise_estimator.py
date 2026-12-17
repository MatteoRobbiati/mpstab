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

import numpy as np

from mpstab.engines.tensor_networks._core import kernels
from mpstab.hamiltonians import Observable, pauli_terms
from mpstab.models.noise.compile import CompiledNoise
from mpstab.pauli import POWERS_OF_I, multiply_codes, pauli_codes, pauli_labels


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
        first_order: how the realizations with one fault are evaluated.
            ``"replay"`` re-evolves the chain after each fault, which is cheap
            for few noise locations; ``"adjoint"`` takes them all from one
            forward pass of the state and one backward pass of the observable
            as an MPO, which scales with the number of locations plus
            rotations instead of their product.
    """

    n_samples: int = 1000
    seed: int | None = None
    target_stderr: float | None = None
    n_workers: int = 1
    first_order: str = "replay"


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
        operator_bond: largest bond dimension of the Heisenberg-evolved
            observable, with ``first_order="adjoint"``; ``0`` otherwise.
        operator_fidelity: squared Frobenius norm of that operator after the
            backward pass over the one it started from. Conjugation by a
            rotation preserves it, so only truncation lowers it; ``nan``
            without a backward pass.
        variance_reduction: variance of the ``k >= 2`` samples over that of
            their residuals after the control variates; ``1`` when nothing is
            sampled.
        truncation_error: estimate of the bias the truncation of the MPOs
            leaves in ``mean`` with
            :class:`~mpstab.models.noise.noise_mpo.NoiseMPO`, kept apart from
            the statistical ``stderr``: the sum of the absolute coefficients
            of the observable times ``sqrt(1 - operator_fidelity)``. On
            circuits checked against the density matrix it was never below the
            true error and typically ten times above it. ``0`` with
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
    first_order: str = "replay",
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
        first_order: how the ``k = 1`` stratum is evaluated. ``"replay"``
            re-evolves the chain from the fault's position for every fault
            pattern, ``O(L R)`` rotations for ``L`` locations and ``R``
            rotations. ``"adjoint"`` evolves the state forward once, keeping
            it at every location, and the dressed observable backward once as
            an MPO, ``H_t = T_t^dag O T_t`` with ``T_t`` the rest of the chain;
            a fault ``P'`` at position ``t`` is then ``<psi_t| P' H_t P'
            |psi_t>`` and a coherence ``<psi_t| B' H_t A' |psi_t>``, which is
            ``O(L + R)``, with the observable capped at the surrogate's
            ``max_bond_dimension``. It needs an engine with a site view and
            falls back to ``"replay"`` otherwise. The two agree up to
            truncation.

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

    null, order_one, coherence_one, tails, weights = _strata(compiled)

    if first_order not in ("replay", "adjoint"):
        raise ValueError(f"first_order={first_order!r}: use 'replay' or 'adjoint'.")
    adjoint = (
        first_order == "adjoint"
        and compiled.hsmpo.tn_engine.has_site_view
        and compiled.location_position is not None
    )

    n_rotations, n_terms = len(compiled.generators), len(terms)
    n_faults = len(compiled.fault_probs)
    n_coherences = len(compiled.coherence_weights)
    rng = np.random.default_rng(seed)
    sampling = n_samples > 0 and weights[2] > 0
    first_batch = n_samples if target_stderr is None else min(n_samples, PILOT_SAMPLES)
    if sampling:
        samples = _sample_two_or_more(
            compiled, observable_flips, tails, first_batch, rng
        )
    else:
        samples = _Samples.empty(n_rotations, n_terms)

    # One pass of the chains for the noiseless pattern, each single fault and
    # coherence (unless the backward pass gives them) and the first samples.
    single = slice(0, 0) if adjoint else slice(None)
    first_jobs = [
        (
            compiled.ket_flips[c],
            compiled.bra_flips[c],
            [compiled.coherence_ket[c]],
            [compiled.coherence_bra[c]],
        )
        for c in range(0 if adjoint else n_coherences)
    ]
    patterns, observable_patterns, jobs = _sample_rows(samples)
    outcomes, transitions, fidelities = _evaluate(
        compiled,
        dressed,
        coefficients,
        constant,
        n_workers,
        np.vstack([np.zeros((1, n_rotations), bool), compiled.flips[single], patterns]),
        np.vstack(
            [
                np.zeros((1, n_terms), bool),
                observable_flips[single],
                observable_patterns,
            ]
        ),
        first_jobs + jobs,
    )
    noiseless = outcomes[0]
    lead = 1 + (0 if adjoint else n_faults)
    backward = {}
    if adjoint:
        fault_values, coherence_values, backward = _first_order_values(
            compiled, dressed, coefficients, constant
        )
    else:
        fault_values = outcomes[1:lead]
        coherence_values = transitions[:n_coherences]
    sampled = _sampled_values(samples, outcomes[lead:], transitions[len(first_jobs) :])
    n_transitions = len(first_jobs) + len(jobs) + (n_coherences if adjoint else 0)

    mean = weights[0] * noiseless + order_one @ fault_values
    mean += float(np.real(coherence_one @ coherence_values))
    models = None
    if sampling:
        models = _ControlVariates(
            compiled, null, noiseless, fault_values, coherence_values, weights[2]
        )

    def stratum(samples, sampled):
        """Mean and variance of one sample of the ``k >= 2`` stratum."""
        if models is not None and len(sampled) > 3:
            return _regress(sampled, models.controls(samples), models.expected)
        spread = sampled.var(ddof=1) if len(sampled) > 1 else 0.0
        return float(sampled.mean()), float(spread), np.zeros(0)

    stderr, reduction = 0.0, 1.0
    if sampling:
        estimate, variance, _ = stratum(samples, sampled)
        if target_stderr is not None and len(sampled) > 1:
            needed = int(np.ceil(weights[2] ** 2 * variance / target_stderr**2))
            extra = min(needed, n_samples) - len(sampled)
            if extra > 0:
                more = _sample_two_or_more(
                    compiled, observable_flips, tails, extra, rng
                )
                patterns, observable_patterns, jobs = _sample_rows(more)
                values, amplitudes, more_fidelities = _evaluate(
                    compiled,
                    dressed,
                    coefficients,
                    constant,
                    n_workers,
                    patterns,
                    observable_patterns,
                    jobs,
                )
                samples = samples.extended(more)
                sampled = np.concatenate(
                    [sampled, _sampled_values(more, values, amplitudes)]
                )
                fidelities = np.concatenate([fidelities, more_fidelities])
                n_transitions += len(jobs)
                estimate, variance, _ = stratum(samples, sampled)
        mean += weights[2] * estimate
        stderr = weights[2] * np.sqrt(variance / len(sampled))
        plain = sampled.var(ddof=1) if len(sampled) > 1 else 0.0
        reduction = plain / variance if variance > 0 else float("inf")

    return NoisyExpectation(
        mean=float(np.real(mean)),
        stderr=float(stderr),
        n_patterns=len(fidelities),
        fidelities=fidelities,
        stratum_weights=weights,
        n_samples=len(sampled) if sampling else 0,
        n_transitions=n_transitions,
        variance_reduction=float(reduction),
        **backward,
    )


def _strata(compiled: CompiledNoise):
    """
    ``(null, order_one, coherence_one, tails, weights)``: each location's
    no-fault weight, the ``k = 1`` weight of each fault and of each coherence
    (both orientations), the tail weights of :func:`_tail_weights` and the
    three stratum weights of :class:`NoisyExpectation`.
    """
    null = 1.0 - compiled.location_probs
    mass = compiled.location_probs + compiled.coherence_mass
    leave_one_out = _leave_one_out_products(null)
    order_one = compiled.fault_probs * leave_one_out[compiled.fault_location]
    coherence_one = (
        2 * compiled.coherence_weights * leave_one_out[compiled.coherence_location]
    )
    tails = _tail_weights(mass, null)
    weights = (
        float(np.prod(null)),
        float(order_one.sum() + np.abs(coherence_one).sum()),
        float(tails[0, 2]),
    )
    return null, order_one, coherence_one, tails, weights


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


def _evaluate(
    compiled, dressed, coefficients, constant, n_workers, patterns, observable, jobs
):
    """
    ``(outcomes, transitions, fidelities)``: the observable's value for each
    rotation and observable sign pattern, and the transition amplitude of
    each job.
    """
    if len(patterns) == 0:
        values, fidelities = np.zeros((0, len(dressed))), np.zeros(0)
    else:
        values, fidelities = _pattern_values(compiled, patterns, dressed, n_workers)
    outcomes = constant + ((1.0 - 2.0 * observable) * values) @ coefficients
    transitions = _transition_values(compiled, jobs, dressed, coefficients, constant)
    return outcomes, transitions, fidelities


def _sampled_values(samples: _Samples, outcomes, transitions) -> np.ndarray:
    """Each sample's value: its outcome, or its phase times its transition."""
    sampled = np.empty(len(samples.coherent))
    sampled[~samples.coherent] = outcomes
    sampled[samples.coherent] = np.real(samples.phase[samples.coherent] * transitions)
    return sampled


def _first_order_values(compiled, dressed, coefficients, constant):
    """
    The ``k = 1`` stratum by one forward and one backward pass.

    The state is evolved along the chain once, keeping a checkpoint at every
    position with a location (a shallow copy, as the kernels replace site
    arrays rather than write into them). The dressed observable, its constant
    included, is then built as an MPO and conjugated backward by each
    rotation, ``H_t = R_t^dag H_{t+1} R_t``; at each position the faults and
    coherences there are contracted with it,
    :func:`~mpstab.engines.tensor_networks._core.kernels.operator_sandwiches`.

    Returns:
        ``(fault values, coherence values, backward)``: the outcome of each
        fault, the transition amplitude of each coherence and the
        :class:`NoisyExpectation` fields of the backward pass.
    """
    hsmpo = compiled.hsmpo
    engine = hsmpo.tn_engine
    linalg, cutoff = engine.linalg, engine.truncation_cutoff
    n = compiled.nqubits
    operator_bond = hsmpo.max_bond_dimension
    fault_position = compiled.location_position[compiled.fault_location]
    coherence_position = compiled.location_position[compiled.coherence_location]
    needed = set(fault_position.tolist()) | set(coherence_position.tolist())
    fault_values = np.zeros(len(compiled.fault_probs))
    coherence_values = np.zeros(len(compiled.coherence_weights), dtype=complex)
    if not needed:
        return fault_values, coherence_values, {}
    earliest = min(needed)

    arrays, center = engine.site_arrays(hsmpo.initial_mps())
    checkpoints = {0: list(arrays)} if 0 in needed else {}
    for j, (generator, angle) in enumerate(zip(compiled.generators, compiled.angles)):
        center = kernels.pauli_rotation(
            arrays, center, generator, angle, hsmpo.max_bond_dimension, cutoff, linalg
        )
        if j + 1 in needed:
            checkpoints[j + 1] = list(arrays)

    paulis = [pauli for pauli, _ in dressed] + ["I" * n]
    weights = np.append(
        coefficients * np.array([sign for _, sign in dressed], dtype=float), constant
    )
    operator, operator_center = kernels.pauli_sum_operator(
        paulis, weights, operator_bond, cutoff, linalg
    )
    initial_norm = kernels.squared_norm(operator, operator_center, linalg)
    largest = max(site.shape[2] for site in operator)

    for t in range(len(compiled.generators), -1, -1):
        if t in checkpoints:
            faults = np.flatnonzero(fault_position == t)
            coherences = np.flatnonzero(coherence_position == t)
            pairs = [(compiled.fault_paulis[f],) * 2 for f in faults] + [
                (compiled.coherence_ket[c], compiled.coherence_bra[c])
                for c in coherences
            ]
            values = kernels.operator_sandwiches(
                checkpoints.pop(t), operator, pairs, linalg
            )
            fault_values[faults] = values[: len(faults)].real
            coherence_values[coherences] = values[len(faults) :]
        if t > earliest:
            operator_center = kernels.operator_conjugation(
                operator,
                operator_center,
                compiled.generators[t - 1],
                float(compiled.angles[t - 1]),
                operator_bond,
                cutoff,
                linalg,
            )
            largest = max(largest, max(site.shape[2] for site in operator))
    final_norm = kernels.squared_norm(operator, operator_center, linalg)
    backward = {
        "operator_bond": int(largest),
        "operator_fidelity": final_norm / initial_norm if initial_norm else 1.0,
    }
    return fault_values, coherence_values, backward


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

    def __init__(self, compiled, null, v0, fault_values, coherence_values, total):
        self.v0 = float(v0)
        self.delta = np.asarray(fault_values, dtype=float) - self.v0
        scale = self.v0 if abs(self.v0) > 1e-12 else np.inf
        self.fault_ratio = np.asarray(fault_values, dtype=float) / scale
        self.coherence_ratio = np.asarray(coherence_values, dtype=complex) / scale

        n_locations = len(null)
        probs, location = compiled.fault_probs, compiled.fault_location
        fault_mass = np.bincount(location, weights=probs, minlength=n_locations)
        others = _leave_one_out_products(null + fault_mass) - _leave_one_out_products(
            null
        )
        additive = self.v0 * _tail_weights(fault_mass, null)[0, 2]
        additive += float(probs * self.delta @ others[location])
        ratio_mass = np.bincount(
            location, weights=probs * self.fault_ratio, minlength=n_locations
        ) + np.bincount(
            compiled.coherence_location,
            weights=2 * np.real(compiled.coherence_weights * self.coherence_ratio),
            minlength=n_locations,
        )
        multiplicative = self.v0 * _tail_weights(ratio_mass, null)[0, 2]
        #: Mean of each model over the samples' distribution.
        self.expected = np.array([additive, multiplicative]) / total

    def controls(self, samples: _Samples) -> np.ndarray:
        """The two models' values for each sample, shape ``(n_samples, 2)``."""
        controls = np.zeros((len(samples.actions), 2))
        for s, (actions, phase) in enumerate(zip(samples.actions, samples.phase)):
            ratio = 1.0 + 0j
            for index, swapped in actions:
                if index >= 0:
                    ratio *= self.fault_ratio[index]
                else:
                    r = self.coherence_ratio[-1 - index]
                    ratio *= np.conj(r) if swapped else r
            controls[s, 1] = np.real(phase * self.v0 * ratio)
            if all(index >= 0 for index, _ in actions):
                members = [index for index, _ in actions]
                controls[s, 0] = self.v0 + self.delta[members].sum()
        return controls


def _regress(values: np.ndarray, controls: np.ndarray, expected: np.ndarray):
    """
    Mean of ``values`` corrected by controls of known means ``expected``,
    ``mean(values - controls @ beta) + expected @ beta`` with ``beta`` the
    least-squares fit, as ``(estimate, residual variance, beta)``.
    """
    usable = controls.std(axis=0) > 0
    beta = np.zeros(controls.shape[1])
    if usable.any() and len(values) > usable.sum() + 2:
        centered = controls[:, usable] - controls[:, usable].mean(axis=0)
        beta[usable] = np.linalg.lstsq(centered, values - values.mean(), rcond=None)[0]
    residual = values - controls @ beta
    dof = max(len(values) - 1 - int(usable.sum()), 1)
    variance = float(((residual - residual.mean()) ** 2).sum() / dof)
    return float(residual.mean() + expected @ beta), variance, beta


def _leave_one_out_products(values: np.ndarray) -> np.ndarray:
    """``prod(values[m] for m != l)`` for every ``l``, without dividing by zero."""
    prefix = np.concatenate([[1.0], np.cumprod(values)[:-1]])
    suffix = np.concatenate([np.cumprod(values[::-1])[::-1][1:], [1.0]])
    return prefix * suffix


def _tail_weights(mass: np.ndarray, null: np.ndarray) -> np.ndarray:
    """
    ``tails[l, j]``: total weight of the configurations of locations
    ``l, l+1, ...`` in which at least ``j`` of them do something, for
    ``j = 0, 1, 2``, where a location weighs ``mass[l]`` when it does and
    ``null[l]`` when it does not. A backward recursion with only positive
    terms, so it stays accurate when the masses are tiny. For Pauli noise,
    ``mass + null = 1`` and these are probabilities.
    """
    tails = np.zeros((len(mass) + 1, 3))
    tails[-1, 0] = 1.0
    for l in range(len(mass) - 1, -1, -1):
        m, q = mass[l], null[l]
        tails[l, 0] = (m + q) * tails[l + 1, 0]
        tails[l, 1] = m * tails[l + 1, 0] + q * tails[l + 1, 1]
        tails[l, 2] = m * tails[l + 1, 1] + q * tails[l + 1, 2]
    return tails


@dataclass
class _Samples:
    """
    Configurations sampled from the ``k >= 2`` stratum.

    ``ket`` and ``bra`` are their rotation sign patterns and ``observable``
    the observable sign flips of their faults. A sample with a coherence
    (``coherent``) has a complex ``phase`` and its Paulis in ``operators``:
    ``(ket Paulis, bra Paulis)`` in circuit order, faults included.
    ``actions`` lists, for every sample, what acted, in circuit order, as
    ``(index, swapped)``: a fault's index, or ``-1 - c`` for coherence ``c``.
    """

    ket: np.ndarray
    bra: np.ndarray
    observable: np.ndarray
    coherent: np.ndarray
    phase: np.ndarray
    operators: dict[int, tuple[list[str], list[str]]]
    actions: list = field(default_factory=list)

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
            actions=self.actions + other.actions,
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
    log = []  # per acting location: (samples, fault index or -1 - coherence, swapped)

    for l in range(n_locations):
        if mass[l] == 0:
            continue
        needed = np.maximum(2 - counts, 0)
        reachable_after = tails[l + 1, np.maximum(needed - 1, 0)]
        reachable_now = tails[l, needed]
        conditional = np.divide(
            mass[l] * reachable_after,
            reachable_now,
            out=np.zeros(n_samples),
            where=reachable_now > 0,
        )
        hits = np.flatnonzero(rng.random(n_samples) < conditional)
        if hits.size == 0:
            continue

        faults = np.arange(fault_starts[l], fault_starts[l + 1])
        coherences = np.arange(coherence_starts[l], coherence_starts[l + 1])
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

        index = np.empty(hits.size, dtype=int)
        index[is_fault] = fault
        index[~is_fault] = -1 - coherence
        log.append((hits, index, swapped))
        counts[hits] += 1

    coherent = set(np.flatnonzero(samples.coherent).tolist())
    samples.actions = [[] for _ in range(n_samples)]
    for hits, index, swapped in log:
        for s, i, swap in zip(hits.tolist(), index.tolist(), swapped.tolist()):
            samples.actions[s].append((i, swap and i < 0))
            if s not in coherent:
                continue
            kets, bras = samples.operators.setdefault(s, ([], []))
            if i >= 0:
                kets.append(compiled.fault_paulis[i])
                bras.append(compiled.fault_paulis[i])
            else:
                ket, bra = (
                    compiled.coherence_ket[-1 - i],
                    compiled.coherence_bra[-1 - i],
                )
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
