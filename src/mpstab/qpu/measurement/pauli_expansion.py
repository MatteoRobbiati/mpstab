"""
Pauli-basis expansion of an MPO: exact coefficients, sampling and variances.

The tail of a head/tail split is a Pauli rotation chain folded into the
observable, which leaves an MPO. To measure that observable on a device it has
to be turned back into Pauli strings with coefficients. This module does that
change of basis and everything that follows directly from it.

Every function takes the MPO as its site arrays, the engine-independent form
:meth:`~mpstab.engines.TensorNetworkEngine.operator_site_arrays` exports: one
numpy array per site ordered ``(left, right, k, b)``, with ``k`` the upper
(output) and ``b`` the lower (input) index, and boundary bonds as singleton
axes. The recurring contraction is ``Tr[sigma O] = sum_{k,b} O[k,b]
sigma[b,k]``, hence the ``"kb,bk"`` index patterns below.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mpstab.pauli import PAULI_ARRAY, PAULI_LABELS


def operator_inner(left_sites, right_sites) -> complex:
    """
    Hilbert-Schmidt inner product ``Tr[A^dag B]`` of two MPOs given as site
    arrays, contracted site by site in ``O(n chi**3)``.
    """
    env = np.ones((1, 1), dtype=complex)
    for a, b in zip(left_sites, right_sites):
        env = np.einsum("lm,lrkb,mskb->rs", env, a.conj(), b, optimize=True)
    return complex(env[0, 0])


def operator_norm(sites) -> float:
    """Frobenius norm ``sqrt(Tr[A^dag A])`` of an MPO given as site arrays."""
    return float(np.sqrt(max(0.0, operator_inner(sites, sites).real)))


def operator_distance(left_sites, right_sites) -> float:
    """
    Frobenius distance ``||A - B||_F`` of two MPOs given as site arrays, from
    ``||A||**2 + ||B||**2 - 2 Re Tr[A^dag B]``.
    """
    squared = (
        operator_inner(left_sites, left_sites).real
        + operator_inner(right_sites, right_sites).real
        - 2 * operator_inner(left_sites, right_sites).real
    )
    return float(np.sqrt(max(0.0, squared)))


def mpo_to_pauli_mps(mpo) -> list:
    """
    Rewrite an MPO in the Pauli basis, exactly.

    Each site tensor ``A[l, r, k, b]`` becomes ``B[i, l, r]`` with physical
    dimension 4, one entry per label of :data:`~mpstab.pauli.PAULI_LABELS`, and
    unchanged bond dimension. Contracting the resulting train at a fixed label
    sequence ``P`` gives ``c_P = Tr[O P] / 2**n``. Being only a change of basis
    on the physical index, it makes :func:`sample_pauli_strings` exact and
    :func:`shadow_variance_from_mpo` enumeration-free.
    """
    return [
        np.einsum("lrkb,ibk->ilr", array, PAULI_ARRAY, optimize=True) / 2
        for array in mpo
    ]


# Relative size below which a weight is floating-point noise, not signal.
_WEIGHT_ROUNDOFF = 1e-12


def fold_fidelity(mpo, nqubits: int) -> float:
    """
    ``||O||_F**2 / 2**n`` of a folded tail MPO: 1 for an exact fold of a Pauli
    string, since conjugation by a unitary preserves the norm, and lower by the
    weight the truncation discarded.
    """
    return float(operator_inner(mpo, mpo).real) / 2**nqubits


def fold_truncation_l2(coefficient, mpo, nqubits: int) -> float:
    """
    ``|c| sqrt(1 - fold_fidelity)``: a term's share of the bias of truncating
    its tail fold (bond cap or SVD cutoff), from the norm the fold lost.

    A lost share ``1 - fold_fidelity`` at or below :data:`_WEIGHT_ROUNDOFF`
    (``1e-12``, the floor :func:`truncation_error_estimate` uses) is rounding
    drift, not truncation, and reads as 0: an exact fold drifts by ~1e-14,
    which the square root would turn into a spurious ~1e-7. The price is a
    resolution of ``|c| * 1e-6`` per term.
    """
    lost = 1.0 - fold_fidelity(mpo, nqubits)
    if lost <= _WEIGHT_ROUNDOFF:
        return 0.0
    return abs(coefficient) * float(np.sqrt(lost))


#: Smallest probability :func:`optimal_shadow_probabilities` gives a basis, so
#: every basis stays measurable and every ``1 / beta`` finite.
_MIN_BASIS_PROBABILITY = 1e-6


def _shadow_weights(probabilities, site: int) -> np.ndarray:
    """
    ``(1, 1/beta_X, 1/beta_Y, 1/beta_Z)`` at ``site``: the factor a Pauli
    label there contributes to the shadow variance; ``1/3`` for every basis
    when ``probabilities`` is ``None``.
    """
    if probabilities is None:
        return np.array([1.0, 3.0, 3.0, 3.0])
    return np.concatenate([[1.0], 1.0 / np.asarray(probabilities[site], float)])


def shadow_variance_from_mpo(mpo, probabilities=None) -> float:
    """
    Exact single-snapshot classical-shadow variance of ``mpo``,
    ``sum_P |c_P|**2 prod_{q in supp P} 1 / beta_q(P_q)``.

    ``beta_q`` is the probability of measuring qubit ``q`` in each of the
    ``X``, ``Y``, ``Z`` bases: ``1/3`` each by default, which gives
    ``sum_P |c_P|**2 3**w_P``. The weight factorises site by site, so
    inserting ``diag(1, 1/beta_X, 1/beta_Y, 1/beta_Z)`` at every site of the
    Pauli-basis MPS contracted against itself sums over all ``4**n`` strings at
    once, in ``O(n chi**3)``.

    Args:
        mpo: the operator, as site arrays.
        probabilities: ``(n, 3)`` basis probabilities ``beta_q``, ordered
            ``X, Y, Z``; ``None`` for uniform.
    """
    env = np.ones((1, 1), dtype=complex)
    for site, tensor in enumerate(mpo_to_pauli_mps(mpo)):
        env = np.einsum(
            "lm,ilr,i,ims->rs",
            env,
            tensor,
            _shadow_weights(probabilities, site),
            tensor.conj(),
            optimize=True,
        )
    return float(env[0, 0].real)


def optimal_shadow_probabilities(
    mpos, weights=None, max_sweeps: int = 50, rtol: float = 1e-8, initial=None
) -> np.ndarray:
    """
    The basis probabilities of locally biased classical shadows that minimise
    the shadow variance of ``sum_t weights[t] * Var_t``, one ``Var_t`` per
    operator (Hadfield et al., arXiv:2006.15788).

    With the other qubits fixed, the variance at qubit ``q`` is
    ``A_q + sum_s B_qs / beta_q(s)``, with ``B_qs`` the weighted
    ``|c_P|**2`` of the strings with ``P_q = s``; its minimum over the simplex
    is ``beta_q(s)`` proportional to ``sqrt(B_qs)``. Sweeping that update back
    and forth over the chain, with left and right environments of the
    Pauli-basis MPS contracted against itself, never increases the variance,
    which is convex in the probabilities; each sweep costs ``O(n chi**3)`` per
    operator. A qubit no string acts on keeps ``1/3`` per basis, and no basis
    gets less than ``1e-6``.

    Args:
        mpos: the operators, each as site arrays, on the same qubits.
        weights: a non-negative weight per operator, e.g. its squared
            coefficient in a Hamiltonian; 1 each by default.
        max_sweeps: at most this many left-right sweep pairs.
        rtol: stop once a sweep pair lowers the variance by less than this,
            relatively.
        initial: ``(n, 3)`` probabilities to start the sweeps from, e.g. the
            optimum of a nearby operator; uniform by default.

    Returns:
        ``(n, 3)`` probabilities, ordered ``X, Y, Z``, each row summing to 1.
    """
    tensors = [mpo_to_pauli_mps(mpo) for mpo in mpos]
    weights = np.ones(len(tensors)) if weights is None else np.asarray(weights)
    n = len(tensors[0])
    probabilities = (
        np.full((n, 3), 1 / 3) if initial is None else np.array(initial, float)
    )

    def step(env, tensor, site, transfer):
        return np.einsum(
            transfer,
            env,
            tensor,
            _shadow_weights(probabilities, site),
            tensor.conj(),
            optimize=True,
        )

    def right_environments(chain):
        envs = [None] * (n + 1)
        envs[n] = np.ones((1, 1), dtype=complex)
        for site in range(n - 1, -1, -1):
            envs[site] = step(envs[site + 1], chain[site], site, "rs,ilr,i,ims->lm")
        return envs

    def update(site, lefts, rights):
        local = np.zeros(4)
        for weight, chain, left, right in zip(weights, tensors, lefts, rights):
            tensor = chain[site]
            local += (
                weight
                * np.einsum(
                    "lm,ilr,ims,rs->i",
                    left,
                    tensor,
                    tensor.conj(),
                    right,
                    optimize=True,
                ).real
            )
        amplitude = np.sqrt(np.clip(local[1:], 0.0, None))
        if amplitude.sum() <= 0:
            probabilities[site] = 1 / 3
            return
        beta = np.maximum(amplitude / amplitude.sum(), _MIN_BASIS_PROBABILITY)
        probabilities[site] = beta / beta.sum()

    def total():
        return sum(
            weight * shadow_variance_from_mpo(mpo, probabilities)
            for weight, mpo in zip(weights, mpos)
        )

    previous = total()
    for _ in range(max_sweeps):
        rights = [right_environments(chain) for chain in tensors]
        lefts = [np.ones((1, 1), dtype=complex) for _ in tensors]
        for site in range(n):
            update(site, lefts, [envs[site + 1] for envs in rights])
            lefts = [
                step(left, chain[site], site, "lm,ilr,i,ims->rs")
                for left, chain in zip(lefts, tensors)
            ]
        rights = [np.ones((1, 1), dtype=complex) for _ in tensors]
        lefts_at = []
        for chain in tensors:
            envs = [np.ones((1, 1), dtype=complex)]
            for site in range(n - 1):
                envs.append(step(envs[-1], chain[site], site, "lm,ilr,i,ims->rs"))
            lefts_at.append(envs)
        for site in range(n - 1, -1, -1):
            update(site, [envs[site] for envs in lefts_at], rights)
            rights = [
                step(right, chain[site], site, "rs,ilr,i,ims->lm")
                for right, chain in zip(rights, tensors)
            ]
        current = total()
        if previous - current <= rtol * previous:
            break
        previous = current
    return probabilities


@dataclass(frozen=True)
class PauliEnsemble:
    """
    A retained subset of an operator's Pauli expansion, coefficients included.

    Attributes:
        strings: the retained Pauli strings.
        coefficients: their ``c_P``, in the same order.
        retained_weight: fraction of the operator's Frobenius weight the
            retained strings capture, ``sum |c_P|**2 / total_weight``.
        total_weight: ``sum_P |c_P|**2`` over the whole expansion.
    """

    strings: tuple
    coefficients: np.ndarray
    retained_weight: float
    total_weight: float


def _pauli_string_coefficient(tensors, labels) -> complex:
    product_ = tensors[0][labels[0]]
    for site in range(1, len(tensors)):
        product_ = product_ @ tensors[site][labels[site]]
    return complex(product_[0, 0])


def _retained_fraction(coefficients: np.ndarray, total_weight: float) -> float:
    if not total_weight:
        return 0.0
    return float(np.sum(np.abs(coefficients) ** 2)) / total_weight


def _ensemble(tensors, strings: tuple, total_weight: float) -> PauliEnsemble:
    """Look up the exact coefficient of each string in ``strings``."""
    coefficients = np.array(
        [
            _pauli_string_coefficient(
                tensors, [PAULI_LABELS.index(label) for label in string]
            )
            for string in strings
        ],
        dtype=complex,
    )
    return PauliEnsemble(
        strings=strings,
        coefficients=coefficients,
        retained_weight=_retained_fraction(coefficients, total_weight),
        total_weight=total_weight,
    )


def _right_environments(tensors) -> list:
    n = len(tensors)
    envs = [None] * (n + 1)
    envs[n] = np.ones((1, 1), dtype=complex)
    for site in range(n - 1, -1, -1):
        envs[site] = np.einsum(
            "ilr,rs,ims->lm",
            tensors[site],
            envs[site + 1],
            tensors[site].conj(),
            optimize=True,
        )
    return envs


def _draw_many_strings(tensors, envs, n_samples: int, rng) -> np.ndarray:
    """
    Draw ``n_samples`` strings by left-to-right perfect sampling, batched over
    the sample axis: cost ``O(n_samples n chi**2)``.
    """
    n = len(tensors)
    left = np.ones((n_samples, 1, 1), dtype=complex)
    labels = np.empty((n_samples, n), dtype=np.int64)
    sample_range = np.arange(n_samples)
    for site, tensor in enumerate(tensors):
        weights = np.einsum(
            "klm,ilr,ims,rs->ki",
            left,
            tensor,
            tensor.conj(),
            envs[site + 1],
            optimize=True,
        ).real
        weights = np.clip(weights, 0.0, None)
        probabilities = weights / weights.sum(axis=1, keepdims=True)
        cumulative = np.cumsum(probabilities, axis=1)
        cumulative[:, -1] = 1.0
        draws = rng.random((n_samples, 1))
        chosen = (draws < cumulative).argmax(axis=1)
        labels[:, site] = chosen

        chosen_tensor = tensor[chosen]
        chosen_weight = weights[sample_range, chosen]
        left = (
            np.einsum(
                "klm,klr,kms->krs",
                left,
                chosen_tensor,
                chosen_tensor.conj(),
                optimize=True,
            )
            / chosen_weight[:, None, None]
        )
    return labels


def sample_pauli_strings(mpo, n_samples: int, seed=None) -> PauliEnsemble:
    """
    Sample Pauli strings from ``mpo`` with probability ``|c_P|**2 / sum |c|**2``,
    deduplicated.

    Exact and free of MCMC burn-in: the right environments marginalise over the
    unfixed suffix whatever prefix has been drawn, so every sweep draws from the
    true distribution. Cost ``O(n_samples * n * chi**2)``.
    """
    tensors = mpo_to_pauli_mps(mpo)
    envs = _right_environments(tensors)
    total_weight = float(envs[0][0, 0].real)

    rng = np.random.default_rng(seed)
    labels = _draw_many_strings(tensors, envs, n_samples, rng)
    drawn = {"".join(PAULI_LABELS[label] for label in row) for row in labels}

    return _ensemble(tensors, tuple(sorted(drawn)), total_weight)


def heavy_pauli_strings(
    mpo, min_weight: float = 1e-14, max_strings: int = 1_000_000
) -> PauliEnsemble:
    """
    Every Pauli string of ``mpo`` with ``|c_P|**2 >= min_weight * sum |c|**2``,
    with its exact coefficient. Deterministic, and nothing above the threshold
    is missed.

    The strings are grown site by site from the left. A prefix is kept while
    the summed weight of all its completions, read off the right environment,
    reaches the threshold: the completions of disjoint prefixes add up to the
    total weight, so at most ``1 / min_weight`` prefixes survive each site.
    For an operator with few heavy strings, e.g. a free-fermion fold with
    ``O(n**2)`` of them, the cost is ``O(strings * n * chi**2)``.

    Args:
        mpo: the operator as site arrays.
        min_weight: the relative weight threshold.
        max_strings: raise rather than keep more prefixes than this at a site.

    Raises:
        ValueError: if more than ``max_strings`` prefixes pass the threshold.
    """
    tensors = mpo_to_pauli_mps(mpo)
    envs = _right_environments(tensors)
    total_weight = float(envs[0][0, 0].real)
    threshold = min_weight * total_weight

    labels = np.zeros((1, 0), dtype=np.int64)
    lefts = np.ones((1, 1), dtype=complex)
    for site, tensor in enumerate(tensors):
        children = np.einsum("kl,ilr->kir", lefts, tensor, optimize=True)
        weights = np.einsum(
            "kir,rs,kis->ki", children, envs[site + 1], children.conj(), optimize=True
        ).real
        prefix, label = np.nonzero(weights >= threshold)
        if prefix.size > max_strings:
            raise ValueError(
                f"{prefix.size} Pauli prefixes pass min_weight={min_weight} at "
                f"site {site}, more than max_strings={max_strings}. Raise "
                "min_weight, or sample the strings instead."
            )
        labels = np.concatenate([labels[prefix], label[:, None]], axis=1)
        lefts = children[prefix, label]

    coefficients = lefts[:, 0]
    strings = tuple("".join(PAULI_LABELS[d] for d in row) for row in labels)
    return PauliEnsemble(
        strings=strings,
        coefficients=coefficients,
        retained_weight=_retained_fraction(coefficients, total_weight),
        total_weight=total_weight,
    )


def truncation_error_estimate(ensemble: PauliEnsemble):
    """
    Estimate the systematic error from the Pauli strings ``ensemble`` left out.

    The discarded operator contributes at most ``sum |c_P|`` (L1) and
    ``sqrt(sum |c_P|**2)`` (L2) over the discarded set, if that set could be
    summed exactly. The L2 value returned *is* exact -- it comes straight from
    what :class:`PauliEnsemble` already carries (the total weight minus the
    retained weight). The L1 value is **not** a rigorous bound: the discarded
    set is in general exponentially large and never enumerated, so it is only
    a heuristic extrapolation from the sampled tail -- the smallest retained
    ``|c_P|`` sets an assumed coefficient scale at the sampling threshold, and
    dividing the exact discarded L2 mass by that scale gives an effective
    discarded-term count whose L1 mass is ``discarded_mass / c_min``. Treat it
    as an order-of-magnitude indicator, not a certified error bound.

    Returns:
        ``(l1_estimate, l2_exact)``.
    """
    discarded_mass = max(0.0, ensemble.total_weight * (1.0 - ensemble.retained_weight))
    # ``retained_weight`` is a ratio of floating-point sums, so keeping every string
    # can still leave a discarded mass of a few ulps (platform dependent), which
    # is rounding noise, not discarded weight.
    if discarded_mass <= _WEIGHT_ROUNDOFF * ensemble.total_weight:
        return 0.0, 0.0
    l2 = float(np.sqrt(discarded_mass))
    if ensemble.coefficients.size == 0:
        return l2, l2
    # Only coefficients that carry weight set the scale: a retained string whose
    # coefficient is numerically zero (e.g. 1e-49) says nothing about the
    # sampling threshold, and dividing by it blows the estimate up.
    magnitudes = np.abs(ensemble.coefficients)
    significant = magnitudes[magnitudes > _WEIGHT_ROUNDOFF * magnitudes.max()]
    if significant.size == 0:
        return l2, l2
    return discarded_mass / float(significant.min()), l2


def pool_pauli_terms(terms) -> dict:
    """
    Merge several Hamiltonian terms' sampled ensembles into one coefficient map.

    The head state does not depend on the observable, so once pooled every
    term's strings can be measured from the same shots.

    Args:
        terms: iterable of ``(term_coefficient, PauliEnsemble)`` pairs.

    Returns:
        ``{pauli_string: combined coefficient}``.
    """
    pooled: dict = {}
    for term_coefficient, ensemble in terms:
        for string, coefficient in zip(ensemble.strings, ensemble.coefficients):
            pooled[string] = pooled.get(string, 0.0) + term_coefficient * coefficient
    return pooled


def fold_pool_through_residual(pool: dict, residual, stab_engine) -> dict:
    """
    Conjugate every pooled ``{pauli: coefficient}`` entry through the Clifford
    residual.

    A device running a resynthesised head prepares ``U(head)|psi_0>``, not the
    exact head state the tail-folded coefficients were derived against; the two
    differ by the resynthesis Clifford residual. Every sampled string therefore
    has to be conjugated through that residual *before* QWC grouping, since
    conjugation does not preserve qubit-wise commutativity and folding afterwards
    would silently invalidate the measurement settings. Strings that collide
    after folding are summed.

    Args:
        pool: ``{pauli: coefficient}``, already pooled across Hamiltonian terms.
        residual: the Clifford residual ``R`` as a qibo circuit
            (:attr:`~mpstab.evolutors.hqsmpo.ResynthesizedHead.residual_circuit`);
            every string ``P`` becomes ``R^dag P R``.
        stab_engine: the stabilizers engine doing the conjugation, in one
            :meth:`~mpstab.engines.StabilizersEngine.backpropagate_many` call.
    """
    labels = list(pool)
    folded: dict = {}
    images = stab_engine.backpropagate_many(labels, residual)
    for label, (folded_label, sign) in zip(labels, images):
        folded[folded_label] = folded.get(folded_label, 0.0) + pool[label] * sign
    return folded
