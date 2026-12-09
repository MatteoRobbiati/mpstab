"""
Layered correctness checks for `mpstab.qpu.measurement.pauli_expansion`, the
Pauli-sampling half of the head/tail measurement split (the `"pauli"` route of
`HQSMPO.expectation_at_cut`).

Each test targets one layer in isolation so a failure localizes: coefficient
extraction first (no randomness at all), then the perfect sampler against
that same extraction, then QWC grouping as pure combinatorics, then the
retained-weight bias bound that ties truncation back to the reported
diagnostic. `test_expectation_methods.py` covers the next layer up (the
`HQSMPO` integration and cross-method agreement).
"""

from itertools import product

import numpy as np
import pytest
from utils import pauli_matrix

from mpstab.engines import QuimbEngine
from mpstab.pauli import PAULI_LABELS
from mpstab.qpu.measurement.pauli import build_measurement_plan, group_qwc
from mpstab.qpu.measurement.pauli_expansion import (
    PauliEnsemble,
    _pauli_string_coefficient,
    _retained_fraction,
    _right_environments,
    mpo_to_pauli_mps,
    optimal_shadow_probabilities,
    sample_pauli_strings,
    shadow_variance_from_mpo,
    truncation_error_estimate,
)

# Brute-force references, exponential in n: small systems only.


def enumerate_pauli_coefficients(mpo):
    """
    Every ``(pauli_string, c_P)``, sorted by ``|c_P|**2`` descending.

    Enumerates all ``4**n`` label sequences, so it is exponential in ``n``: use
    it to validate the samplers on small systems, not in production.
    """
    tensors = mpo_to_pauli_mps(mpo)
    n = len(tensors)
    results = [
        (
            "".join(PAULI_LABELS[label] for label in labels),
            _pauli_string_coefficient(tensors, labels),
        )
        for labels in product(range(4), repeat=n)
    ]
    results.sort(key=lambda item: -abs(item[1]) ** 2)
    return results


def top_k_pauli_strings(mpo, k: int) -> PauliEnsemble:
    """
    Deterministic top-``k`` strings by ``|c_P|**2``.

    Goes through the full ``4**n`` enumeration, so it exists to validate
    :func:`sample_pauli_strings` on small systems.
    """
    ranked = enumerate_pauli_coefficients(mpo)
    total_weight = float(sum(abs(coefficient) ** 2 for _, coefficient in ranked))
    coefficients = np.array([c for _, c in ranked[:k]], dtype=complex)
    return PauliEnsemble(
        strings=tuple(string for string, _ in ranked[:k]),
        coefficients=coefficients,
        retained_weight=_retained_fraction(coefficients, total_weight),
        total_weight=total_weight,
    )


def _draw_one_string(tensors, envs, rng) -> str:
    """One unbatched left-to-right perfect-sampling sweep."""
    left = np.ones((1, 1), dtype=complex)
    labels = []
    for site, tensor in enumerate(tensors):
        weights = np.einsum(
            "lm,ilr,ims,rs->i",
            left,
            tensor,
            tensor.conj(),
            envs[site + 1],
            optimize=True,
        ).real
        weights = np.clip(weights, 0.0, None)
        probabilities = weights / weights.sum()
        label = int(rng.choice(4, p=probabilities))
        labels.append(label)
        left = (
            np.einsum("lm,lr,ms->rs", left, tensor[label], tensor[label].conj())
            / weights[label]
        )
    return "".join(PAULI_LABELS[label] for label in labels)


# ---------------------------------------------------------------------------
# 1. Coefficient extraction vs brute-force dense trace
# ---------------------------------------------------------------------------


def test_coefficients_match_dense_trace(scrambled_mpo, scrambled_sites):
    dense = scrambled_mpo.to_dense()
    nqubits = 4
    for label, coefficient in enumerate_pauli_coefficients(scrambled_sites):
        reference = np.trace(dense @ pauli_matrix(label)) / 2**nqubits
        assert (
            abs(coefficient - reference) < 1e-14
        ), f"[{label}] mps={coefficient} brute-force={reference}"


def test_coefficients_sum_of_squares_is_one_for_pauli_observable():
    # Conjugating a single Pauli string preserves the Frobenius norm exactly,
    # so sum|c_P|^2 must equal 1 (||P||_F^2 / 2^n = 1) to machine precision.
    engine = QuimbEngine()
    mpo = engine.pauli_mpo("XZXI")
    rng = np.random.default_rng(1)
    for generator in ["YYII", "IXZY", "ZIXY", "YZYX", "XYZI", "IIXY"]:
        mpo = engine.conjugate_operator(mpo, generator, rng.uniform(0.3, 1.5), None)

    sites = engine.operator_site_arrays(mpo)
    tensors = mpo_to_pauli_mps(sites)
    total = sum(
        abs(coefficient) ** 2 for _, coefficient in enumerate_pauli_coefficients(sites)
    )
    assert total == pytest.approx(1.0, abs=1e-12)
    assert len(tensors) == 4


# ---------------------------------------------------------------------------
# 2. Perfect sampling vs exact marginals and vs the deterministic top-k path
# ---------------------------------------------------------------------------


def test_sampler_frequencies_match_exact_marginals(scrambled_sites):
    exact = enumerate_pauli_coefficients(scrambled_sites)
    total_weight = sum(abs(c) ** 2 for _, c in exact)
    exact_probabilities = {label: abs(c) ** 2 / total_weight for label, c in exact}

    rng = np.random.default_rng(0)
    counts: dict = {}
    n_draws = 20000
    tensors = mpo_to_pauli_mps(scrambled_sites)
    envs = _right_environments(tensors)
    for _ in range(n_draws):
        label = _draw_one_string(tensors, envs, rng)
        counts[label] = counts.get(label, 0) + 1

    # Only the handful of strings with non-negligible weight are checked:
    # the rest have exact probability ~0 and would need a huge sample to
    # resolve, which is not what this test is for.
    for label, exact_p in exact_probabilities.items():
        if exact_p < 1e-3:
            continue
        empirical_p = counts.get(label, 0) / n_draws
        assert (
            abs(empirical_p - exact_p) < 0.02
        ), f"[{label}] exact={exact_p:.4f} empirical={empirical_p:.4f}"


def test_sampler_recovers_top_k_strings(scrambled_sites):
    top = top_k_pauli_strings(scrambled_sites, k=4)
    ensemble = sample_pauli_strings(scrambled_sites, n_samples=5000, seed=42)

    assert set(top.strings) <= set(ensemble.strings)
    for string, coefficient in zip(top.strings, top.coefficients):
        recovered = dict(zip(ensemble.strings, ensemble.coefficients))[string]
        assert recovered == pytest.approx(coefficient, abs=1e-12)


def test_sample_pauli_strings_deduplicates_and_reports_retained_weight(scrambled_sites):
    ensemble = sample_pauli_strings(scrambled_sites, n_samples=3000, seed=7)
    assert len(ensemble.strings) == len(set(ensemble.strings))
    assert 0.0 < ensemble.retained_weight <= 1.0 + 1e-9
    assert ensemble.total_weight == pytest.approx(1.0, abs=1e-8)


# ---------------------------------------------------------------------------
# 3. QWC grouping
# ---------------------------------------------------------------------------


def _is_qwc(a: str, b: str) -> bool:
    return all(x == "I" or y == "I" or x == y for x, y in zip(a, b))


@pytest.mark.parametrize(
    "strings",
    [
        ["XZXI", "IIYZ", "XYIX", "XYXZ", "YZIY"],
        ["ZZZZ", "ZZII", "IIZZ", "XXXX", "IXXI"],
        ["".join(labels) for labels in product("IXYZ", repeat=3)],
    ],
)
def test_qwc_groups_are_genuinely_qwc(strings):
    groups = group_qwc(strings)
    for group in groups:
        for member in group.members:
            assert _is_qwc(group.setting, member), (group.setting, member)
        # Every pair of members within a group must also be pairwise QWC,
        # not just individually QWC with the (possibly more specific) merged
        # setting.
        for i, a in enumerate(group.members):
            for b in group.members[i + 1 :]:
                assert _is_qwc(a, b), (a, b)


@pytest.mark.parametrize(
    "strings",
    [
        ["XZXI", "IIYZ", "XYIX", "XYXZ", "YZIY"],
        ["ZZZZ", "ZZII", "IIZZ", "XXXX", "IXXI", "ZZZZ"],
    ],
)
def test_qwc_grouping_covers_every_input_string(strings):
    groups = group_qwc(strings)
    covered = [member for group in groups for member in group.members]
    assert sorted(covered) == sorted(strings)


def test_qwc_setting_has_no_leftover_identity():
    groups = group_qwc(["XIII", "IIIX"])
    for group in groups:
        assert "I" not in group.setting


def test_measurement_plan_diagnostics(scrambled_sites):
    ensemble = sample_pauli_strings(scrambled_sites, n_samples=3000, seed=11)
    coefficients = dict(zip(ensemble.strings, ensemble.coefficients))
    plan = build_measurement_plan(coefficients)

    # Neyman-optimal, per-group-variance scaling, never above the ungrouped
    # worst case ||c||_1**2 / epsilon**2.
    expected = sum(np.sqrt(v) for v in plan.group_variances) ** 2 / 1e-2**2
    assert plan.shots_for_precision(1e-2) == pytest.approx(expected)
    l1_norm = sum(abs(c) for c in coefficients.values())
    assert plan.shots_for_precision(1e-2) <= l1_norm**2 / 1e-2**2 + 1e-6


# ---------------------------------------------------------------------------
# 4. Truncation-error estimate (A1) and the exact shadow-variance predictor (A3)
# ---------------------------------------------------------------------------


def test_truncation_error_estimate_matches_exact_l2_and_bounds_zero_at_full_retention(
    scrambled_sites,
):
    # scrambled_sites happens to have only 5 Pauli terms with non-negligible
    # weight (the rest are ~1e-30, floating-point noise), so truncating to
    # the top 2 discards a genuine chunk of the Pauli mass, unlike sampling
    # enough strings to reach ~full retention, which would leave only
    # floating-point noise to compare an L1/L2 ordering against.
    ensemble = top_k_pauli_strings(scrambled_sites, k=2)
    assert ensemble.retained_weight < 0.9

    l1, l2 = truncation_error_estimate(ensemble)
    discarded_mass = ensemble.total_weight * (1.0 - ensemble.retained_weight)
    assert l2 == pytest.approx(np.sqrt(max(0.0, discarded_mass)), abs=1e-10)
    assert l1 >= l2 - 1e-9  # L1 mass is never smaller than L2 mass for >=1 term


def test_truncation_error_estimate_is_zero_when_nothing_is_discarded(scrambled_sites):
    ensemble = top_k_pauli_strings(scrambled_sites, k=4**4)
    assert ensemble.retained_weight == pytest.approx(1.0, abs=1e-8)
    l1, l2 = truncation_error_estimate(ensemble)
    assert l1 == pytest.approx(0.0, abs=1e-6)
    assert l2 == pytest.approx(0.0, abs=1e-6)


@pytest.mark.parametrize("retained", [1.0, 1 - 1e-16, 1 - 2.2e-16, 1 - 1e-14])
def test_truncation_error_estimate_ignores_rounding_noise_in_retained_weight(retained):
    """
    Keeping every string can leave ``retained_weight`` a few ulps below 1 on some
    platforms (it did on Linux CI). That noise, divided by a numerically-zero
    retained coefficient, used to give an L1 estimate of ~1e33.
    """
    ensemble = PauliEnsemble(
        strings=("II", "XZ"),
        coefficients=np.array([0.7, 1e-49]),
        retained_weight=retained,
        total_weight=1.0,
    )
    assert truncation_error_estimate(ensemble) == (0.0, 0.0)


def test_truncation_error_estimate_still_reports_real_discarded_weight():
    ensemble = PauliEnsemble(
        strings=("II", "XZ"),
        coefficients=np.array([0.7, 1e-49]),
        retained_weight=0.9,
        total_weight=1.0,
    )
    l1, l2 = truncation_error_estimate(ensemble)
    assert l2 == pytest.approx(np.sqrt(0.1))
    assert l1 == pytest.approx(0.1 / 0.7)  # scale set by the significant coefficient


def test_shadow_variance_from_mpo_matches_brute_force_enumeration(
    scrambled_mpo, scrambled_sites
):
    assert scrambled_mpo.max_bond() > 1

    enumerated = sum(
        abs(coefficient) ** 2 * 3 ** sum(label != "I" for label in string)
        for string, coefficient in enumerate_pauli_coefficients(scrambled_sites)
    )
    from_mpo = shadow_variance_from_mpo(scrambled_sites)
    assert from_mpo == pytest.approx(enumerated, abs=1e-10)


def _biased_weight(string, probabilities):
    return np.prod(
        [
            1 / probabilities[qubit]["XYZ".index(label)]
            for qubit, label in enumerate(string)
            if label != "I"
        ]
    )


def test_biased_shadow_variance_matches_brute_force_enumeration(scrambled_sites):
    probabilities = np.random.default_rng(0).dirichlet(
        np.ones(3), size=len(scrambled_sites)
    )
    enumerated = sum(
        abs(coefficient) ** 2 * _biased_weight(string, probabilities)
        for string, coefficient in enumerate_pauli_coefficients(scrambled_sites)
    )
    from_mpo = shadow_variance_from_mpo(scrambled_sites, probabilities)
    assert from_mpo == pytest.approx(enumerated, rel=1e-10)


def test_optimal_shadow_probabilities_beat_every_other_choice(scrambled_sites):
    best = optimal_shadow_probabilities([scrambled_sites])
    assert best.shape == (len(scrambled_sites), 3)
    assert np.allclose(best.sum(axis=1), 1) and (best > 0).all()
    variance = shadow_variance_from_mpo(scrambled_sites, best)
    assert variance < shadow_variance_from_mpo(scrambled_sites)
    draws = np.random.default_rng(1).dirichlet(
        np.ones(3), size=(200, len(scrambled_sites))
    )
    for probabilities in draws:
        other = shadow_variance_from_mpo(scrambled_sites, probabilities)
        assert variance <= other * (1 + 1e-6)


def test_optimal_shadow_probabilities_measure_a_pauli_string_directly():
    engine = QuimbEngine()
    sites = engine.operator_site_arrays(engine.pauli_mpo("XZIY"))
    best = optimal_shadow_probabilities([sites])
    assert best[0, 0] == pytest.approx(1, abs=1e-4)
    assert best[1, 2] == pytest.approx(1, abs=1e-4)
    assert np.allclose(best[2], 1 / 3)
    assert best[3, 1] == pytest.approx(1, abs=1e-4)
    assert shadow_variance_from_mpo(sites, best) == pytest.approx(1, rel=1e-4)
