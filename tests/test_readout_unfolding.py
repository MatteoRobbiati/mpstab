"""Tests for mpstab.models.error_mitigation.readout: iterative Bayesian unfolding."""

import itertools

import numpy as np
import pytest

from mpstab import iterative_bayesian_unfolding
from mpstab.models.error_mitigation.readout import (
    MAX_UNFOLDED_OUTCOMES,
    readout_response,
    unfold,
)


def _noisy(truth, responses):
    """The measured distribution of ``truth`` read out through ``responses``."""
    full = np.ones((1, 1))
    for response in responses:
        full = np.kron(full, response)
    return full @ truth


def test_readout_response_columns_are_distributions():
    response = readout_response([0.02, 0.1], [0.15, 0.0])
    assert response.shape == (2, 2, 2)
    np.testing.assert_allclose(response.sum(axis=1), 1.0)
    np.testing.assert_allclose(response[0], [[0.98, 0.15], [0.02, 0.85]])


def test_unfolding_recovers_the_true_distribution():
    rng = np.random.default_rng(0)
    truth = rng.dirichlet(np.ones(8))
    responses = readout_response(rng.uniform(0.01, 0.05, 3), rng.uniform(0.05, 0.15, 3))
    bits = np.array(list(itertools.product([0, 1], repeat=3)))
    unfolded = unfold(bits, _noisy(truth, responses), responses, 5000)
    np.testing.assert_allclose(unfolded, truth, atol=1e-6)


def test_zero_iterations_return_the_measured_distribution():
    frequencies = {"00": 70, "01": 20, "11": 10}
    responses = readout_response([0.1, 0.1], [0.2, 0.2])
    unfolded = iterative_bayesian_unfolding(frequencies, responses, iterations=0)
    assert unfolded == pytest.approx({"00": 0.7, "01": 0.2, "11": 0.1})


def test_unfolding_keeps_a_probability_distribution():
    rng = np.random.default_rng(1)
    outcomes = ["".join(bits) for bits in itertools.product("01", repeat=6)]
    frequencies = {o: int(n) for o, n in zip(outcomes, rng.integers(0, 3, 64)) if n}
    responses = readout_response(np.full(6, 0.2), np.full(6, 0.3))
    unfolded = iterative_bayesian_unfolding(frequencies, responses)
    assert set(unfolded) == set(frequencies)
    assert min(unfolded.values()) >= 0
    assert sum(unfolded.values()) == pytest.approx(1.0)


def test_unfolding_undoes_an_asymmetric_flip():
    # |0> read through p0 = 0.02, p1 = 0.15 shows 2% of ones; unfolding removes them.
    responses = readout_response([0.02], [0.15])
    unfolded = iterative_bayesian_unfolding({"0": 98, "1": 2}, responses)
    assert unfolded["0"] == pytest.approx(1.0, abs=1e-3)


def test_unfolding_needs_one_response_per_bit():
    with pytest.raises(ValueError, match="one 2x2 response per bit"):
        iterative_bayesian_unfolding({"01": 1}, readout_response([0.1], [0.1]))


def test_unfolding_refuses_too_many_outcomes():
    n_bits = int(np.log2(MAX_UNFOLDED_OUTCOMES)) + 1
    bits = np.array(list(itertools.product([0, 1], repeat=n_bits)))
    measured = np.full(len(bits), 1 / len(bits))
    with pytest.raises(ValueError, match="distinct outcomes"):
        unfold(bits, measured, readout_response(np.zeros(n_bits), np.zeros(n_bits)), 1)
