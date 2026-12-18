"""Tests for mpstab.set_seed, the one seed of every random number."""

import random

import numpy as np
import quimb.gen.rand

import mpstab
from mpstab import HSMPO
from mpstab.models.ansatze import KickedIsing
from mpstab.randomness import python_random, random_generator


def draws() -> list:
    """One number from every generator set_seed controls."""
    return [
        random_generator().random(),
        python_random().random(),
        random.random(),
        np.random.random(),
        float(quimb.gen.rand.randn()),
    ]


def test_set_seed_fixes_every_generator():
    mpstab.set_seed(seed=11)
    first = draws()
    mpstab.set_seed(seed=11)
    assert draws() == first
    mpstab.set_seed(seed=12)
    assert all(new != old for new, old in zip(draws(), first))


def test_set_seed_fixes_unseeded_shots():
    hsmpo = HSMPO(KickedIsing(nqubits=4, n_steps=2, theta_h=0.7).circuit)
    values = []
    for _ in range(2):
        mpstab.set_seed(seed=3)
        values.append(hsmpo.expectation(observable="XZIY", nshots=300))
    assert values[0] == values[1]


def test_an_explicit_seed_ignores_set_seed():
    mpstab.set_seed(seed=1)
    first = random_generator(seed=9).random()
    mpstab.set_seed(seed=2)
    assert random_generator(seed=9).random() == first
