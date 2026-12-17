"""The tutorial script on many observables runs, and its results hold together."""

import runpy
from pathlib import Path

import numpy as np
import pytest
from qibo import gates

from mpstab import HSMPO, CoherentError, DepolarizingError, NoiseModel, ReadoutError
from mpstab.engines import QuimbEngine

SCRIPT = (
    Path(__file__).resolve().parents[1]
    / "examples"
    / "scripts"
    / "noise"
    / "many_observables.py"
)


def _noise(zz_angle):
    """The noise model of the script, with the ZZ angle as a parameter."""
    noise = NoiseModel()
    noise.add(DepolarizingError(0.01), gates.CNOT)
    noise.add(CoherentError("ZZ", zz_angle), gates.CNOT)
    noise.add(ReadoutError(0.01, 0.03))
    return noise


def test_many_observables_tutorial(capsys):
    namespace = runpy.run_path(str(SCRIPT))
    capsys.readouterr()
    hsmpo, observables = namespace["hsmpo"], namespace["observables"]
    assert len(observables) == 30
    assert namespace["gradients"].shape == (30, len(hsmpo.get_parameters()))
    # The list of the rule section: its third entry is the dict of the first two.
    rule_values = hsmpo.expectation(
        observable=["ZZIIIIII", "IXXIIIII", {"ZZIIIIII": 0.5, "IXXIIIII": -1.0}]
    )
    assert rule_values[2] == pytest.approx(
        0.5 * rule_values[0] - rule_values[1], abs=1e-10
    )
    # The recipe of the column of the Jacobian, on a surrogate with no
    # truncation, against central finite differences of its noisy values in the
    # ZZ angle. Finite differences of a truncated surrogate would also measure
    # how the truncation moves with the angle.
    exact = HSMPO(namespace["ansatz"], tn_engine=QuimbEngine(svd_cutoff=0.0))
    coherent_events = namespace["coherent_events"]
    exact_column = np.array(
        [
            sum(gradient.event_derivatives.get(index, 0.0) for index in coherent_events)
            for gradient in exact.noisy_gradient(
                observable=observables, noise=_noise(0.02)
            )
        ]
    )
    step = 1e-4
    plus, minus = (
        exact.noisy_expectation(observable=observables, noise=_noise(angle))
        for angle in (0.02 + step, 0.02 - step)
    )
    np.testing.assert_allclose(
        exact_column, (plus - minus) / (2 * step), rtol=1e-5, atol=1e-6
    )
    # The column of the script, at bond dimension 16, is close to it.
    np.testing.assert_allclose(namespace["zz_angle_column"], exact_column, atol=1e-4)
