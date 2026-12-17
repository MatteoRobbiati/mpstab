"""Pauli, coherent and general (Kraus) noise on the HSMPO surrogate.

Build a :class:`NoiseModel` with :meth:`NoiseModel.add`, as in qibo, then call
:meth:`~mpstab.HSMPO.noisy_expectation`, by default with :class:`NoiseMPO`::

    noise_model = NoiseModel()
    noise_model.add(DepolarizingError(1e-3))
    noise_model.add(PauliError({"ZZ": 5e-4}), gates.CNOT)
    value = hs.noisy_expectation(observable="ZIIZ", noise=noise_model)
    value, error = hs.noisy_expectation(
        observable="ZIIZ",
        noise=noise_model,
        method=MonteCarloNoiseSampling(n_samples=2000, seed=1),
        return_error=True,
    )

:meth:`~mpstab.HSMPO.noisy_gradient` adds the derivatives with respect to the
gate angles and the noise parameters, and the change when each error is
removed.

The machinery underneath (noise events placed by gate index, their compilation
into the Clifford frame, the MPO solver and the Monte Carlo estimator) lives in
:mod:`mpstab.models.noise.events`, :mod:`mpstab.models.noise.compile`,
:mod:`mpstab.models.noise.noise_mpo` and
:mod:`mpstab.models.noise.mc_noise_estimator`.
"""

from mpstab.models.noise.mc_noise_estimator import (
    MonteCarloNoiseSampling,
    NoisyExpectation,
)
from mpstab.models.noise.model import (
    AmplitudeDampingError,
    CoherentError,
    DepolarizingError,
    KrausError,
    NoiseModel,
    PauliError,
    ReadoutError,
    StatePreparationError,
    ThermalRelaxationError,
)
from mpstab.models.noise.noise_mpo import NoiseGradient, NoiseMPO

__all__ = [
    "AmplitudeDampingError",
    "CoherentError",
    "DepolarizingError",
    "KrausError",
    "MonteCarloNoiseSampling",
    "NoiseGradient",
    "NoiseModel",
    "NoiseMPO",
    "NoisyExpectation",
    "PauliError",
    "ReadoutError",
    "StatePreparationError",
    "ThermalRelaxationError",
]
