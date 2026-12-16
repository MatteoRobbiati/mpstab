"""Noisy expectation values on the HSMPO surrogate, against exact simulation.

A kicked Ising circuit runs under depolarizing noise after every gate, with a
correlated ZZ dephasing term after every CNOT and coherent ZZ crosstalk. For
several noise strengths the script prints the noiseless value, the noisy value
from the hybrid surrogate, sampled over fault patterns (``method="sampling"``),
and, as a check, the exact value from a qibo density-matrix simulation.

Run with ``uv run python examples/scripts/noise/noisy_simulation.py``.
"""

import numpy as np
from qibo import gates

from mpstab import (
    HSMPO,
    CoherentError,
    NoiseModel,
    PauliError,
    pauli_string_to_hamiltonian,
)
from mpstab.models.ansatze import KickedIsing

NQUBITS = 8
OBSERVABLE = "ZIIIIIIZ"
NOISE_STRENGTHS = (0.001, 0.005, 0.01)
CROSSTALK_ANGLE = 0.02
N_SAMPLES = 1000


def noise_model(p):
    """Depolarizing noise everywhere, plus ZZ dephasing and crosstalk on CNOTs."""
    noise = NoiseModel()
    noise.add(PauliError({label: p / 3 for label in "XYZ"}))
    noise.add(PauliError({"ZZ": p / 2}), gates.CNOT)
    noise.add(CoherentError("ZZ", CROSSTALK_ANGLE), gates.CNOT)
    return noise


def exact_noisy_expectation(circuit, noise, observable):
    """The same noise in a qibo density-matrix simulation."""
    hamiltonian = pauli_string_to_hamiltonian(observable)
    return hamiltonian.expectation_from_state(noise.apply(circuit)().state())


def main():
    circuit = KickedIsing(
        nqubits=NQUBITS, n_steps=2, theta_h=0.7, theta_z=0.3, theta_j=-0.5 * np.pi
    ).circuit
    surrogate = HSMPO(circuit)
    print(
        f"{NQUBITS} qubits, {len(circuit.queue)} gates, "
        f"{surrogate.n_magic_gates} magic gates, observable {OBSERVABLE}"
    )
    print(f"noiseless: {surrogate.expectation(OBSERVABLE):+.5f}\n")

    header = (
        f"{'p':>6} | {'hybrid':>18} | {'exact':>9} | {'|diff|/err':>10} | "
        f"{'patterns':>8} | {'Pr(k>=2)':>8}"
    )
    print(header)
    print("-" * len(header))
    for p in NOISE_STRENGTHS:
        noise = noise_model(p)
        result = surrogate.noisy_expectation(
            OBSERVABLE, noise, method="sampling", n_samples=N_SAMPLES, seed=0
        )
        exact = exact_noisy_expectation(circuit, noise, OBSERVABLE)
        error = result.total_error
        deviation = abs(result.mean - exact) / error if error else np.nan
        print(
            f"{p:>6} | {result.mean:+.5f} +- {error:.5f} | {exact:+.5f} | "
            f"{deviation:>10.2f} | {result.n_patterns:>8} | "
            f"{result.stratum_weights[2]:>8.4f}"
        )


if __name__ == "__main__":
    main()
