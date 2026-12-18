"""Many observables of one circuit, in one call.

The expectation and gradient methods of ``HSMPO`` take one observable or a
list of them. A Pauli string or a ``{pauli_string: coefficient}`` dict is one
observable and gives one result; a list gives one result per entry, in order.
With a list the observables share work: the noisy methods compile the noise
onto the circuit once, and the noisy gradients share the forward pass of the
density matrix.

The script measures the single and nearest-neighbour Z and X correlators of a
noisy kicked Ising chain, the data a fit of a device noise model looks at, and
the derivatives of all of them with respect to the noise.

Run with ``uv run python examples/scripts/noise/many_observables.py``.
"""

import numpy as np
from qibo import gates

from mpstab import (
    HSMPO,
    CoherentError,
    DepolarizingError,
    NoiseModel,
    NoiseMPO,
    ReadoutError,
)
from mpstab.models.ansatze import KickedIsing
from mpstab.models.noise.events import CoherentRotation

# [circuit]
NQUBITS = 8
ansatz = KickedIsing(nqubits=NQUBITS, n_steps=3, theta_h=0.7, theta_z=0.3, theta_j=0.4)
hsmpo = HSMPO(ansatz, max_bond_dimension=16)


def pauli_string(letters, first_qubit):
    """``letters`` on the qubits from ``first_qubit`` on, identities elsewhere."""
    labels = ["I"] * NQUBITS
    labels[first_qubit : first_qubit + len(letters)] = letters
    return "".join(labels)


# Every Z and X, and every nearest-neighbour ZZ and XX of the chain.
observables = [pauli_string(letter, q) for letter in "ZX" for q in range(NQUBITS)]
observables += [
    pauli_string(2 * letter, q) for letter in "ZX" for q in range(NQUBITS - 1)
]
print(f"{len(observables)} observables, from {observables[0]} to {observables[-1]}")
# [circuit-end]

# [rule]
# A Pauli string: one value.
value = hsmpo.expectation(observable="ZZIIIIII")

# A dict: one value, the weighted sum 0.5 <ZZIIIIII> - <IXXIIIII>.
weighted = hsmpo.expectation(observable={"ZZIIIIII": 0.5, "IXXIIIII": -1.0})

# A list: one value per entry, in order. An entry can be a dict too.
values = hsmpo.expectation(
    observable=["ZZIIIIII", "IXXIIIII", {"ZZIIIIII": 0.5, "IXXIIIII": -1.0}]
)
print(f"{values[2]:+.6f} = 0.5 * {values[0]:+.6f} - {values[1]:+.6f}")
# [rule-end]

# [noiseless]
values = hsmpo.expectation(observable=observables)
values, gradients = hsmpo.gradient(observable=observables, return_value=True)
print(f"values {values.shape}, gradients {gradients.shape}: one row per observable")
# [noiseless-end]

# [noise]
noise = NoiseModel()
noise.add(DepolarizingError(0.01), gates.CNOT)
noise.add(CoherentError("ZZ", 0.02), gates.CNOT)  # residual coupling
noise.add(ReadoutError(0.01, 0.03))
# [noise-end]

# [noisy-values]
# split=0: each observable carried backward through its own light cone.
# split=1: one density matrix carried forward for all of them, then a trace
# per observable. The doubled-bond estimate tells how much the truncation to
# max_bond_dimension moved each value.
for max_bond_dimension in (8, 16):
    surrogate = HSMPO(ansatz, max_bond_dimension=max_bond_dimension)
    for split in (0.0, 1.0):
        noisy_values, errors = surrogate.noisy_expectation(
            observable=observables,
            noise=noise,
            method=NoiseMPO(split=split, error_estimate="doubled_bond"),
            return_error=True,
        )
        print(
            f"bond {max_bond_dimension:2d}, split={split}: "
            f"largest truncation error {errors.max():.1e}"
        )
# [noisy-values-end]

# [noisy-gradients]
noisy_gradients = hsmpo.noisy_gradient(observable=observables, noise=noise)

# The derivative of every observable with respect to the angle of the ZZ
# coupling, which every CNOT shares: one column of the Jacobian of a fit.
events = noise.events(ansatz.circuit)
coherent_events = [
    index for index, event in enumerate(events) if isinstance(event, CoherentRotation)
]
zz_angle_column = np.array(
    [
        sum(gradient.event_derivatives.get(index, 0.0) for index in coherent_events)
        for gradient in noisy_gradients
    ]
)
for observable, derivative in zip(observables, zz_angle_column):
    print(f"d<{observable}>/d(ZZ angle) = {derivative:+.4f}")
# [noisy-gradients-end]
