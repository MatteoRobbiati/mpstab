"""copy_circuit: the copy deepcopy would give, faster for standard gates."""

import copy

import numpy as np
from qibo import Circuit, gates

from mpstab.models.utils import copy_circuit


def _circuit():
    circuit = Circuit(3)
    shared = gates.RX(0, theta=0.3)
    circuit.add([shared, gates.CNOT(0, 1), shared])
    circuit.add([gates.RZZ(1, 2, 0.5, trainable=False), gates.S(2), gates.T(1)])
    return circuit


def test_copy_matches_deepcopy():
    circuit = _circuit()
    for copied in (copy.deepcopy(circuit), copy_circuit(circuit)):
        assert copied.queue[0] is copied.queue[2]  # a gate queued twice
        assert all(a is not b for a, b in zip(copied.queue, circuit.queue))
        np.testing.assert_allclose(copied.unitary(), circuit.unitary())
        copied.set_parameters([1.0, 1.0])
        assert circuit.get_parameters() == [(0.3,), (0.3,)]
        assert copied.queue[3].parameters == (0.5,)


def test_measurements_fall_back_to_deepcopy():
    circuit = Circuit(2)
    circuit.add([gates.H(0), gates.M(0, 1)])
    copied = copy_circuit(circuit)
    assert len(copied.measurements) == 1
    assert copied.measurements[0] is not circuit.measurements[0]
