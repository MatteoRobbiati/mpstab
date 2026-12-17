"""Pure-Python tensor-network engine."""

from __future__ import annotations

from typing import Any

import numpy as np

from mpstab.engines.tensor_networks.abstract import TensorNetworkEngine
from mpstab.engines.tensor_networks.native.circuit_mps import CircuitMPS
from mpstab.engines.tensor_networks.native.operators.observables import PauliMPO


class NativeTensorNetworkEngine(TensorNetworkEngine):
    """
    MPS evolution and expectation values on the in-package tensor network.

    A pure-Python example of the :class:`TensorNetworkEngine` interface, written
    to be read rather than to be fast: use
    :class:`~mpstab.engines.QuimbEngine` for real workloads.

    Its states are in Vidal form, not the mixed canonical site arrays the
    shared algorithms of :class:`TensorNetworkEngine` run on, so it provides no
    site view and overrides the state-side algorithms with its own. Operator
    conjugation, and so the whole head/tail split of
    :class:`~mpstab.evolutors.hqsmpo.HQSMPO`, transition amplitudes and the
    density matrices of :class:`~mpstab.models.noise.NoiseMPO` need an engine
    with a site view, such as :class:`~mpstab.engines.QuimbEngine`; noisy
    expectation values run here with
    :class:`~mpstab.models.noise.MonteCarloNoiseSampling`.
    """

    def build_circuit_mps(
        self,
        n: int,
        initial_state_circuit: Any,
        max_bond_dimension: int | None = None,
    ):
        """
        Build a :class:`CircuitMPS` in the product state a qibo circuit of
        one-qubit gates prepares, simulating each qubit on its own.

        Because the preparation circuit has no entangling gates, its state is a
        product of one-qubit states: the light cone of each qubit is a tiny
        one-qubit circuit whose state vector is that qubit's amplitudes.

        Args:
            n: number of qubits.
            initial_state_circuit: qibo circuit of one-qubit gates.
            max_bond_dimension: bond cap the returned state applies at every
                SVD, or ``None`` for no cap.

        Returns:
            The :class:`CircuitMPS` of the prepared product state.
        """
        amplitudes = []
        for qubit in range(n):
            light_circuit, _ = initial_state_circuit.light_cone(qubit)
            amplitudes.append(light_circuit().state())
        return CircuitMPS(
            n=n,
            initial_state=np.array(amplitudes),
            max_bond_dimension=max_bond_dimension,
        )

    def pauli_mpo(self, pauli_string: str | object):
        """
        Build the :class:`PauliMPO` for a Pauli string.

        Args:
            pauli_string: the Pauli string, as text (e.g. ``"XZI"``) or a
                :class:`~mpstab.engines.stabilizers.native.pauli_string.Pauli`.

        Returns:
            The bond-dimension-1 MPO of the string.
        """
        return PauliMPO(pauli_string)

    def expval(self, state_circuit: CircuitMPS, operator: PauliMPO):
        """
        Expectation value of ``operator`` on ``state_circuit``.

        Args:
            state_circuit: the state.
            operator: the observable, as an MPO over every qubit.

        Returns:
            The real expectation value ``<psi| operator |psi>``.
        """
        return state_circuit.expval(operator)

    def pauli_rot(
        self,
        state_circuit: CircuitMPS,
        generator: str,
        angle: float,
        max_bond_dimension: int,
    ):
        """
        Apply ``exp(-i angle/2 generator)`` to the state.

        The bond cap comes from the :class:`CircuitMPS` itself, set at
        construction, so ``max_bond_dimension`` is ignored here.

        Args:
            state_circuit: the state, updated in place.
            generator: the Pauli string generating the rotation.
            angle: the rotation angle.
            max_bond_dimension: ignored; see above.

        Returns:
            ``None``; the state is modified in place.
        """
        return state_circuit.pauli_rot(generator, angle)

    def squared_norm(self, state_circuit: CircuitMPS) -> float:
        """
        ``<psi|psi>``, the expectation value of the identity.

        Args:
            state_circuit: the state.

        Returns:
            The squared norm, as a float.
        """
        identity = PauliMPO("I" * state_circuit.n_qubits)
        return float(np.real(state_circuit.expval(identity)))
