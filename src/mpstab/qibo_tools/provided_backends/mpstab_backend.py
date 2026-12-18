"""The qibo backend that evaluates circuits through an HSMPO."""

import numpy as np
from qibo import Circuit
from qibo.backends import NumpyBackend
from qibo.config import raise_error
from qibo.result import MeasurementOutcomes

from mpstab.engines import StabilizersEngine, TensorNetworkEngine
from mpstab.evolutors.hsmpo import HSMPO
from mpstab.evolutors.sampling import (
    BASIS_CHANGES,
    announce_shot_noise,
    sample_in_basis,
)
from mpstab.randomness import random_generator

#: The most measured qubits whose outcomes fit a 64-bit signed integer, with
#: one bit to spare for qibo's arithmetic on them.
MAX_INT64_QUBITS = 62


class MPStabBackend(NumpyBackend):
    """
    Qibo backend backed by the hybrid stabilizer-MPO surrogate.

    Expectation values of symbolic Hamiltonians, exact or from shots, and the
    measurements of a circuit go through an :class:`~mpstab.HSMPO`:
    ``circuit(nshots=...)`` returns qibo's ``MeasurementOutcomes``, drawn by
    mpstab's exact sampler. A circuit without measurements, or with
    collapsing measurements, noise channels, an initial state or a density
    matrix, runs on numpy's dense simulator, as on qibo's ``NumpyBackend``.

    Example:
        .. code-block:: python

            from qibo import Circuit, gates
            from mpstab.qibo_tools.provided_backends import MPStabBackend

            circuit = Circuit(3)
            circuit.add(gates.H(0))
            circuit.add(gates.CNOT(0, 1))
            circuit.add(gates.RX(2, theta=0.3))
            circuit.add(gates.M(0, 1, 2, basis=["Z", "Z", "Y"]))
            result = MPStabBackend().execute_circuit(circuit, nshots=1000)
            result.frequencies()
    """

    def __init__(
        self,
        stab_engine: StabilizersEngine = None,
        tn_engine: TensorNetworkEngine = None,
    ):
        """
        Args:
            stab_engine: stabilizers engine, ``StimEngine`` by default.
            tn_engine: tensor-network engine, ``QuimbEngine`` by default.
        """
        super().__init__()
        self.name = "mpstab"
        self.stab_engine = stab_engine
        self.tn_engine = tn_engine
        # The generator of the measurement shots after set_seed(seed); None
        # draws them from mpstab's shared generator.
        self._shots_generator = None

    def set_seed(self, seed: int | None) -> None:
        """
        Seed numpy's global generator, as every qibo backend does, and the
        generator that draws this backend's measurement shots.

        Args:
            seed: the seed. ``None`` draws the shots from mpstab's shared
                generator again (:func:`mpstab.set_seed`).
        """
        super().set_seed(seed)
        self._shots_generator = None if seed is None else np.random.default_rng(seed)

    def execute_circuit(self, circuit, initial_state=None, nshots: int = 1000):
        """
        Run ``circuit``, sampling its measurements from an HSMPO.

        Each measured qubit is measured in the basis its measurement gate names
        (``X``, ``Y`` or ``Z``): the basis rotation qibo puts before the
        measurement is replaced, where it stands, by its Clifford gates, so it
        joins the HSMPO's Clifford part. All qubits are then sampled exactly
        (:func:`~mpstab.evolutors.sampling.sample_in_basis`), the measured ones
        kept, and the measurement gates' bit-flip noise applied.

        Args:
            circuit: the qibo circuit.
            initial_state: an initial state, for numpy's dense simulator.
            nshots: number of shots.

        Returns:
            qibo's ``MeasurementOutcomes`` for a circuit with measurements, also
            stored as the circuit's final state; what ``NumpyBackend`` returns
            for the circuits it runs.

        Raises:
            NotImplementedError: on a measurement basis other than ``X``,
                ``Y`` and ``Z``.
        """
        if (
            not circuit.measurements
            or initial_state is not None
            or circuit.density_matrix
            or circuit.repeated_execution
            or circuit.accelerators
        ):
            return super().execute_circuit(circuit, initial_state, nshots)

        hsmpo = HSMPO(
            ansatz=measured_unitary(circuit),
            stab_engine=self.stab_engine,
            tn_engine=self.tn_engine,
        )
        generator = (
            random_generator()
            if self._shots_generator is None
            else self._shots_generator
        )
        outcomes, _ = sample_in_basis(hsmpo, "Z" * circuit.nqubits, nshots, generator)

        measured_qubits = [
            qubit
            for measurement in circuit.measurements
            for qubit in measurement.target_qubits
        ]
        samples = outcomes[:, measured_qubits].astype(np.int64)
        flip_probabilities = [
            [
                measurement.bitflip_map[outcome][qubit]
                for measurement in circuit.measurements
                for qubit in measurement.target_qubits
            ]
            for outcome in (0, 1)
        ]
        if np.any(flip_probabilities):
            samples = self.apply_bitflips(
                samples, self.cast(flip_probabilities, dtype=self.float64)
            )
        circuit._final_state = MeasurementOutcomes(
            circuit.measurements, backend=self, samples=samples, nshots=nshots
        )
        return circuit._final_state

    def execute_circuits(
        self, circuits, initial_states=None, nshots: int = 1000, processes=None
    ) -> list:
        """
        Run several circuits, one after the other, through
        :meth:`execute_circuit`.

        qibo runs them on parallel threads, which would share the shots'
        generator and draw different shots at every run.

        Args:
            circuits: the qibo circuits.
            initial_states: one initial state per circuit, or one for all.
            nshots: number of shots per circuit.
            processes: ignored.

        Returns:
            One result per circuit, in order.
        """
        if not isinstance(initial_states, (list, tuple)):
            initial_states = [initial_states] * len(circuits)
        return [
            self.execute_circuit(circuit, state, nshots)
            for circuit, state in zip(circuits, initial_states)
        ]

    def samples_to_decimal(self, samples, nqubits: int) -> np.ndarray:
        """
        Each binary sample as an integer, qubit 0 the most significant bit.

        qibo's backends compute these in 32-bit integers, which overflow past
        31 measured qubits; an HSMPO measures many more. Up to 62 qubits the
        integers are 64-bit, beyond that Python integers, exact at any size.

        Args:
            samples: ``(nshots, nqubits)`` array of 0/1 outcomes.
            nqubits: number of measured qubits.

        Returns:
            One integer per sample.
        """
        samples = np.asarray(samples)
        dtype = np.int64 if nqubits <= MAX_INT64_QUBITS else object
        weights = np.array(
            [1 << (nqubits - 1 - position) for position in range(nqubits)],
            dtype=dtype,
        )
        return samples.astype(dtype) @ weights

    def samples_to_binary(self, samples, nqubits: int) -> np.ndarray:
        """
        Each integer sample as its ``nqubits`` bits, qubit 0 the most
        significant, exact for any number of qubits (see
        :meth:`samples_to_decimal`).

        Args:
            samples: one integer per sample.
            nqubits: number of measured qubits.

        Returns:
            ``(nshots, nqubits)`` array of 0/1 outcomes.
        """
        samples = np.asarray(samples)
        dtype = np.int64 if nqubits <= MAX_INT64_QUBITS else object
        shifts = np.arange(nqubits - 1, -1, -1).astype(dtype)
        return ((samples.astype(dtype)[:, None] >> shifts) % 2).astype(np.int64)

    def exp_value_observable_symbolic_from_samples(self, circuit, *args, **kwargs):
        """
        Expectation value of a symbolic Hamiltonian from measurement shots,
        as qibo computes it: each group of terms that qibo measures together
        is sampled by :meth:`execute_circuit`.

        Announces the shot noise on the ``mpstab`` logger, as
        :meth:`~mpstab.HSMPO.expectation` does.
        """
        nshots = kwargs["nshots"] if "nshots" in kwargs else args[-1]
        announce_shot_noise(nshots)
        return super().exp_value_observable_symbolic_from_samples(
            circuit, *args, **kwargs
        )

    def exp_value_observable_symbolic(
        self, circuit, operators_list, sites_list, coeffs_list, nqubits
    ):
        """
        Expectation value of a symbolic Hamiltonian on ``circuit``, via an HSMPO.

        Args:
            circuit: the qibo circuit to evaluate.
            operators_list: Pauli labels per term, e.g. ``["XYZ", "XYZ"]``.
            sites_list: the qubits each term's operators act on, e.g.
                ``[(1, 2, 3), (1, 2, 3)]``. Within a term they must be distinct.
            coeffs_list: one coefficient per term.
            nqubits: circuit width.

        Returns:
            The expectation value of the Hamiltonian.
        """
        terms = {}
        for coefficient, operators, sites in zip(
            coeffs_list, operators_list, sites_list
        ):
            labels = ["I"] * nqubits
            for label, qubit in zip(operators, sites):
                labels[qubit] = label
            pauli = "".join(labels)
            terms[pauli] = terms.get(pauli, 0.0) + complex(coefficient).real

        surrogate = HSMPO(
            ansatz=circuit, stab_engine=self.stab_engine, tn_engine=self.tn_engine
        )
        return surrogate.expectation(terms)


def measured_unitary(circuit: Circuit) -> Circuit:
    """
    The gates of a measured circuit, with each measurement's basis rotation
    replaced, where it stands, by Clifford gates, and the measurements dropped.

    A measured circuit is then sampled in the computational basis. qibo
    rotates a ``Y`` measurement with a generic ``Unitary`` gate, which the
    Clifford part of an HSMPO cannot hold: here it becomes ``S^dag`` then
    ``H``, and an ``X`` measurement's rotation is ``H``.

    Args:
        circuit: a qibo circuit with measurement gates.

    Returns:
        A new circuit, as wide as ``circuit``.

    Raises:
        NotImplementedError: on a measurement basis other than ``X``, ``Y``
            and ``Z``.
    """
    replacements = {}
    for measurement in circuit.measurements:
        letters = dict(zip(measurement.target_qubits, measurement.init_kwargs["basis"]))
        for letter in letters.values():
            if letter not in BASIS_CHANGES:
                raise_error(
                    NotImplementedError,
                    f"mpstab measures in the X, Y or Z basis, not in {letter}'s.",
                )
        for rotation in measurement.basis:
            qubit = rotation.target_qubits[0]
            replacements[id(rotation)] = [
                gate(qubit) for gate in BASIS_CHANGES[letters[qubit]]
            ]
    unitary = Circuit(circuit.nqubits)
    for gate in circuit.queue:
        if id(gate) in replacements:
            unitary.add(replacements[id(gate)])
        elif gate.name != "measure":
            unitary.add(gate)
    return unitary


class MetaBackend:
    """Backend loader qibo calls to obtain an mpstab backend."""

    @staticmethod
    def load(backend_name: str = "mpstab", **kwargs):
        """
        Build an :class:`MPStabBackend`.

        Args:
            backend_name: must be ``"mpstab"``.
            stab_engine: stabilizers engine, ``StimEngine`` by default.
            tn_engine: tensor-network engine, ``QuimbEngine`` by default.

        Raises:
            ValueError: if ``backend_name`` is anything else.
        """
        if backend_name != "mpstab":
            raise_error(
                ValueError, f"Backend {backend_name} is not supported. Use 'mpstab'."
            )

        return MPStabBackend(
            stab_engine=kwargs.get("stab_engine"), tn_engine=kwargs.get("tn_engine")
        )

    def list_available(self) -> dict:
        """The backends this loader can provide."""
        return {"mpstab": True}
