"""Pull noise events into the Clifford frame of an HSMPO surrogate.

A Pauli fault ``E`` after Clifford prefix ``C`` is the dressed fault
``E' = C^dag E C`` at the same point of the dressed-rotation chain. Moving it
through every later dressed rotation and the Clifford remainder to the
observable leaves the tableau untouched: it only flips the sign of the angle
of each later rotation whose generator anticommutes with ``E'``, and the sign
of the dressed observable if that anticommutes too. A coherent rotation is
dressed exactly like a magic gate and joins the chain.

A general channel ``sum_{A, B} chi[A, B] A rho B`` splits into its diagonal,
a Pauli channel compiled as above, and pairs ``(A, B)`` of its off-diagonal
entries, the coherences. A coherence acts on the ket with ``A'`` and on the
bra with ``B'``, so it flips the ket's and the bra's rotation signs
differently and contributes a transition amplitude between the two.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, NamedTuple, Sequence

import numpy as np
from scipy import sparse

from mpstab.gates import gate_angle, gate_generator, is_magic_gate
from mpstab.models.noise.events import (
    CoherentRotation,
    KrausChannel,
    NoiseEvent,
    PauliChannel,
)
from mpstab.pauli import (
    _anticommuting,
    _symplectic,
    anticommutation,
    pauli_light_cone,
    validate_pauli_string,
)

if TYPE_CHECKING:
    from mpstab.evolutors.hsmpo import HSMPO


@dataclass
class CompiledNoise:
    """
    A noisy circuit in the Clifford frame of an HSMPO surrogate.

    Build it with :func:`compile_noise`. Each location is one
    :class:`~mpstab.models.noise.PauliChannel` or
    :class:`~mpstab.models.noise.events.KrausChannel`. Each fault is a non-identity
    Pauli of a location with nonzero probability: a term of the Pauli channel,
    or a diagonal entry of the Kraus channel's process matrix. Each coherence
    is a pair of distinct Paulis with a nonzero off-diagonal entry, stored
    once for the pair. Both are stored in location order.

    Attributes:
        hsmpo: the surrogate supplying the engines and the initial MPS. It is
            only read from, never modified.
        generators: dressed generators of the rotation chain: the magic gates
            and the coherent rotations, in circuit order.
        angles: signed angle of each rotation, shape ``(R,)``.
        fault_paulis: dressed Pauli of each fault, unsigned, length ``F``.
        fault_probs: probability of each fault, shape ``(F,)``.
        fault_location: location index of each fault, shape ``(F,)``,
            nondecreasing.
        location_probs: probability that each location faults at all, shape
            ``(L,)``.
        flips: boolean ``(F, R)`` matrix, ``True`` where a fault flips the sign
            of a rotation's angle.
        coherence_ket: dressed Pauli ``A'`` of each coherence, unsigned, length
            ``C``; the identity string where ``A`` is the identity.
        coherence_bra: dressed Pauli ``B'`` of each coherence, likewise.
        coherence_weights: complex ``chi[A, B]`` of each coherence, times the
            dressing signs of ``A'`` and ``B'``, shape ``(C,)``. The pair
            ``(B, A)`` has the conjugate weight.
        coherence_location: location index of each coherence, shape ``(C,)``,
            nondecreasing.
        ket_flips: boolean ``(C, R)`` matrix: the rotations ``A'`` flips.
        bra_flips: boolean ``(C, R)`` matrix: the rotations ``B'`` flips.
        location_position: rotations applied before each location, shape
            ``(L,)``, nondecreasing.
        location_event: index, in the events given to :func:`compile_noise`,
            of the event each location comes from, shape ``(L,)``.
        rotation_gate_index: index, in ``ansatz.circuit.queue``, of the magic
            gate each rotation comes from, or ``-1`` for a coherent error,
            shape ``(R,)``.
        rotation_event_index: index, in the events given to
            :func:`compile_noise`, of the coherent error each rotation comes
            from, or ``-1`` for a magic gate, shape ``(R,)``.
        rotation_dressing_sign: sign the Clifford frame puts on each
            rotation's angle, shape ``(R,)``: ``angles =
            rotation_dressing_sign * gate angle``.
        fault_labels: each fault's Pauli on its event's qubits, as the event
            names it: a key of ``PauliChannel.probs``, or the ``A`` of a
            diagonal entry ``KrausChannel.chi[A, A]``; length ``F``.
        coherence_labels: each coherence's ``(A, B)`` on its event's qubits,
            the key of ``KrausChannel.chi``; length ``C``.
        coherence_dressing_signs: product of the dressing signs of ``A'`` and
            ``B'``, so that ``coherence_weights = coherence_dressing_signs *
            chi[A, B]``, shape ``(C,)``.
    """

    hsmpo: HSMPO
    generators: list[str]
    angles: np.ndarray
    fault_paulis: list[str]
    fault_probs: np.ndarray
    fault_location: np.ndarray
    location_probs: np.ndarray
    flips: np.ndarray
    coherence_ket: list[str]
    coherence_bra: list[str]
    coherence_weights: np.ndarray
    coherence_location: np.ndarray
    ket_flips: np.ndarray
    bra_flips: np.ndarray
    location_position: np.ndarray
    location_event: np.ndarray
    rotation_gate_index: np.ndarray
    rotation_event_index: np.ndarray
    rotation_dressing_sign: np.ndarray
    fault_labels: list[str]
    coherence_labels: list[tuple[str, str]]
    coherence_dressing_signs: np.ndarray

    @property
    def nqubits(self) -> int:
        """Width of the circuit."""
        return self.hsmpo.nqubits

    @property
    def coherence_mass(self) -> np.ndarray:
        """
        Total ``|chi|`` of the coherences of each location, both orientations
        counted, shape ``(L,)``.
        """
        return np.bincount(
            self.coherence_location,
            weights=2 * np.abs(self.coherence_weights),
            minlength=len(self.location_probs),
        )

    def dress_observable(self, pauli: str):
        """
        Dress a Pauli observable with the full Clifford circuit.

        Args:
            pauli: full-width Pauli string.

        Returns:
            The dressed string and its sign, as
            :meth:`~mpstab.engines.StabilizersEngine.backpropagate` returns them.
        """
        return self.dress_observables([pauli])[0]

    def dress_observables(self, paulis: Sequence[str]) -> list:
        """:meth:`dress_observable` for many terms, sharing the engine's work."""
        return self.hsmpo.stab_engine.backpropagate_many(
            list(paulis), self.hsmpo.clifford_circuit
        )

    def observable_flips(self, dressed_paulis: Sequence[str]) -> np.ndarray:
        """
        Which faults flip the sign of each dressed observable term.

        Args:
            dressed_paulis: dressed observable terms, from
                :meth:`dress_observable`.

        Returns:
            Boolean ``(F, len(dressed_paulis))`` matrix.
        """
        return anticommutation(self.fault_paulis, list(dressed_paulis), self.nqubits)

    def restricted_to(self, dressed_paulis: Sequence[str]) -> CompiledNoise:
        """
        The same noisy circuit, reduced to what can affect an observable.

        Rotations outside the observable's light cone
        (:func:`~mpstab.pauli.pauli_light_cone`) are dropped. A fault that then
        flips no remaining rotation and commutes with the observable terms
        leaves every
        expectation value unchanged, so it is folded into its location's
        no-fault probability, and locations left with nothing are dropped.

        A location with coherences is dropped whole when all its Paulis pass
        the same test: the channel then commutes through to the observable,
        where trace preservation makes it the identity. Otherwise its Paulis
        spread the observable, so they join the light cone, which may keep
        more rotations and locations; this is repeated until nothing changes.
        Every step is exact for this observable.

        Args:
            dressed_paulis: dressed observable terms, from
                :meth:`dress_observable`.

        Returns:
            A new :class:`CompiledNoise`; this one is left untouched.
        """
        dressed_paulis = list(dressed_paulis)
        if len(self.coherence_weights):
            kept_rotations, kept_fault_mask, kept_coherence_mask = self._causal_cone(
                dressed_paulis
            )
        else:
            kept_rotations = pauli_light_cone(
                self.generators, dressed_paulis, self.nqubits
            )
            kept_fault_mask = self.flips[:, kept_rotations].any(
                axis=1
            ) | self.observable_flips(dressed_paulis).any(axis=1)
            kept_coherence_mask = np.zeros(0, dtype=bool)

        return self._restricted(kept_rotations, kept_fault_mask, kept_coherence_mask)

    def fold_observable_faults(
        self, dressed_paulis: Sequence[str]
    ) -> tuple[CompiledNoise, np.ndarray]:
        """
        Integrate out the locations whose faults only flip observable signs.

        A fault that flips no rotation, and commutes with the Paulis of every
        later coherence, moves unchanged to the observable, where it multiplies
        each term it anticommutes with by ``-1``. A location all of whose faults
        are of this kind, and which has no coherences, therefore multiplies
        term ``t`` by ``1 - 2 q_t``, with ``q_t`` the summed probability of its
        faults anticommuting with it, whatever the other locations do. Those
        locations are removed and their factors returned, to multiply the
        coefficients with, as :meth:`~mpstab.models.noise.NoiseModel.readout_maps`
        does for readout errors. A location mixing such faults with others is
        left as it is. This is exact.

        Args:
            dressed_paulis: dressed observable terms, from
                :meth:`dress_observable`.

        Returns:
            ``(compiled, factors)``: a new :class:`CompiledNoise` without those
            locations, and the product of their factors for each term, shape
            ``(len(dressed_paulis),)``.

        Example::

            from qibo import Circuit, gates
            from mpstab import HSMPO
            from mpstab.models.noise.compile import compile_noise
            from mpstab.models.noise.events import PauliChannel

            circuit = Circuit(1)
            circuit.add(gates.RY(0, theta=0.4))
            # After the last rotation, a bit flip only flips the sign of Z.
            events = [PauliChannel(after_gate=0, qubits=(0,), probs={"X": 0.1})]
            compiled = compile_noise(HSMPO(circuit), events)
            dressed = [pauli for pauli, _ in compiled.dress_observables(["Z"])]
            folded, factors = compiled.fold_observable_faults(dressed)
            print(len(folded.fault_probs), factors)  # 0 [0.8]
        """
        dressed_paulis = list(dressed_paulis)
        n_locations = len(self.location_probs)
        fault_moves_to_observable = ~self.flips.any(axis=1)
        if len(self.coherence_weights):
            coherence_after_fault = (
                self.coherence_location[None, :] > self.fault_location[:, None]
            )
            fault_anticommutes_with_coherence = anticommutation(
                self.fault_paulis, self.coherence_ket, self.nqubits
            ) | anticommutation(self.fault_paulis, self.coherence_bra, self.nqubits)
            fault_moves_to_observable &= ~(
                fault_anticommutes_with_coherence & coherence_after_fault
            ).any(axis=1)

        location_not_foldable = np.zeros(n_locations, dtype=bool)
        location_not_foldable[self.fault_location[~fault_moves_to_observable]] = True
        location_not_foldable[self.coherence_location] = True
        fault_is_folded = ~location_not_foldable[self.fault_location]

        # anticommuting_probability[location, term]: q_t of that location.
        anticommuting_probability = np.zeros((n_locations, len(dressed_paulis)))
        np.add.at(
            anticommuting_probability,
            self.fault_location[fault_is_folded],
            self.fault_probs[fault_is_folded, None]
            * self.observable_flips(dressed_paulis)[fault_is_folded],
        )
        factors = np.prod(
            1.0 - 2.0 * anticommuting_probability[~location_not_foldable], axis=0
        )
        reduced_compiled = self._restricted(
            np.arange(len(self.generators)),
            ~fault_is_folded,
            np.ones(len(self.coherence_weights), dtype=bool),
        )
        return reduced_compiled, factors

    def _restricted(
        self, kept_rotations, kept_fault_mask, kept_coherence_mask
    ) -> CompiledNoise:
        """
        The same circuit with only the rotations ``kept_rotations`` (indices),
        the faults and coherences marked in the masks ``kept_fault_mask`` and
        ``kept_coherence_mask``, and the locations those leave, renumbered.
        """
        kept_locations = np.union1d(
            self.fault_location[kept_fault_mask],
            self.coherence_location[kept_coherence_mask],
        )
        new_fault_location = np.searchsorted(
            kept_locations, self.fault_location[kept_fault_mask]
        )
        kept_fault_probs = self.fault_probs[kept_fault_mask]

        def kept_items(items, mask):
            return [item for item, is_kept in zip(items, mask) if is_kept]

        return replace(
            self,
            generators=[self.generators[index] for index in kept_rotations],
            angles=self.angles[kept_rotations],
            fault_paulis=kept_items(self.fault_paulis, kept_fault_mask),
            fault_probs=kept_fault_probs,
            fault_location=new_fault_location,
            location_probs=np.bincount(
                new_fault_location,
                weights=kept_fault_probs,
                minlength=len(kept_locations),
            ),
            flips=self.flips[kept_fault_mask][:, kept_rotations],
            coherence_ket=kept_items(self.coherence_ket, kept_coherence_mask),
            coherence_bra=kept_items(self.coherence_bra, kept_coherence_mask),
            coherence_weights=self.coherence_weights[kept_coherence_mask],
            coherence_location=np.searchsorted(
                kept_locations, self.coherence_location[kept_coherence_mask]
            ),
            ket_flips=self.ket_flips[kept_coherence_mask][:, kept_rotations],
            bra_flips=self.bra_flips[kept_coherence_mask][:, kept_rotations],
            location_position=np.searchsorted(
                kept_rotations, self.location_position[kept_locations]
            ),
            location_event=self.location_event[kept_locations],
            rotation_gate_index=self.rotation_gate_index[kept_rotations],
            rotation_event_index=self.rotation_event_index[kept_rotations],
            rotation_dressing_sign=self.rotation_dressing_sign[kept_rotations],
            fault_labels=kept_items(self.fault_labels, kept_fault_mask),
            coherence_labels=kept_items(self.coherence_labels, kept_coherence_mask),
            coherence_dressing_signs=self.coherence_dressing_signs[kept_coherence_mask],
        )

    def _causal_cone(self, dressed_paulis: list[str]):
        """
        Walk the chain backwards from the observable, growing the set ``S`` of
        Paulis its Heisenberg-evolved form is made of:

        - a rotation is kept if it anticommutes with ``S``, and joins it;
        - a fault is relevant if it anticommutes with ``S``;
        - a location with coherences is active if any of its Paulis does, and
          then its coherences' Paulis join ``S``, as ``B O A`` spreads ``O``.

        Returns ``(kept_rotations, kept_fault_mask, kept_coherence_mask)``:
        the kept rotations as indices, the relevant faults and the coherences
        of active locations as boolean masks.
        """
        n_qubits = self.nqubits
        cone = _PauliSet(n_qubits)
        cone.add(*_symplectic(dressed_paulis, n_qubits))
        generator_x, generator_z = _symplectic(self.generators, n_qubits)
        fault_x, fault_z = _symplectic(self.fault_paulis, n_qubits)
        ket_x, ket_z = _symplectic(self.coherence_ket, n_qubits)
        bra_x, bra_z = _symplectic(self.coherence_bra, n_qubits)

        n_locations = len(self.location_probs)
        fault_starts = np.searchsorted(self.fault_location, np.arange(n_locations + 1))
        coherence_starts = np.searchsorted(
            self.coherence_location, np.arange(n_locations + 1)
        )
        kept_rotation_mask = np.zeros(len(self.generators), dtype=bool)
        kept_fault_mask = np.zeros(len(self.fault_paulis), dtype=bool)
        kept_coherence_mask = np.zeros(len(self.coherence_weights), dtype=bool)

        location = n_locations - 1
        for position in range(len(self.generators), -1, -1):
            # The locations right after the first ``position`` rotations.
            while location >= 0 and self.location_position[location] == position:
                faults = slice(fault_starts[location], fault_starts[location + 1])
                coherences = slice(
                    coherence_starts[location], coherence_starts[location + 1]
                )
                kept_fault_mask[faults] = cone.anticommutes(
                    fault_x[faults], fault_z[faults]
                )
                if coherences.stop > coherences.start and (
                    kept_fault_mask[faults].any()
                    or cone.anticommutes(ket_x[coherences], ket_z[coherences]).any()
                    or cone.anticommutes(bra_x[coherences], bra_z[coherences]).any()
                ):
                    kept_coherence_mask[coherences] = True
                    cone.add(ket_x[coherences], ket_z[coherences])
                    cone.add(bra_x[coherences], bra_z[coherences])
                location -= 1
            # Then the rotation before them.
            rotation = slice(position - 1, position)
            if (
                position > 0
                and cone.anticommutes(generator_x[rotation], generator_z[rotation])[0]
            ):
                kept_rotation_mask[rotation] = True
                cone.add(generator_x[rotation], generator_z[rotation])
        return np.flatnonzero(kept_rotation_mask), kept_fault_mask, kept_coherence_mask


class _PauliSet:
    """
    A growing set of Pauli strings in symplectic form, for anticommutation tests.

    The strings come from :func:`~mpstab.pauli._symplectic`, dense or, from
    64 qubits on, sparse; the set itself is stored dense.
    """

    def __init__(self, nqubits: int):
        self.x = np.zeros((16, nqubits))
        self.z = np.zeros((16, nqubits))
        self.size = 0

    def add(self, x, z):
        if sparse.issparse(x):
            x, z = x.toarray(), z.toarray()
        keep = x.any(axis=1) | z.any(axis=1)
        x, z = x[keep], z[keep]
        while self.size + x.shape[0] > self.x.shape[0]:
            self.x = np.vstack([self.x, np.zeros_like(self.x)])
            self.z = np.vstack([self.z, np.zeros_like(self.z)])
        self.x[self.size : self.size + x.shape[0]] = x
        self.z[self.size : self.size + z.shape[0]] = z
        self.size += x.shape[0]

    def anticommutes(self, x, z) -> np.ndarray:
        """Whether each of the given strings anticommutes with any in the set."""
        if self.size == 0 or x.shape[0] == 0:
            return np.zeros(x.shape[0], dtype=bool)
        return _anticommuting(x, z, self.x[: self.size], self.z[: self.size]).any(1)


class _RotationRecord(NamedTuple):
    """A rotation of the chain, before dressing."""

    dress_index: int  # its generator's index in the strings to dress
    angle: float
    gate_index: int  # in ansatz.circuit.queue, or -1 for a coherent error
    event_index: int  # in the events, or -1 for a magic gate


class _FaultRecord(NamedTuple):
    """A fault, before dressing."""

    dress_index: int
    probability: float
    location: int
    position: int  # rotations before it
    label: str


class _CoherenceRecord(NamedTuple):
    """A coherence ``(A, B)``, before dressing."""

    ket_dress_index: int
    bra_dress_index: int
    weight: complex  # chi[A, B]
    location: int
    position: int  # rotations before it
    labels: tuple[str, str]


def compile_noise(
    hsmpo: HSMPO,
    events: Sequence[NoiseEvent],
    keep_zero_probabilities: bool = False,
) -> CompiledNoise:
    """
    Dress the noise events of a circuit with its Clifford frame.

    The stabilizers engine dresses every magic gate, coherent rotation and
    Pauli fault with the Clifford gates before its own position, in one call
    (:meth:`~mpstab.engines.StabilizersEngine.backpropagate_at`), and the flip
    matrix then follows from the symplectic form in one matrix product.

    Args:
        hsmpo: surrogate of the noiseless circuit. Its ``ansatz.circuit.queue``
            is what ``after_gate`` indexes. It may be built with
            :meth:`~mpstab.HSMPO.rotations_only`.
        events: the noise, as :class:`~mpstab.models.noise.PauliChannel`,
            :class:`~mpstab.models.noise.CoherentRotation` and
            :class:`~mpstab.models.noise.events.KrausChannel` events.
        keep_zero_probabilities: keep the faults of zero probability, which
            are dropped by default since they change no value. A gradient
            needs them for the derivative with respect to those
            probabilities; they cost as much as any other fault.

    Returns:
        The :class:`CompiledNoise`.

    Raises:
        NotImplementedError: on an event type this function does not know.
        ValueError: on an ``after_gate`` outside the circuit, or an ansatz whose
            own partitioning does not follow its circuit queue
            (``FloquetAnsatz``).

    Example::

        from qibo import Circuit, gates
        from mpstab import HSMPO
        from mpstab.models.noise.compile import compile_noise
        from mpstab.models.noise.events import PauliChannel

        circuit = Circuit(2)
        circuit.add(gates.H(0))
        circuit.add(gates.RZ(0, theta=0.3))
        circuit.add(gates.CNOT(0, 1))
        # A bit flip between the H and the RZ anticommutes with the RZ.
        events = [PauliChannel(after_gate=0, qubits=(0,), probs={"X": 0.01})]
        compiled = compile_noise(HSMPO(circuit), events)
        print(compiled.generators, compiled.flips)  # ['XI'] [[ True]]
    """
    nqubits = hsmpo.nqubits
    queue = hsmpo.ansatz.circuit.queue

    by_gate = defaultdict(list)
    for event_index, event in enumerate(events):
        if not isinstance(event, (PauliChannel, CoherentRotation, KrausChannel)):
            raise NotImplementedError(
                f"{type(event).__name__} is not supported: compile_noise handles "
                "PauliChannel, CoherentRotation and KrausChannel."
            )
        if not -1 <= event.after_gate < len(queue):
            raise ValueError(
                f"{event} follows gate {event.after_gate}, but the circuit has "
                f"gates 0 to {len(queue) - 1} (-1 for the initial state)."
            )
        if isinstance(event, CoherentRotation):
            validate_pauli_string(event.generator, nqubits)
        by_gate[event.after_gate].append((event_index, event))

    # Everything to dress, as (pauli, number of Clifford gates before it).
    to_dress, breakpoints = [], []
    rotations: list[_RotationRecord] = []  # in chain order
    faults: list[_FaultRecord] = []
    coherences: list[_CoherenceRecord] = []
    location_probs, location_position, location_event = [], [], []
    magic_gates = []
    n_cliffords = 0

    def dress(pauli: str) -> int:
        to_dress.append(pauli)
        breakpoints.append(n_cliffords)
        return len(to_dress) - 1

    def add_events(gate_index: int):
        for event_index, event in by_gate.get(gate_index, ()):
            if isinstance(event, CoherentRotation):
                rotations.append(
                    _RotationRecord(
                        dress(event.generator),
                        event.angle,
                        gate_index=-1,
                        event_index=event_index,
                    )
                )
                continue
            if isinstance(event, KrausChannel):
                diagonal_terms, off_diagonal_pairs = _kraus_terms(event, nqubits)
            else:
                diagonal_terms = [
                    (pauli, probability, label)
                    for (pauli, probability), label in zip(
                        event.full_width_terms(nqubits), event.probs
                    )
                ]
                off_diagonal_pairs = []
            diagonal_terms = [
                (pauli, probability, label)
                for pauli, probability, label in diagonal_terms
                if probability > 0 or keep_zero_probabilities
            ]
            if not diagonal_terms and not off_diagonal_pairs:
                continue
            location = len(location_probs)
            for pauli, probability, label in diagonal_terms:
                faults.append(
                    _FaultRecord(
                        dress(pauli), probability, location, len(rotations), label
                    )
                )
            for ket_pauli, bra_pauli, weight, labels in off_diagonal_pairs:
                coherences.append(
                    _CoherenceRecord(
                        dress(ket_pauli),
                        dress(bra_pauli),
                        weight,
                        location,
                        len(rotations),
                        labels,
                    )
                )
            location_probs.append(
                sum(probability for _, probability, _ in diagonal_terms)
            )
            location_position.append(len(rotations))
            location_event.append(event_index)

    add_events(-1)
    for gate_index, gate in enumerate(queue):
        if is_magic_gate(gate):
            magic_gates.append(gate)
            rotations.append(
                _RotationRecord(
                    dress(gate_generator(gate, nqubits)),
                    gate_angle(gate),
                    gate_index=gate_index,
                    event_index=-1,
                )
            )
        else:
            n_cliffords += 1
        add_events(gate_index)

    expected = [gate for _, gate in hsmpo.magic_gates]
    if (
        len(expected) != len(magic_gates)
        or any(a is not b for a, b in zip(expected, magic_gates))
        or n_cliffords != len(hsmpo.clifford_circuit.queue)
    ):
        raise ValueError(
            f"{type(hsmpo.ansatz).__name__} partitions its circuit differently "
            "from its gate queue, so noise positions cannot be placed on it."
        )

    dressed = hsmpo.stab_engine.backpropagate_at(
        to_dress, breakpoints, hsmpo.clifford_circuit
    )
    dressed_paulis = [pauli for pauli, _ in dressed]
    dressing_signs = [sign for _, sign in dressed]
    generators = [dressed_paulis[rotation.dress_index] for rotation in rotations]
    rotation_dressing_sign = [
        dressing_signs[rotation.dress_index] for rotation in rotations
    ]
    fault_paulis = [dressed_paulis[fault.dress_index] for fault in faults]
    kets = [dressed_paulis[coherence.ket_dress_index] for coherence in coherences]
    bras = [dressed_paulis[coherence.bra_dress_index] for coherence in coherences]
    coherence_dressing_signs = [
        dressing_signs[coherence.ket_dress_index]
        * dressing_signs[coherence.bra_dress_index]
        for coherence in coherences
    ]

    def later_flips(paulis, positions):
        flips = anticommutation(paulis, generators, nqubits)
        # A fault only flips the rotations that come after it.
        return flips & (
            np.array(positions, dtype=int)[:, None] <= np.arange(len(generators))
        )

    coherence_positions = [coherence.position for coherence in coherences]
    return CompiledNoise(
        hsmpo=hsmpo,
        generators=generators,
        angles=np.array(
            [
                sign * rotation.angle
                for sign, rotation in zip(rotation_dressing_sign, rotations)
            ],
            dtype=float,
        ),
        fault_paulis=fault_paulis,
        fault_probs=np.array([fault.probability for fault in faults], dtype=float),
        fault_location=np.array([fault.location for fault in faults], dtype=int),
        location_probs=np.array(location_probs, dtype=float),
        flips=later_flips(fault_paulis, [fault.position for fault in faults]),
        coherence_ket=kets,
        coherence_bra=bras,
        coherence_weights=np.array(
            [
                sign * coherence.weight
                for sign, coherence in zip(coherence_dressing_signs, coherences)
            ],
            dtype=complex,
        ),
        coherence_location=np.array(
            [coherence.location for coherence in coherences], dtype=int
        ),
        ket_flips=later_flips(kets, coherence_positions),
        bra_flips=later_flips(bras, coherence_positions),
        location_position=np.array(location_position, dtype=int),
        location_event=np.array(location_event, dtype=int),
        rotation_gate_index=np.array(
            [rotation.gate_index for rotation in rotations], dtype=int
        ),
        rotation_event_index=np.array(
            [rotation.event_index for rotation in rotations], dtype=int
        ),
        rotation_dressing_sign=np.array(rotation_dressing_sign, dtype=float),
        fault_labels=[fault.label for fault in faults],
        coherence_labels=[coherence.labels for coherence in coherences],
        coherence_dressing_signs=np.array(coherence_dressing_signs, dtype=float),
    )


def _kraus_terms(event: KrausChannel, nqubits: int):
    """
    A Kraus channel as full-width ``[(pauli, probability, A)]`` for the
    diagonal of its process matrix and ``[(A, B, chi[A, B], (a, b))]`` for each
    pair of distinct Paulis with a nonzero off-diagonal entry, ``A`` before
    ``B``; the lower-case labels are the event's own, on its qubits.
    """
    if max(event.qubits, default=-1) >= nqubits:
        raise ValueError(
            f"KrausChannel acts on qubits {event.qubits}, outside a "
            f"{nqubits}-qubit circuit."
        )

    def full_width(label: str) -> str:
        letters = ["I"] * nqubits
        for qubit, letter in zip(event.qubits, label):
            letters[qubit] = letter
        return "".join(letters)

    diagonal_terms, off_diagonal_pairs = [], []
    for (ket_label, bra_label), value in event.chi.items():
        if ket_label == bra_label:
            if set(ket_label) != {"I"}:
                diagonal_terms.append(
                    (full_width(ket_label), float(value.real), ket_label)
                )
        elif ket_label < bra_label:
            off_diagonal_pairs.append(
                (
                    full_width(ket_label),
                    full_width(bra_label),
                    complex(value),
                    (ket_label, bra_label),
                )
            )
    return diagonal_terms, off_diagonal_pairs
