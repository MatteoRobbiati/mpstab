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
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Sequence

import numpy as np
from qibo import gates

from mpstab.gates import gate_angle, gate_generator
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
        rotation_source: where each rotation comes from, shape ``(R,)``: the
            index of its gate in ``ansatz.circuit.queue``, or ``-1 - e`` for
            the coherent-rotation event ``e``.
        rotation_sign: sign the Clifford frame puts on each rotation's angle,
            shape ``(R,)``: ``angles = rotation_sign * gate angle``.
        fault_labels: each fault's Pauli on its event's qubits, as the event
            names it: a key of ``PauliChannel.probs``, or the ``A`` of a
            diagonal entry ``KrausChannel.chi[A, A]``; length ``F``.
        coherence_labels: each coherence's ``(A, B)`` on its event's qubits,
            the key of ``KrausChannel.chi``; length ``C``.
        coherence_signs: product of the dressing signs of ``A'`` and ``B'``,
            so that ``coherence_weights = coherence_signs * chi[A, B]``,
            shape ``(C,)``.
    """

    hsmpo: HSMPO
    generators: list[str]
    angles: np.ndarray
    fault_paulis: list[str]
    fault_probs: np.ndarray
    fault_location: np.ndarray
    location_probs: np.ndarray
    flips: np.ndarray
    coherence_ket: list[str] = field(default_factory=list)
    coherence_bra: list[str] = field(default_factory=list)
    coherence_weights: np.ndarray = field(default_factory=lambda: np.zeros(0, complex))
    coherence_location: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    ket_flips: np.ndarray | None = None
    bra_flips: np.ndarray | None = None
    location_position: np.ndarray | None = None
    location_event: np.ndarray | None = None
    rotation_source: np.ndarray | None = None
    rotation_sign: np.ndarray | None = None
    fault_labels: list[str] = field(default_factory=list)
    coherence_labels: list[tuple[str, str]] = field(default_factory=list)
    coherence_signs: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def __post_init__(self):
        empty = np.zeros((0, len(self.generators)), dtype=bool)
        if self.ket_flips is None:
            self.ket_flips = empty
        if self.bra_flips is None:
            self.bra_flips = empty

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
            kept, relevant, coherent = self._causal_cone(dressed_paulis)
        else:
            kept = pauli_light_cone(self.generators, dressed_paulis, self.nqubits)
            relevant = self.flips[:, kept].any(axis=1) | self.observable_flips(
                dressed_paulis
            ).any(axis=1)
            coherent = np.zeros(0, dtype=bool)

        return self._subset(kept, relevant, coherent)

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
        movable = ~self.flips.any(axis=1)
        if len(self.coherence_weights):
            later = self.coherence_location[None, :] > self.fault_location[:, None]
            crossed = anticommutation(
                self.fault_paulis, self.coherence_ket, self.nqubits
            ) | anticommutation(self.fault_paulis, self.coherence_bra, self.nqubits)
            movable &= ~(crossed & later).any(axis=1)

        blocked = np.zeros(n_locations, dtype=bool)
        blocked[self.fault_location[~movable]] = True
        blocked[self.coherence_location] = True
        folded = ~blocked[self.fault_location]

        anticommuting = np.zeros((n_locations, len(dressed_paulis)))
        np.add.at(
            anticommuting,
            self.fault_location[folded],
            self.fault_probs[folded, None]
            * self.observable_flips(dressed_paulis)[folded],
        )
        factors = np.prod(1.0 - 2.0 * anticommuting[~blocked], axis=0)
        reduced = self._subset(
            np.arange(len(self.generators)),
            ~folded,
            np.ones(len(self.coherence_weights), dtype=bool),
        )
        return reduced, factors

    def _subset(self, kept, relevant, coherent) -> CompiledNoise:
        """
        The rotations ``kept`` (indices), the faults and coherences marked in
        the masks ``relevant`` and ``coherent``, and the locations they leave.
        """
        old_locations = np.union1d(
            self.fault_location[relevant], self.coherence_location[coherent]
        )
        location = np.searchsorted(old_locations, self.fault_location[relevant])
        probs = self.fault_probs[relevant]
        return replace(
            self,
            generators=[self.generators[j] for j in kept],
            angles=self.angles[kept],
            fault_paulis=[p for p, r in zip(self.fault_paulis, relevant) if r],
            fault_probs=probs,
            fault_location=location,
            location_probs=np.bincount(
                location, weights=probs, minlength=len(old_locations)
            ),
            flips=self.flips[relevant][:, kept],
            coherence_ket=[p for p, c in zip(self.coherence_ket, coherent) if c],
            coherence_bra=[p for p, c in zip(self.coherence_bra, coherent) if c],
            coherence_weights=self.coherence_weights[coherent],
            coherence_location=np.searchsorted(
                old_locations, self.coherence_location[coherent]
            ),
            ket_flips=self.ket_flips[coherent][:, kept],
            bra_flips=self.bra_flips[coherent][:, kept],
            location_position=(
                None
                if self.location_position is None
                else np.searchsorted(kept, self.location_position[old_locations])
            ),
            location_event=(
                None
                if self.location_event is None
                else self.location_event[old_locations]
            ),
            rotation_source=(
                None if self.rotation_source is None else self.rotation_source[kept]
            ),
            rotation_sign=(
                None if self.rotation_sign is None else self.rotation_sign[kept]
            ),
            fault_labels=[label for label, r in zip(self.fault_labels, relevant) if r],
            coherence_labels=[
                labels for labels, c in zip(self.coherence_labels, coherent) if c
            ],
            coherence_signs=self.coherence_signs[coherent],
        )

    def _causal_cone(self, dressed_paulis: list[str]):
        """
        Walk the chain backwards from the observable, growing the set ``S`` of
        Paulis its Heisenberg-evolved form is made of:

        - a rotation is kept if it anticommutes with ``S``, and joins it;
        - a fault is relevant if it anticommutes with ``S``;
        - a location with coherences is active if any of its Paulis does, and
          then its coherences' Paulis join ``S``, as ``B O A`` spreads ``O``.

        Returns ``(kept rotations, relevant faults, coherences of active
        locations)`` as an index array and two boolean masks.
        """
        n = self.nqubits
        cone = _PauliSet(n)
        cone.add(*_symplectic(dressed_paulis, n))
        generator_x, generator_z = _symplectic(self.generators, n)
        fault_x, fault_z = _symplectic(self.fault_paulis, n)
        ket_x, ket_z = _symplectic(self.coherence_ket, n)
        bra_x, bra_z = _symplectic(self.coherence_bra, n)

        n_locations = len(self.location_probs)
        fault_starts = np.searchsorted(self.fault_location, np.arange(n_locations + 1))
        coherence_starts = np.searchsorted(
            self.coherence_location, np.arange(n_locations + 1)
        )
        kept = np.zeros(len(self.generators), dtype=bool)
        relevant = np.zeros(len(self.fault_paulis), dtype=bool)
        coherent = np.zeros(len(self.coherence_weights), dtype=bool)

        location = n_locations - 1
        for position in range(len(self.generators), -1, -1):
            while location >= 0 and self.location_position[location] == position:
                faults = slice(fault_starts[location], fault_starts[location + 1])
                coherences = slice(
                    coherence_starts[location], coherence_starts[location + 1]
                )
                relevant[faults] = cone.anticommutes(fault_x[faults], fault_z[faults])
                if coherences.stop > coherences.start and (
                    relevant[faults].any()
                    or cone.anticommutes(ket_x[coherences], ket_z[coherences]).any()
                    or cone.anticommutes(bra_x[coherences], bra_z[coherences]).any()
                ):
                    coherent[coherences] = True
                    cone.add(ket_x[coherences], ket_z[coherences])
                    cone.add(bra_x[coherences], bra_z[coherences])
                location -= 1
            j = position - 1
            if (
                j >= 0
                and cone.anticommutes(generator_x[j : j + 1], generator_z[j : j + 1])[0]
            ):
                kept[j] = True
                cone.add(generator_x[j : j + 1], generator_z[j : j + 1])
        return np.flatnonzero(kept), relevant, coherent


class _PauliSet:
    """A growing set of Pauli strings in symplectic form, for anticommutation tests."""

    def __init__(self, nqubits: int):
        self.x = np.zeros((16, nqubits))
        self.z = np.zeros((16, nqubits))
        self.size = 0

    def add(self, x: np.ndarray, z: np.ndarray):
        keep = (x.any(axis=1) | z.any(axis=1)) if len(x) else np.zeros(0, bool)
        x, z = x[keep], z[keep]
        while self.size + len(x) > len(self.x):
            self.x = np.vstack([self.x, np.zeros_like(self.x)])
            self.z = np.vstack([self.z, np.zeros_like(self.z)])
        self.x[self.size : self.size + len(x)] = x
        self.z[self.size : self.size + len(z)] = z
        self.size += len(x)

    def anticommutes(self, x: np.ndarray, z: np.ndarray) -> np.ndarray:
        """Whether each of the given strings anticommutes with any in the set."""
        if self.size == 0 or len(x) == 0:
            return np.zeros(len(x), dtype=bool)
        return _anticommuting(x, z, self.x[: self.size], self.z[: self.size]).any(1)


def compile_noise(hsmpo: HSMPO, events: Sequence[NoiseEvent]) -> CompiledNoise:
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
    rotations = []  # (index into to_dress, angle, source), in chain order
    faults = []  # (index into to_dress, probability, location, position, label)
    coherences = []  # (ket index, bra index, weight, location, position, labels)
    location_probs, location_position, location_event = [], [], []
    magic_gates = []
    n_cliffords = 0

    def dress(pauli: str) -> int:
        to_dress.append(pauli)
        breakpoints.append(n_cliffords)
        return len(to_dress) - 1

    def add_events(index: int):
        for event_index, event in by_gate.get(index, ()):
            if isinstance(event, CoherentRotation):
                rotations.append(
                    (dress(event.generator), event.angle, -1 - event_index)
                )
                continue
            if isinstance(event, KrausChannel):
                terms, pairs = _kraus_terms(event, nqubits)
            else:
                terms = [
                    (pauli, prob, label)
                    for (pauli, prob), label in zip(
                        event.full_width_terms(nqubits), event.probs
                    )
                ]
                pairs = []
            terms = [term for term in terms if term[1] > 0]
            if not terms and not pairs:
                continue
            location = len(location_probs)
            for pauli, prob, label in terms:
                faults.append((dress(pauli), prob, location, len(rotations), label))
            for a, b, weight, labels in pairs:
                coherences.append(
                    (dress(a), dress(b), weight, location, len(rotations), labels)
                )
            location_probs.append(sum(prob for _, prob, _ in terms))
            location_position.append(len(rotations))
            location_event.append(event_index)

    add_events(-1)
    for index, gate in enumerate(queue):
        if not gate.clifford and not isinstance(gate, gates.M):
            magic_gates.append(gate)
            rotations.append(
                (dress(gate_generator(gate, nqubits)), gate_angle(gate), index)
            )
        else:
            n_cliffords += 1
        add_events(index)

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
    generators = [dressed[i][0] for i, _, _ in rotations]
    angles = [dressed[i][1] * angle for i, angle, _ in rotations]
    fault_paulis = [dressed[fault[0]][0] for fault in faults]
    fault_position = [fault[3] for fault in faults]
    kets = [dressed[coherence[0]][0] for coherence in coherences]
    bras = [dressed[coherence[1]][0] for coherence in coherences]
    signs = [dressed[k][1] * dressed[b][1] for k, b, *_ in coherences]
    weights = [sign * c[2] for sign, c in zip(signs, coherences)]
    coherence_position = [coherence[4] for coherence in coherences]

    def later_flips(paulis, positions):
        flips = anticommutation(paulis, generators, nqubits)
        # A fault only flips the rotations that come after it.
        return flips & (
            np.array(positions, dtype=int)[:, None] <= np.arange(len(generators))
        )

    return CompiledNoise(
        hsmpo=hsmpo,
        generators=generators,
        angles=np.array(angles, dtype=float),
        fault_paulis=fault_paulis,
        fault_probs=np.array([fault[1] for fault in faults], dtype=float),
        fault_location=np.array([fault[2] for fault in faults], dtype=int),
        location_probs=np.array(location_probs, dtype=float),
        flips=later_flips(fault_paulis, fault_position),
        coherence_ket=kets,
        coherence_bra=bras,
        coherence_weights=np.array(weights, dtype=complex),
        coherence_location=np.array([c[3] for c in coherences], dtype=int),
        ket_flips=later_flips(kets, coherence_position),
        bra_flips=later_flips(bras, coherence_position),
        location_position=np.array(location_position, dtype=int),
        location_event=np.array(location_event, dtype=int),
        rotation_source=np.array([source for _, _, source in rotations], dtype=int),
        rotation_sign=np.array([dressed[i][1] for i, _, _ in rotations], dtype=float),
        fault_labels=[fault[4] for fault in faults],
        coherence_labels=[coherence[5] for coherence in coherences],
        coherence_signs=np.array(signs, dtype=float),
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

    def full(label: str) -> str:
        labels = ["I"] * nqubits
        for qubit, pauli in zip(event.qubits, label):
            labels[qubit] = pauli
        return "".join(labels)

    terms, pairs = [], []
    for (a, b), value in event.chi.items():
        if a == b:
            if set(a) != {"I"}:
                terms.append((full(a), float(value.real), a))
        elif a < b:
            pairs.append((full(a), full(b), complex(value), (a, b)))
    return terms, pairs
