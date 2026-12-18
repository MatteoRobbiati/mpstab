"""A gate-attached noise model, built with :meth:`NoiseModel.add` as in qibo."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field, replace
from itertools import product
from typing import Iterable, NamedTuple, Sequence, Union

import numpy as np
from qibo import Circuit, gates

from mpstab.hamiltonians import pauli_terms
from mpstab.models.noise.events import (
    CoherentRotation,
    KrausChannel,
    NoiseEvent,
    PauliChannel,
)
from mpstab.pauli import (
    PAULI_LABELS,
    PAULI_MATRICES,
    pauli_matrix,
    validate_pauli_string,
)

# -- Errors acting after gates ----------------------------------------------------


@dataclass(frozen=True)
class PauliError:
    """
    Stochastic Pauli error: ``probs[P]`` is the probability that ``P`` acts.

    Single-qubit labels (``{"X": 0.01, "Z": 0.02}``) act independently on each
    qubit of the gate. Labels as wide as the gate (``{"ZZ": 0.01}`` after a
    two-qubit gate) act jointly on its qubits, in the gate's qubit order, which
    is how correlated noise is written.

    Attributes:
        probs: probability of each non-identity Pauli label.

    Example::

        from mpstab import PauliError

        dephasing = PauliError({"Z": 0.01})
        correlated = PauliError({"ZZ": 0.005, "XX": 0.001})
    """

    probs: dict[str, float]

    def __post_init__(self):
        widths = {len(label) for label in self.probs}
        if len(widths) > 1:
            raise ValueError(f"PauliError labels have different widths: {self.probs}.")
        for label, prob in self.probs.items():
            validate_pauli_string(label)
            if prob < 0:
                raise ValueError(
                    f"PauliError term {label!r} has probability {prob} < 0."
                )

    @property
    def width(self) -> int:
        """Qubits each label acts on: 1 per qubit of the gate, or the whole gate."""
        return len(next(iter(self.probs), "X"))

    def scaled(self, factor: float) -> PauliError:
        return PauliError({label: factor * p for label, p in self.probs.items()})

    def _event(self, index: int, support: tuple[int, ...], nqubits: int):
        return PauliChannel(index, support, dict(self.probs))


@dataclass(frozen=True)
class DepolarizingError:
    """
    Depolarizing channel ``(1 - lam) rho + lam I / 2**k`` on the ``k`` qubits of
    the gate, with qibo's convention: probability ``lam / 4**k`` on each of the
    ``4**k - 1`` non-identity Paulis.

    ``lam`` is not the probability of an error. Some non-identity Pauli acts
    with probability ``lam (4**k - 1) / 4**k``, ``3 lam / 4`` after a
    one-qubit gate and ``15 lam / 16`` after a two-qubit one, and the average
    gate fidelity is ``F = 1 - lam (2**k - 1) / 2**k``. To build the error
    from the fidelity that randomized benchmarking reports, use
    :meth:`from_average_gate_fidelity`.

    For independent single-qubit depolarizing on every qubit of a multi-qubit
    gate, use ``PauliError({"X": p / 3, "Y": p / 3, "Z": p / 3})``. On idle
    qubits and spectators (:meth:`NoiseModel.add_idle`,
    :meth:`NoiseModel.add_crosstalk`) it acts on each qubit alone.

    Attributes:
        lam: depolarizing strength, in ``[0, 4/3]``. On a gate of ``k`` qubits
            the channel needs ``lam <= 4**k / (4**k - 1)``, ``16/15`` on two:
            above it the identity gets negative weight, and adding the error
            to such a gate raises.
        nqubits: number of qubits of the gates the error describes, or
            ``None`` for any gate. :meth:`from_average_gate_fidelity` sets it,
            since a fidelity belongs to a gate of a given width; then
            ``lam <= 4**nqubits / (4**nqubits - 1)``, and adding the error to
            a gate of another width raises.

    Example::

        from mpstab import DepolarizingError

        error = DepolarizingError(0.01)
        # From the average gate fidelity of a CZ, e.g. by interleaved
        # randomized benchmarking: lam = 4 (1 - F) / 3.
        cz_error = DepolarizingError.from_average_gate_fidelity(
            fidelity=0.995, nqubits=2
        )
        print(cz_error.lam)  # 0.00666...
    """

    lam: float
    nqubits: int | None = None

    def __post_init__(self):
        if not 0 <= self.lam <= 4 / 3:
            raise ValueError(f"DepolarizingError lam={self.lam} outside [0, 4/3].")
        if self.nqubits is not None:
            if self.nqubits < 1:
                raise ValueError(
                    f"nqubits={self.nqubits}: a gate acts on at least one qubit."
                )
            self._check_bound(self.nqubits)

    def _check_bound(self, k: int):
        """Raise if ``lam`` puts negative weight on the identity on ``k`` qubits."""
        if self.lam > 4**k / (4**k - 1):
            raise ValueError(
                f"DepolarizingError lam={self.lam} on {k} qubit(s): a channel "
                f"needs lam <= {4**k}/{4**k - 1}, above which the identity gets "
                "negative weight."
            )

    @classmethod
    def from_average_gate_fidelity(
        cls, fidelity: float, nqubits: int
    ) -> DepolarizingError:
        """
        The depolarizing error of a gate on ``nqubits`` qubits whose average
        gate fidelity is ``fidelity``.

        With ``d = 2**nqubits``, the channel ``(1 - lam) rho + lam I / d`` has
        average gate fidelity ``F = 1 - lam (d - 1) / d``, so ``lam = d (1 -
        F) / (d - 1)``: ``2 (1 - F)`` for one qubit, ``4 (1 - F) / 3`` for
        two. The error acts on all the qubits of the gate it is added to, and
        keeps ``nqubits``: adding it to a gate of another width raises.

        The fidelity must be the one of the gate, as interleaved randomized
        benchmarking measures it, not the fidelity per Clifford of standard
        randomized benchmarking; equivalently, ``lam = 1 - p`` with ``p`` the
        decay parameter. It already includes relaxation, dephasing and
        coherent errors, so adding :class:`ThermalRelaxationError` or other
        errors to the same gates counts them twice.

        Args:
            fidelity: average gate fidelity, in ``[1 / (d + 1), 1]``. ``F = 1 / d``
                is the completely depolarizing channel; below it the identity
                gets less weight than each other Pauli, and none at ``1 / (d + 1)``.
            nqubits: number of qubits of the gate.

        Returns:
            The :class:`DepolarizingError`.

        Raises:
            ValueError: on ``nqubits < 1`` or a fidelity outside the range.

        Example::

            from qibo import gates
            from mpstab import DepolarizingError, NoiseModel

            noise = NoiseModel()
            # Fidelities per gate, e.g. from interleaved randomized benchmarking.
            noise.add(
                DepolarizingError.from_average_gate_fidelity(fidelity=0.999, nqubits=1),
                gates.RX,
            )
            noise.add(
                DepolarizingError.from_average_gate_fidelity(fidelity=0.995, nqubits=2),
                gates.CZ,
            )
        """
        if nqubits < 1:
            raise ValueError(f"nqubits={nqubits}: a gate acts on at least one qubit.")
        dimension = 2**nqubits
        if not 1 / (dimension + 1) <= fidelity <= 1:
            raise ValueError(
                f"Average gate fidelity {fidelity} outside [1/{dimension + 1}, 1], "
                f"the range of depolarizing channels on {nqubits} qubit(s)."
            )
        lam = dimension * (1 - fidelity) / (dimension - 1)
        # At the lower end, rounding can put lam a hair above d^2 / (d^2 - 1).
        return cls(min(lam, dimension**2 / (dimension**2 - 1)), nqubits=nqubits)

    #: Always acts on the whole gate.
    width = None

    def scaled(self, factor: float) -> DepolarizingError:
        return replace(self, lam=factor * self.lam)

    def _event(self, index: int, support: tuple[int, ...], nqubits: int):
        k = len(support)
        if self.nqubits is not None and k != self.nqubits:
            raise ValueError(
                f"DepolarizingError with nqubits={self.nqubits} added to a gate "
                f"on {k} qubit(s): its fidelity describes gates on "
                f"{self.nqubits} qubit(s)."
            )
        self._check_bound(k)
        labels = ("".join(p) for p in product(PAULI_LABELS, repeat=k))
        probs = {label: self.lam / 4**k for label in labels if set(label) != {"I"}}
        return PauliChannel(index, support, probs)


@dataclass(frozen=True)
class CoherentError:
    """
    Coherent error ``exp(-i angle/2 P)``, such as an over-rotation or a residual
    ZZ coupling.

    A single-qubit ``generator`` acts on each qubit of the gate; one as wide as
    the gate acts jointly on its qubits, in the gate's qubit order. Each one
    joins the rotation chain like a magic gate, so many of them cost bond
    dimension: :meth:`twirled` is the stochastic Pauli error the same rotation
    becomes under randomized compiling, which costs none.

    Attributes:
        generator: Pauli label of the rotation, one qubit or as wide as the gate.
        angle: rotation angle.

    Example::

        from mpstab import CoherentError

        residual_zz = CoherentError("ZZ", 0.02)
        over_rotation = CoherentError("X", 0.01)
        print(residual_zz.twirled())
    """

    generator: str
    angle: float

    def __post_init__(self):
        validate_pauli_string(self.generator)

    @property
    def width(self) -> int:
        """Qubits the generator acts on: 1 per qubit of the gate, or the whole gate."""
        return len(self.generator)

    def scaled(self, factor: float) -> CoherentError:
        return CoherentError(self.generator, factor * self.angle)

    def twirled(self) -> PauliError:
        """
        The Pauli twirl of the rotation, ``rho -> cos^2 rho + sin^2 P rho P``
        with ``sin^2 = sin(angle/2)**2``.
        """
        return PauliError({self.generator: float(np.sin(self.angle / 2) ** 2)})

    def _event(self, index: int, support: tuple[int, ...], nqubits: int):
        labels = ["I"] * nqubits
        for q, p in zip(support, self.generator):
            labels[q] = p
        return CoherentRotation(index, "".join(labels), self.angle)


@dataclass(frozen=True, eq=False)
class KrausError:
    """
    Any channel, given by its Kraus operators: ``rho -> sum_k K_k rho K_k^dag``.

    Operators on one qubit act on each qubit of the gate; operators as wide as
    the gate act jointly on its qubits, the first of them the most significant
    factor, as in qibo. The channel is split into its Pauli twirl, sampled as
    Pauli faults, and the off-diagonal part of its process matrix, evaluated
    as transition amplitudes (:class:`~mpstab.models.noise.events.KrausChannel`).

    Attributes:
        operators: the Kraus operators, each ``2**k x 2**k``.

    Example::

        # A phase-damping channel.
        import numpy as np
        from mpstab import KrausError

        lam = 0.05
        phase_damping = KrausError([
            np.diag([1, np.sqrt(1 - lam)]),
            np.diag([0, np.sqrt(lam)]),
        ])
    """

    operators: Sequence[np.ndarray]

    def __post_init__(self):
        operators = tuple(np.asarray(k, dtype=complex) for k in self.operators)
        dim = operators[0].shape[0] if operators else 0
        width = int(np.log2(dim)) if dim else 0
        if dim < 2 or 2**width != dim:
            raise ValueError("KrausError operators must be 2**k x 2**k matrices.")
        object.__setattr__(self, "operators", operators)
        KrausChannel(0, tuple(range(width)), operators)  # validates

    @property
    def width(self) -> int:
        return int(np.log2(self.operators[0].shape[0]))

    def scaled(self, factor: float) -> KrausError:
        raise NotImplementedError(
            "A KrausError has no strength parameter to scale; use "
            "AmplitudeDampingError or ThermalRelaxationError, or rebuild it."
        )

    def _event(self, index: int, support: tuple[int, ...], nqubits: int):
        return KrausChannel(index, support, self.operators)


@dataclass(frozen=True)
class AmplitudeDampingError:
    """
    Amplitude damping ``|1> -> |0>`` with probability ``gamma`` on each qubit
    of the gate: energy relaxation (T1), which is not unital.

    Attributes:
        gamma: damping probability, in ``[0, 1]``.

    Example::

        from mpstab import AmplitudeDampingError

        t1 = AmplitudeDampingError(0.01)
    """

    gamma: float

    def __post_init__(self):
        if not 0 <= self.gamma <= 1:
            raise ValueError(
                f"AmplitudeDampingError gamma={self.gamma} outside [0, 1]."
            )

    width = 1

    def scaled(self, factor: float) -> AmplitudeDampingError:
        return AmplitudeDampingError(factor * self.gamma)

    @property
    def kraus(self) -> tuple[np.ndarray, ...]:
        g = self.gamma
        return (
            np.array([[1, 0], [0, np.sqrt(1 - g)]], dtype=complex),
            np.array([[0, np.sqrt(g)], [0, 0]], dtype=complex),
        )

    def _event(self, index: int, support: tuple[int, ...], nqubits: int):
        return KrausChannel(index, support, self.kraus)


@dataclass(frozen=True)
class ThermalRelaxationError:
    """
    Thermal relaxation for a duration ``time`` on each qubit of the gate: the
    excited population relaxes to ``excited_population`` with time constant
    ``t1``, and coherences decay as ``exp(-time / t2)``.

    It is generalized amplitude damping with ``gamma = 1 - exp(-time / t1)``
    followed by the pure dephasing that brings the coherence decay from
    ``exp(-time / (2 t1))`` down to ``exp(-time / t2)``, so ``t2 <= 2 t1``.
    :meth:`scaled` scales ``time``.

    Attributes:
        t1: energy relaxation time.
        t2: dephasing time, at most ``2 * t1``.
        time: duration of the error, in the units of ``t1`` and ``t2``.
        excited_population: equilibrium population of ``|1>``, in ``[0, 1]``.

    Example::

        from mpstab import ThermalRelaxationError

        idle = ThermalRelaxationError(t1=100e-6, t2=80e-6, time=50e-9)
    """

    t1: float
    t2: float
    time: float
    excited_population: float = 0.0

    def __post_init__(self):
        if self.t1 <= 0 or self.t2 <= 0:
            raise ValueError("ThermalRelaxationError needs t1 > 0 and t2 > 0.")
        if self.t2 > 2 * self.t1 * (1 + 1e-12):
            raise ValueError(
                f"ThermalRelaxationError t2={self.t2} > 2 t1={2 * self.t1}: "
                "not a physical channel."
            )
        if self.time < 0:
            raise ValueError(f"ThermalRelaxationError time={self.time} < 0.")
        if not 0 <= self.excited_population <= 1:
            raise ValueError(
                f"ThermalRelaxationError excited_population="
                f"{self.excited_population} outside [0, 1]."
            )

    width = 1

    def scaled(self, factor: float) -> ThermalRelaxationError:
        return replace(self, time=factor * self.time)

    @property
    def kraus(self) -> tuple[np.ndarray, ...]:
        gamma = 1 - np.exp(-self.time / self.t1)
        pe = self.excited_population
        damping = (
            np.sqrt(1 - pe) * np.array([[1, 0], [0, np.sqrt(1 - gamma)]]),
            np.sqrt(1 - pe) * np.array([[0, np.sqrt(gamma)], [0, 0]]),
            np.sqrt(pe) * np.array([[np.sqrt(1 - gamma), 0], [0, 1]]),
            np.sqrt(pe) * np.array([[0, 0], [np.sqrt(gamma), 0]]),
        )
        # The remaining coherence decay, as a phase flip with 1 - 2 p_z equal to it.
        remaining = np.exp(-self.time / self.t2 + self.time / (2 * self.t1))
        p_z = max(0.0, (1 - remaining) / 2)
        dephasing = (np.sqrt(1 - p_z) * np.eye(2), np.sqrt(p_z) * np.diag([1, -1]))
        return tuple(
            (d @ k).astype(complex)
            for d in dephasing
            for k in damping
            if np.any(d) and np.any(k)
        )

    def _event(self, index: int, support: tuple[int, ...], nqubits: int):
        return KrausChannel(index, support, self.kraus)


# -- Errors on measurement and preparation ----------------------------------------


@dataclass(frozen=True)
class ReadoutError:
    """
    Readout bit flips: a measured ``0`` is reported as ``1`` with probability
    ``p0``, and a ``1`` as ``0`` with probability ``p1`` (``p0`` if not given).

    A Pauli expectation value is estimated from the bits read out in the
    term's eigenbasis, so every non-identity factor ``P`` of a term on a noisy
    qubit becomes ``(1 - p0 - p1) P + (p1 - p0) I``. A symmetric error only
    attenuates the term; an asymmetric one also mixes in its lower-weight
    subterms. Add it with no gate, optionally restricted to some qubits;
    errors on the same qubit compose.

    Attributes:
        p0: probability of reading a ``0`` as ``1``, in ``[0, 1]``.
        p1: probability of reading a ``1`` as ``0``, in ``[0, 1]``; ``p0`` if
            not given.

    Example::

        from mpstab import NoiseModel, ReadoutError

        noise = NoiseModel()
        noise.add(ReadoutError(0.02))                    # every qubit
        noise.add(ReadoutError(0.01, 0.05), qubits=[0])  # 1 -> 0 is likelier
    """

    p0: float
    p1: float | None = None

    def __post_init__(self):
        if self.p1 is None:
            object.__setattr__(self, "p1", self.p0)
        for p in (self.p0, self.p1):
            if not 0 <= p <= 1:
                raise ValueError(f"ReadoutError probability {p} outside [0, 1].")

    def scaled(self, factor: float) -> ReadoutError:
        return ReadoutError(factor * self.p0, factor * self.p1)


@dataclass(frozen=True)
class StatePreparationError:
    """
    Preparation error: each qubit starts flipped by ``X`` with probability
    ``p``, so ``|0>`` is prepared as ``|1>``. Add it with no gate, optionally
    restricted to some qubits; it acts on the initial state, before any gate.

    Attributes:
        p: flip probability of each qubit, in ``[0, 1]``.

    Example::

        from mpstab import NoiseModel, StatePreparationError

        noise = NoiseModel().add(StatePreparationError(0.01))
    """

    p: float

    def __post_init__(self):
        if not 0 <= self.p <= 1:
            raise ValueError(f"StatePreparationError p={self.p} outside [0, 1].")

    def scaled(self, factor: float) -> StatePreparationError:
        return StatePreparationError(factor * self.p)


GateError = Union[
    PauliError,
    DepolarizingError,
    CoherentError,
    KrausError,
    AmplitudeDampingError,
    ThermalRelaxationError,
]
Error = Union[GateError, ReadoutError, StatePreparationError]
_GATE_ERRORS = (
    PauliError,
    DepolarizingError,
    CoherentError,
    KrausError,
    AmplitudeDampingError,
    ThermalRelaxationError,
)
_UNANCHORED_ERRORS = (ReadoutError, StatePreparationError)


# -- Gate durations and moments ---------------------------------------------------

#: Two-qubit gates that act the same whatever the order of their qubits: a
#: duration given for ``(gate, (a, b))`` also matches ``gate(b, a)``.
_SYMMETRIC_GATES = (
    gates.CZ,
    gates.CU1,
    gates.SWAP,
    gates.iSWAP,
    gates.SiSWAP,
    gates.FSWAP,
    gates.RXX,
    gates.RYY,
    gates.RZZ,
)

#: Nanoseconds in one unit of each ``time_unit`` of :meth:`NoiseModel.add_timed`.
_NANOSECONDS_PER_UNIT = {"s": 1e9, "ms": 1e6, "us": 1e3, "ns": 1.0}


def _is_barrier(gate) -> bool:
    """A ``gates.I`` on several qubits: a barrier, which takes no time."""
    return isinstance(gate, gates.I) and len(gate.qubits) > 1


def _most_specific(entries, gate):
    """
    The value of the ``(gate class, value)`` entry whose class is the most
    specific one ``gate`` is an instance of, or ``None`` if none is.
    """
    mro = type(gate).__mro__
    best = None
    for kind, value in entries:
        if isinstance(gate, kind):
            rank = mro.index(kind) if kind in mro else len(mro)
            if best is None or rank < best[0]:
                best = (rank, value)
    return None if best is None else best[1]


def _qubit_tuple(qubits) -> tuple[int, ...]:
    if isinstance(qubits, (int, np.integer)):
        return (int(qubits),)
    return tuple(int(q) for q in qubits)


@dataclass(frozen=True)
class _Timing:
    """
    How long each gate of a circuit lasts, for :meth:`NoiseModel.add_timed`.

    Attributes:
        by_type: ``(gate class, duration)`` entries.
        by_instance: ``(gate class, qubits, duration)`` entries, for one gate
            on given qubits.
        spacing: ``(gate class, time)`` entries: time added after every gate
            of that class that takes time.
        time_unit: unit of the durations, to read the delay of a
            ``gates.Align``, which qibo gives in nanoseconds.
    """

    by_type: tuple[tuple[type, float], ...]
    by_instance: tuple[tuple[type, tuple[int, ...], float], ...] = ()
    spacing: tuple[tuple[type, float], ...] = ()
    time_unit: str = "ns"

    @classmethod
    def build(cls, durations: dict, spacing: dict | None, time_unit: str) -> _Timing:
        if time_unit not in _NANOSECONDS_PER_UNIT:
            raise ValueError(
                f"time_unit={time_unit!r}: use one of {sorted(_NANOSECONDS_PER_UNIT)}."
            )
        by_type, by_instance = [], []
        for key, duration in durations.items():
            duration = float(duration)
            if duration < 0:
                raise ValueError(f"Duration {duration} of {key} is negative.")
            if isinstance(key, type):
                by_type.append((key, duration))
                continue
            if not (isinstance(key, tuple) and len(key) == 2) or not isinstance(
                key[0], type
            ):
                raise TypeError(
                    f"Duration key {key!r}: use a gate class, such as gates.CZ, "
                    "or (gate class, qubits), such as (gates.CZ, (0, 1))."
                )
            by_instance.append((key[0], _qubit_tuple(key[1]), duration))
        spacings = []
        for kind, time in (spacing or {}).items():
            if not isinstance(kind, type) or float(time) < 0:
                raise ValueError(
                    f"Spacing {kind!r}: {time}: use a gate class and a time >= 0."
                )
            spacings.append((kind, float(time)))
        return cls(tuple(by_type), tuple(by_instance), tuple(spacings), time_unit)

    def duration(self, gate) -> float:
        """
        The time ``gate`` holds its qubits: its duration, plus the spacing of
        its class unless the duration is 0. A ``gates.Align`` holds its qubit
        for its delay.

        Raises:
            ValueError: if no entry gives the gate a duration.
        """
        if isinstance(gate, gates.Align):
            return gate.init_kwargs["delay"] / _NANOSECONDS_PER_UNIT[self.time_unit]
        qubits = tuple(gate.qubits)
        duration = _most_specific(
            [(kind, d) for kind, q, d in self.by_instance if q == qubits], gate
        )
        if duration is None and isinstance(gate, _SYMMETRIC_GATES):
            duration = _most_specific(
                [
                    (kind, d)
                    for kind, q, d in self.by_instance
                    if sorted(q) == sorted(qubits)
                ],
                gate,
            )
        if duration is None:
            duration = _most_specific(self.by_type, gate)
        if duration is None:
            raise ValueError(
                f"Timed noise has no duration for {type(gate).__name__} on qubits "
                f"{qubits}: add it to durations=."
            )
        if duration == 0:
            return 0.0
        spacing = _most_specific(self.spacing, gate)
        return duration + (0.0 if spacing is None else spacing)

    def to_dict(self) -> dict:
        return {
            "durations": [[_gate_name(kind), None, d] for kind, d in self.by_type]
            + [[_gate_name(kind), list(q), d] for kind, q, d in self.by_instance],
            "spacing": [[_gate_name(kind), t] for kind, t in self.spacing],
            "time_unit": self.time_unit,
        }

    @classmethod
    def from_dict(cls, data: dict) -> _Timing:
        durations = {
            (
                _gate_class(name)
                if qubits is None
                else (_gate_class(name), tuple(qubits))
            ): d
            for name, qubits, d in data["durations"]
        }
        spacing = {_gate_class(name): t for name, t in data["spacing"]}
        return cls.build(durations, spacing, data["time_unit"])


class _Moment(NamedTuple):
    """A moment of :func:`_timed_moments`."""

    length: float  # duration of its longest gate
    pairs: frozenset  # frozenset({a, b}) of each two-qubit gate in it
    anchor: int | None  # queue index of its last gate, None if a later gate precedes it
    last: tuple[int, ...]  # per qubit, queue index of its last gate up to it, or -1
    following: tuple[float, ...]  # per qubit, index of its first gate after it, or inf


def _timed_moments(circuit: Circuit, timing: _Timing) -> list[_Moment]:
    """
    qibo's moments (``circuit.queue.moments``: each gate in the first moment
    where all its qubits are free) of the gates that take time. A gate of
    duration 0, such as a virtual ``RZ``, is left out, so it does not push
    the gates after it to a later moment. A ``gates.I`` on several qubits is
    kept, with no duration: in qibo it takes a moment on all its qubits, so
    it is a barrier, and the next gate on any of them starts a new moment. A
    ``gates.Align`` holds its qubit for its delay, as a gate does.

    A moment's ``anchor`` is the queue index of its last gate, if every gate
    of the later moments comes after it in the queue, as when the circuit is
    queued layer by layer; ``None`` otherwise.
    """
    n = circuit.nqubits
    timed = Circuit(n)
    source = {}  # id of each kept gate -> (queue index, duration)
    for index, gate in _gate_items(circuit):
        duration = 0.0 if _is_barrier(gate) else timing.duration(gate)
        if duration > 0 or _is_barrier(gate):
            timed.add(gate)
            source[id(gate)] = (index, duration)
    slots = [
        [gate for gate in moment if gate is not None] for moment in timed.queue.moments
    ]
    slots = [moment for moment in slots if moment]
    # Per qubit, its gates' indices by moment; along one qubit both grow.
    on_qubit = [[None] * len(slots) for _ in range(n)]
    lengths, pairs = [], []
    for m, moment in enumerate(slots):
        unique = {id(gate): gate for gate in moment}.values()
        lengths.append(max(source[id(gate)][1] for gate in unique))
        pairs.append(
            frozenset(frozenset(g.qubits) for g in unique if len(g.qubits) == 2)
        )
        for gate in unique:
            for q in gate.qubits:
                on_qubit[q][m] = source[id(gate)][0]
    last = np.full((n, len(slots)), -1, dtype=int)
    following = np.full((n, len(slots)), np.inf)
    for q in range(n):
        running = -1
        for m in range(len(slots)):
            if on_qubit[q][m] is not None:
                running = on_qubit[q][m]
            last[q, m] = running
        running = np.inf
        for m in reversed(range(len(slots))):
            following[q, m] = running
            if on_qubit[q][m] is not None:
                running = on_qubit[q][m]
    moments = []
    for m in range(len(slots)):
        anchor = int(last[:, m].max())
        moments.append(
            _Moment(
                lengths[m],
                pairs[m],
                anchor if (following[:, m] > anchor).all() else None,
                tuple(int(i) for i in last[:, m]),
                tuple(float(i) for i in following[:, m]),
            )
        )
    return moments


# -- Rules ----------------------------------------------------------------------


def _supports(error, qubits: tuple[int, ...]):
    """The qubit tuples ``error`` acts on after a gate on ``qubits``."""
    if error.width is None:
        return [qubits]
    if error.width == 1:
        return [(q,) for q in qubits]
    if error.width == len(qubits):
        return [qubits]
    raise ValueError(
        f"{type(error).__name__} of width {error.width} cannot act on a "
        f"{len(qubits)}-qubit gate: use single-qubit labels or labels as wide as "
        "the gate."
    )


def _single_or_pair(error, kind: str) -> int:
    """Whether ``error`` acts on single qubits (1) or on coupled pairs (2)."""
    if error.width in (None, 1):
        return 1
    if error.width == 2:
        return 2
    raise ValueError(
        f"{kind} noise acts on single qubits or coupled pairs, but "
        f"{type(error).__name__} has width {error.width}."
    )


def _gate_items(circuit: Circuit):
    """``(index, gate)`` for every gate of the queue but measurements."""
    return [
        (index, gate)
        for index, gate in enumerate(circuit.queue)
        if not isinstance(gate, gates.M)
    ]


def _moments(circuit: Circuit):
    """
    In-order layering of the queue: a gate lands one moment after the last
    gate on any of its qubits, and never before the gate queued ahead of it.
    Moments therefore never decrease along the queue, so everything in moment
    ``m`` can be placed after every gate of an earlier moment and before every
    gate of a later one.

    Returns ``(layers, history)``: ``layers[m]`` is the set of qubits busy in
    moment ``m``, and ``history[q]`` lists ``(moment, index)`` of the gates on
    qubit ``q``, in order.
    """
    depth = [0] * circuit.nqubits
    layers: list[set[int]] = []
    history: dict[int, list[tuple[int, int]]] = {q: [] for q in range(circuit.nqubits)}
    moment = 0
    for index, gate in _gate_items(circuit):
        moment = max([moment] + [depth[q] for q in gate.qubits])
        for q in gate.qubits:
            depth[q] = moment + 1
            history[q].append((moment, index))
        while len(layers) <= moment:
            layers.append(set())
        layers[moment].update(gate.qubits)
    return layers, history


def _depth(circuit: Circuit) -> int:
    """Depth of the circuit: each gate one moment after the last gate on its qubits."""
    depth = [0] * circuit.nqubits
    for _, gate in _gate_items(circuit):
        moment = max((depth[q] for q in gate.qubits), default=0)
        for q in gate.qubits:
            depth[q] = moment + 1
    return max(depth, default=0)


def _last_before(history, q: int, moment: int) -> int:
    """Queue index of the last gate on ``q`` before ``moment``, or ``-1``."""
    previous = -1
    for m, index in history[q]:
        if m >= moment:
            break
        previous = index
    return previous


@dataclass(frozen=True)
class _Rule:
    """
    One rule of a :class:`NoiseModel`; ``kind`` is ``"gate"``, ``"crosstalk"``,
    ``"idle"``, ``"timed"``, ``"readout"`` or ``"preparation"``.

    ``parameter`` names the rule's parameters for fits, as ``(key, name)``
    pairs: ``key`` is the label of a :class:`PauliError` probability, or
    ``None`` for the single parameter of any other error. ``scale``
    multiplies the time of a :class:`ThermalRelaxationError`, its parameter.
    """

    kind: str
    error: Error
    gate: tuple[type, ...] | None = None
    qubits: frozenset[int] | None = None
    coupling: tuple[tuple[int, int], ...] | None = None
    durations: tuple[tuple[type, float], ...] | None = None
    on: tuple[int, ...] | None = None
    timing: _Timing | None = None
    reference: float | None = None
    skip_own_gate: bool = True
    parameter: tuple[tuple[str | None, str], ...] | None = None
    scale: float = 1.0

    def scaled(self, factor: float) -> _Rule:
        return replace(self, error=self.error.scaled(factor))

    @property
    def acting_error(self):
        """The error the events carry: ``error``, its time times ``scale``."""
        return self.error if self.scale == 1.0 else self.error.scaled(self.scale)

    def events(self, circuit: Circuit) -> list[NoiseEvent]:
        return [event for event, _ in self.sourced_events(circuit)]

    def sourced_events(self, circuit: Circuit) -> list[tuple[NoiseEvent, float]]:
        """
        Each event with the factor its error was scaled by: the time over
        the reference of timed noise, 1 for the rest.
        """
        n = circuit.nqubits
        if self.kind in ("gate", "crosstalk"):
            emit = self._gate_events if self.kind == "gate" else self._crosstalk_events
            error = self.acting_error
            return [
                (event, 1.0)
                for index, gate in _gate_items(circuit)
                if self.gate is None or isinstance(gate, self.gate)
                for event in emit(error, index, tuple(gate.qubits), n)
            ]
        if self.kind == "idle":
            return self._idle_events(circuit)
        if self.kind == "timed":
            return self._timed_events(circuit)
        if self.kind == "preparation":
            return [
                (PauliChannel(-1, (q,), {"X": self.error.p}), 1.0)
                for q in self._qubits(n)
            ]
        return []

    def _qubits(self, nqubits: int) -> list[int]:
        qubits = range(nqubits) if self.qubits is None else sorted(self.qubits)
        for q in qubits:
            if not 0 <= q < nqubits:
                raise ValueError(
                    f"{type(self.error).__name__} on qubit {q}, outside a "
                    f"{nqubits}-qubit circuit."
                )
        return list(qubits)

    def _gate_events(self, error, index, qubits, nqubits):
        if self.on is not None:
            if set(qubits) != self.qubits:
                return []
            qubits = self.on
        elif self.qubits is not None:
            if error.width != 1:  # spans the whole gate
                if not set(qubits) <= self.qubits:
                    return []
            else:
                qubits = tuple(q for q in qubits if q in self.qubits)
        return [
            error._event(index, support, nqubits)
            for support in (_supports(error, qubits) if qubits else ())
        ]

    def _crosstalk_events(self, error, index, qubits, nqubits):
        active = set(qubits)
        edges = sorted(
            (u, v) if u in active else (v, u)
            for u, v in self.coupling
            if (u in active) != (v in active)
        )
        if _single_or_pair(error, "Crosstalk") == 1:
            supports = [(s,) for s in sorted({s for _, s in edges})]
        else:
            supports = edges
        return [error._event(index, support, nqubits) for support in supports]

    def _idle_events(self, circuit: Circuit):
        n = circuit.nqubits
        layers, history = _moments(circuit)
        depth = _depth(circuit)
        if len(layers) > depth:
            warnings.warn(
                f"The gate queue has {len(layers)} moments in order but the circuit "
                f"has depth {depth}: idle noise acts in every moment, so "
                "it comes out larger than on a device running the circuit layer by "
                "layer. Queue the gates layer by layer to avoid it.",
                stacklevel=5,
            )
        allowed = set(self._qubits(n))
        pairs = _single_or_pair(self.error, "Idle") == 2
        if pairs and self.coupling is None:
            raise ValueError(
                f"Two-qubit idle noise ({type(self.error).__name__}) needs coupling=."
            )
        if self.durations is not None:
            return self._timed_idle_events(circuit, layers, history, allowed, pairs)
        error = self.acting_error
        events = []
        for moment, busy in enumerate(layers):
            idle = allowed - busy
            if pairs:
                supports = [(u, v) for u, v in self.coupling if u in idle and v in idle]
            else:
                supports = [(q,) for q in sorted(idle)]
            for support in supports:
                # After the last gate on the support before this moment; the
                # in-order layering puts it before the next one on each qubit.
                anchor = max(_last_before(history, q, moment) for q in support)
                events.append((error._event(anchor, support, n), 1.0))
        return events

    def _duration(self, gate) -> float:
        for kind, duration in self.durations:
            if isinstance(gate, kind):
                return duration
        raise ValueError(
            f"Idle noise with durations= has no duration for {type(gate).__name__}."
        )

    def _timed_idle_events(self, circuit, layers, history, allowed, pairs):
        """
        Idle noise for the time each qubit is not driven: a moment lasts as
        long as its longest gate, a qubit idles for that minus its own gate's
        time, and the error is scaled to that time over the longest duration.
        """
        n = circuit.nqubits
        queue = circuit.queue
        longest = max(duration for _, duration in self.durations)
        error = self.acting_error
        own = [dict() for _ in layers]  # qubit -> (its gate's index, duration)
        for q in range(n):
            for moment, index in history[q]:
                own[moment][q] = (index, self._duration(queue[index]))
        events = []
        for moment, gates_on in enumerate(own):
            length = max((d for _, d in gates_on.values()), default=0.0)
            if length <= 0:
                continue
            if pairs:
                supports = [
                    ((u, v), length)
                    for u, v in self.coupling
                    if {u, v} <= allowed and u not in gates_on and v not in gates_on
                ]
            else:
                supports = [
                    ((q,), length - gates_on.get(q, (None, 0.0))[1])
                    for q in sorted(allowed)
                ]
            for support, idle in supports:
                if idle <= 0:
                    continue
                anchor = max(
                    (
                        gates_on[q][0]
                        if q in gates_on
                        else _last_before(history, q, moment)
                    )
                    for q in support
                )
                factor = idle / longest
                events.append((error.scaled(factor)._event(anchor, support, n), factor))
        return events

    def _timed_events(self, circuit: Circuit):
        """
        The error scaled to each moment's length over ``reference``, on every
        selected qubit or coupling edge, after the moment's last gate, or,
        when later gates come before that one in the queue, after the last
        gate on the event's own qubits.
        """
        n = circuit.nqubits
        allowed = set(self._qubits(n))
        pairs = _single_or_pair(self.error, "Timed") == 2
        if pairs and self.coupling is None:
            raise ValueError(
                f"Two-qubit timed noise ({type(self.error).__name__}) needs coupling=."
            )
        for u, v in self.coupling or ():
            if not (0 <= u < n and 0 <= v < n):
                raise ValueError(f"Coupling edge {(u, v)} outside a {n}-qubit circuit.")
        error = self.acting_error
        events = []
        for moment in _timed_moments(circuit, self.timing):
            if moment.length <= 0:
                continue
            if pairs:
                supports = [
                    (u, v)
                    for u, v in self.coupling
                    if {u, v} <= allowed
                    and not (self.skip_own_gate and frozenset((u, v)) in moment.pairs)
                ]
            else:
                supports = [(q,) for q in sorted(allowed)]
            if not supports:
                continue
            factor = moment.length / self.reference
            scaled = error.scaled(factor)
            for support in supports:
                if moment.anchor is not None:
                    events.append((scaled._event(moment.anchor, support, n), factor))
                    continue
                anchor = max(moment.last[q] for q in support)
                if any(moment.following[q] < anchor for q in support):
                    raise ValueError(
                        f"Timed noise on qubits {support}: the queue has a gate "
                        "of a later moment on one of them before the last gate "
                        "of this moment on the other, so no position in the "
                        "queue is the end of the moment on both. Queue the "
                        "circuit layer by layer, or put a gates.I on all its "
                        "qubits between the layers."
                    )
                events.append((scaled._event(anchor, support, n), factor))
        return events


def _coupling(coupling) -> tuple[tuple[int, int], ...]:
    edges = []
    for edge in coupling:
        u, v = (int(q) for q in edge)
        if u == v:
            raise ValueError(f"Coupling edge {edge} joins a qubit to itself.")
        edges.append((min(u, v), max(u, v)))
    return tuple(sorted(set(edges)))


def _gate_types(gate) -> tuple[type, ...] | None:
    if gate is None:
        return None
    return (gate,) if isinstance(gate, type) else tuple(gate)


def _qubit_set(qubits) -> frozenset[int] | None:
    if qubits is None:
        return None
    if isinstance(qubits, (int, np.integer)):
        qubits = (int(qubits),)
    return frozenset(int(q) for q in qubits)


# -- Rule parameters ---------------------------------------------------------------

#: Errors whose parameter is a probability of Pauli faults: a gradient needs
#: their zero-probability faults kept.
_PAULI_PARAMETER_ERRORS = (PauliError, DepolarizingError, StatePreparationError)


def _parameter_keys(rule: _Rule) -> tuple:
    """
    The keys of the rule's parameters: the labels of a :class:`PauliError`,
    ``(None,)`` for the one parameter of other errors, ``()`` for a
    :class:`KrausError` or a :class:`ReadoutError`, which have none.
    """
    if isinstance(rule.error, PauliError):
        return tuple(rule.error.probs)
    if isinstance(rule.error, (KrausError, ReadoutError)):
        return ()
    return (None,)


def _parameter_spec(error, parameter) -> tuple[tuple[str | None, str], ...] | None:
    """``parameter=`` of a rule as ``(key, name)`` pairs, validated."""
    if parameter is None:
        return None
    if isinstance(error, (KrausError, ReadoutError)):
        raise ValueError(
            f"{type(error).__name__} has no parameter to name with parameter=."
        )
    if isinstance(parameter, str):
        if not isinstance(error, PauliError):
            return ((None, parameter),)
        if len(error.probs) != 1:
            raise ValueError(
                f"PauliError {error.probs} has one parameter per label: name "
                "them with parameter={label: name}."
            )
        return ((next(iter(error.probs)), parameter),)
    if isinstance(parameter, dict):
        if not isinstance(error, PauliError):
            raise TypeError(
                f"parameter={parameter!r}: a dict names the labels of a "
                f"PauliError; name the one parameter of {type(error).__name__} "
                "with a string."
            )
        unknown = set(parameter) - set(error.probs)
        if unknown:
            raise ValueError(
                f"parameter= names labels {sorted(unknown)} that PauliError "
                f"{error.probs} does not have."
            )
        return tuple((label, str(name)) for label, name in parameter.items())
    raise TypeError(
        f"parameter={parameter!r}: use a string, or a dict for a PauliError."
    )


def _parameter_value(rule: _Rule, key) -> float:
    """The current value of the rule's parameter ``key``."""
    error = rule.error
    if isinstance(error, PauliError):
        return float(error.probs[key])
    if isinstance(error, CoherentError):
        return float(error.angle)
    if isinstance(error, DepolarizingError):
        return float(error.lam)
    if isinstance(error, AmplitudeDampingError):
        return float(error.gamma)
    if isinstance(error, StatePreparationError):
        return float(error.p)
    return float(rule.scale)  # ThermalRelaxationError


def _with_parameter_value(rule: _Rule, key, value: float) -> _Rule:
    """``rule`` with its parameter ``key`` set to ``value``."""
    error = rule.error
    if isinstance(error, PauliError):
        return replace(rule, error=PauliError({**error.probs, key: value}))
    if isinstance(error, CoherentError):
        return replace(rule, error=replace(error, angle=value))
    if isinstance(error, DepolarizingError):
        return replace(rule, error=replace(error, lam=value))
    if isinstance(error, AmplitudeDampingError):
        return replace(rule, error=replace(error, gamma=value))
    if isinstance(error, StatePreparationError):
        return replace(rule, error=replace(error, p=value))
    if value < 0:
        raise ValueError(f"Relaxation scale {value} < 0.")
    return replace(rule, scale=value)


def _is_zero(rule: _Rule, key) -> bool:
    """Whether the rule's parameter puts no weight on any fault."""
    if isinstance(rule.error, ThermalRelaxationError):
        return rule.scale * rule.error.time == 0
    if isinstance(rule.error, CoherentError):
        return False
    return _parameter_value(rule, key) == 0


def _relaxation_chi_derivative(error) -> dict:
    """
    ``d chi`` of a one-qubit relaxation event, keyed as
    :attr:`~mpstab.models.noise.noise_mpo.NoiseGradient.event_derivatives`:
    per unit of ``gamma`` for :class:`AmplitudeDampingError`, per unit of
    ``time`` for :class:`ThermalRelaxationError`.

    The channel moves population as ``rho_11 -> (1 - gamma (1 - pe)) rho_11
    + gamma pe rho_00`` and multiplies the coherences by ``c``. Its
    superoperator is linear in ``gamma`` and ``c``, so its derivative is the
    superoperator of ``d gamma`` and ``d c``, which the change of basis
    ``chi[A, B] = Tr((A x conj(B)) S) / 4`` (row-major vectorization) takes
    to the process matrix.
    """
    if isinstance(error, AmplitudeDampingError):
        if error.gamma >= 1:
            raise ValueError(
                "AmplitudeDampingError at gamma=1 has no derivative: its "
                "coherence sqrt(1 - gamma) is not differentiable there."
            )
        excited, d_gamma = 0.0, 1.0
        d_coherence = -0.5 / np.sqrt(1 - error.gamma)
    else:
        excited = error.excited_population
        d_gamma = np.exp(-error.time / error.t1) / error.t1
        # The coherences decay as exp(-time / t2), or with the damping alone
        # when t2 = 2 t1 leaves no pure dephasing.
        rate = 1 / error.t2 if error.t2 < 2 * error.t1 else 1 / (2 * error.t1)
        d_coherence = -rate * np.exp(-error.time * rate)
    change = np.zeros((4, 4))
    change[0, 0], change[0, 3] = -excited * d_gamma, (1 - excited) * d_gamma
    change[3, 0], change[3, 3] = excited * d_gamma, -(1 - excited) * d_gamma
    change[1, 1] = change[2, 2] = d_coherence
    keyed = {}
    for a in PAULI_LABELS:
        for b in PAULI_LABELS:
            if a > b or a == b == "I":
                continue
            basis = np.kron(PAULI_MATRICES[a], PAULI_MATRICES[b].conj())
            value = np.trace(basis @ change) / 4
            keyed[a if a == b else (a, b)] = (
                float(value.real) if a == b else complex(value)
            )
    return keyed


def _rule_derivative_of_event(rule, key, event, factor, derivative, chi_cache):
    """
    The derivative of the value with respect to the rule's parameter ``key``
    through one event, scaled by ``factor`` from the rule's error, given the
    event's own ``derivative`` from ``event_derivatives``.
    """
    error = rule.error
    if isinstance(error, CoherentError):
        return factor * float(derivative)
    if isinstance(error, PauliError):
        return factor * float(derivative.get(key, 0.0))
    if isinstance(error, StatePreparationError):
        return float(derivative.get("X", 0.0))
    if isinstance(error, DepolarizingError):
        width = len(event.qubits)
        return factor * sum(float(v) for v in derivative.values()) / 4**width
    # A relaxation: chi depends on the event's gamma or time.
    if factor not in chi_cache:
        if isinstance(error, AmplitudeDampingError):
            acting = error.scaled(factor)
            chain = factor  # d gamma_event / d gamma
        else:
            acting = error.scaled(rule.scale * factor)
            chain = error.time * factor  # d time_event / d scale
        chi_cache[factor] = {
            k: chain * v for k, v in _relaxation_chi_derivative(acting).items()
        }
    return sum(
        float(np.real(np.conj(derivative.get(k, 0.0)) * change))
        for k, change in chi_cache[factor].items()
    )


# -- Serialization ---------------------------------------------------------------


def _gate_name(kind: type) -> str:
    """The name of a qibo gate class, as :func:`_gate_class` reads it back."""
    if getattr(gates, kind.__name__, None) is not kind:
        raise ValueError(
            f"{kind!r} is not a class of qibo.gates: a stored noise model names "
            "its gates by their qibo class."
        )
    return kind.__name__


def _gate_class(name: str) -> type:
    kind = getattr(gates, name, None)
    if not isinstance(kind, type):
        raise ValueError(f"qibo.gates has no gate class {name!r}.")
    return kind


#: The errors a stored model can hold, by name.
_ERROR_TYPES = {
    cls.__name__: cls
    for cls in (
        PauliError,
        DepolarizingError,
        CoherentError,
        KrausError,
        AmplitudeDampingError,
        ThermalRelaxationError,
        ReadoutError,
        StatePreparationError,
    )
}


def _error_to_dict(error) -> dict:
    if isinstance(error, KrausError):
        return {
            "type": "KrausError",
            "operators": [
                {"real": k.real.tolist(), "imag": k.imag.tolist()}
                for k in error.operators
            ],
        }
    data = {"type": type(error).__name__}
    for name in error.__dataclass_fields__:
        value = getattr(error, name)
        if isinstance(value, dict):
            value = {label: float(p) for label, p in value.items()}
        elif isinstance(value, (float, np.floating)):
            value = float(value)
        elif isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            value = int(value)
        data[name] = value
    return data


def _error_from_dict(data: dict):
    data = dict(data)
    kind = data.pop("type")
    if kind not in _ERROR_TYPES:
        raise ValueError(f"Unknown error type {kind!r}; known: {sorted(_ERROR_TYPES)}.")
    if kind == "KrausError":
        return KrausError(
            [np.array(k["real"]) + 1j * np.array(k["imag"]) for k in data["operators"]]
        )
    return _ERROR_TYPES[kind](**data)


def _rule_to_dict(rule: _Rule) -> dict:
    def pairs(items):
        return None if items is None else [list(item) for item in items]

    return {
        "kind": rule.kind,
        "error": _error_to_dict(rule.error),
        "gate": None if rule.gate is None else [_gate_name(k) for k in rule.gate],
        "qubits": None if rule.qubits is None else sorted(rule.qubits),
        "coupling": pairs(rule.coupling),
        "durations": (
            None
            if rule.durations is None
            else [[_gate_name(k), float(d)] for k, d in rule.durations]
        ),
        "on": None if rule.on is None else list(rule.on),
        "timing": None if rule.timing is None else rule.timing.to_dict(),
        "reference": rule.reference,
        "skip_own_gate": rule.skip_own_gate,
        "parameter": pairs(rule.parameter),
        "scale": float(rule.scale),
    }


def _rule_from_dict(data: dict) -> _Rule:
    def pairs(items):
        return None if items is None else tuple(tuple(item) for item in items)

    return _Rule(
        kind=data["kind"],
        error=_error_from_dict(data["error"]),
        gate=(
            None
            if data["gate"] is None
            else tuple(_gate_class(name) for name in data["gate"])
        ),
        qubits=_qubit_set(data["qubits"]),
        coupling=pairs(data["coupling"]),
        durations=(
            None
            if data["durations"] is None
            else tuple((_gate_class(name), d) for name, d in data["durations"])
        ),
        on=None if data["on"] is None else tuple(data["on"]),
        timing=None if data["timing"] is None else _Timing.from_dict(data["timing"]),
        reference=data["reference"],
        skip_own_gate=data["skip_own_gate"],
        parameter=pairs(data["parameter"]),
        scale=data["scale"],
    )


@dataclass
class NoiseModel:
    """
    Noise attached to a circuit, built rule by rule as in qibo.

    - :meth:`add` puts an error right after each matching gate, or, for
      :class:`ReadoutError` and :class:`StatePreparationError`, on the measured
      bits and on the initial state.
    - :meth:`add_crosstalk` puts it on the spectators of each matching gate:
      the qubits coupled to the gate but not acted on by it.
    - :meth:`add_idle` puts it on the qubits left idle in each moment of the
      circuit.
    - :meth:`add_timed` puts it on chosen qubits or coupled pairs at the end
      of every moment, scaled to the moment's duration, whether the qubits
      are driven or not: relaxation, or an always-on ``ZZ`` coupling.

    Pass the model to :meth:`~mpstab.HSMPO.noisy_expectation`; :meth:`apply`
    gives the same noisy circuit as a qibo density-matrix circuit, for exact
    reference values.

    Rules given a ``parameter=`` name are the parameters of a fit:
    :meth:`parameters` lists their values, :meth:`with_parameters` sets
    them, and :meth:`~mpstab.HSMPO.noisy_gradient` gives the derivative with
    respect to each
    (:attr:`~mpstab.models.noise.noise_mpo.NoiseGradient.parameter_derivatives`).
    Rules sharing a name share the parameter. :meth:`to_dict` and
    :meth:`from_dict` store the model as JSON.

    Attributes:
        rules: the rules added so far, in order.

    Example::

        from qibo import gates
        from mpstab import (
            HSMPO,
            AmplitudeDampingError,
            CoherentError,
            DepolarizingError,
            NoiseModel,
            PauliError,
        )
        from mpstab.models.ansatze import KickedIsing

        chain = [(0, 1), (1, 2), (2, 3)]
        noise = NoiseModel()
        noise.add(DepolarizingError(1e-3))                     # after every gate
        noise.add(PauliError({"ZZ": 5e-4}), gates.CNOT)        # correlated, on CNOTs
        noise.add(CoherentError("ZZ", 0.02), gates.CNOT)       # residual coupling
        noise.add(PauliError({"Z": 1e-3}), gates.RX, qubits=[0, 1])
        noise.add_crosstalk(PauliError({"ZZ": 1e-3}), chain, gates.CNOT)
        noise.add_idle(AmplitudeDampingError(1e-3))            # T1 while idle

        hs = HSMPO(KickedIsing(nqubits=4, n_steps=1, theta_h=0.7))
        ideal = hs.expectation("ZIIZ")
        noisy, error = hs.noisy_expectation(
            observable="ZIIZ", noise=noise, return_error=True
        )
        print(f"{ideal:+.4f} -> {noisy:+.4f} +- {error:.4f}")
    """

    rules: list[_Rule] = field(default_factory=list)

    def add(
        self,
        error: Error,
        gate: type | Sequence[type] | None = None,
        qubits: int | Sequence[int] | None = None,
        on: int | Sequence[int] | None = None,
        parameter: str | dict[str, str] | None = None,
    ) -> NoiseModel:
        """
        Put ``error`` after every gate of type ``gate`` (all gates if ``None``).

        Args:
            error: the error to insert. Readout and preparation errors take no
                gate.
            gate: qibo gate class, or sequence of them; only gates of these
                types get the error. Measurements never do.
            qubits: restrict the error to these qubits. A single-qubit error
                acts only on the gate's qubits in this set; an error spanning
                the whole gate applies only to gates entirely inside it.
            on: with ``qubits``, the error follows only the gates on exactly
                the qubits ``qubits``, in any order, and acts on the qubits
                ``on`` alone, in the order given: a single-qubit error on
                each, a wider one jointly. So
                ``add(CoherentError("Z", 0.01), gates.CZ, qubits=(0, 1), on=0)``
                rotates qubit 0 after every CZ on the pair, ``CZ(1, 0)``
                included, and nothing else.
            parameter: name of the error's parameter, for fits (see
                :meth:`parameters`): its ``angle``, ``lam``, ``gamma`` or
                ``p``; a dict ``{label: name}`` for the probabilities of a
                :class:`PauliError` (a string if it has one label); and for a
                :class:`ThermalRelaxationError` a scale of its time, 1 as
                given. Rules sharing a name share the parameter, and must
                give it the same value.

        Returns:
            ``self``, so calls can be chained.

        Raises:
            TypeError: if ``error`` is not an mpstab error.
            ValueError: if a :class:`ReadoutError` or a
                :class:`StatePreparationError` is given a ``gate`` or ``on``,
                if ``on`` comes without ``qubits`` or leaves them, or if a
                shared parameter gets another value.

        Example::

            from qibo import gates
            from mpstab import CoherentError, NoiseModel

            noise = NoiseModel()
            # The Z phase each qubit of the coupler (0, 1) picks up in a CZ,
            # and their ZZ phase, each a parameter of its own.
            noise.add(CoherentError("Z", 0.02), gates.CZ, qubits=(0, 1), on=0,
                      parameter="z0")
            noise.add(CoherentError("Z", -0.01), gates.CZ, qubits=(0, 1), on=1,
                      parameter="z1")
            noise.add(CoherentError("ZZ", 0.03), gates.CZ, qubits=(0, 1),
                      parameter="zz01")
            print(noise.parameters())  # {'z0': 0.02, 'z1': -0.01, 'zz01': 0.03}
        """
        self._check(error, _GATE_ERRORS + _UNANCHORED_ERRORS)
        if isinstance(error, _UNANCHORED_ERRORS):
            if gate is not None or on is not None:
                raise ValueError(
                    f"{type(error).__name__} acts on the measured bits or the "
                    "initial state, not after a gate: add it without a gate, "
                    "optionally with qubits=."
                )
            kind = "readout" if isinstance(error, ReadoutError) else "preparation"
        else:
            kind = "gate"
        qubit_set = _qubit_set(qubits)
        on_qubits = None
        if on is not None:
            on_qubits = _qubit_tuple(on)
            if qubit_set is None:
                raise ValueError(
                    "on= needs qubits=, the qubits of the gates the error follows."
                )
            if not set(on_qubits) <= qubit_set or len(set(on_qubits)) != len(on_qubits):
                raise ValueError(
                    f"on={on} must be distinct qubits among qubits={sorted(qubit_set)}."
                )
            _supports(error, on_qubits)  # validates the width
        self._append(
            _Rule(
                kind,
                error,
                _gate_types(gate),
                qubit_set,
                on=on_qubits,
                parameter=_parameter_spec(error, parameter),
            )
        )
        return self

    def add_crosstalk(
        self,
        error: GateError,
        coupling: Iterable[tuple[int, int]],
        gate: type | Sequence[type] | None = None,
        parameter: str | dict[str, str] | None = None,
    ) -> NoiseModel:
        """
        Put ``error`` on the spectators of every gate of type ``gate``.

        A spectator is a qubit coupled to one of the gate's qubits without
        being acted on by the gate. A single-qubit error acts on each
        spectator; a two-qubit one acts on each ``(gate qubit, spectator)``
        edge, in that order, as ``ZZ`` crosstalk from a driven qubit does.

        Args:
            error: the error, on one qubit or on two.
            coupling: the coupling graph, as qubit pairs.
            gate: qibo gate class, or sequence of them; only gates of these
                types cause the crosstalk.
            parameter: name of the error's parameter, for fits, as in
                :meth:`add`.

        Returns:
            ``self``, so calls can be chained.
        """
        self._check(error, _GATE_ERRORS)
        self._append(
            _Rule(
                "crosstalk",
                error,
                _gate_types(gate),
                coupling=_coupling(coupling),
                parameter=_parameter_spec(error, parameter),
            )
        )
        return self

    def add_idle(
        self,
        error: GateError,
        qubits: int | Sequence[int] | None = None,
        coupling: Iterable[tuple[int, int]] | None = None,
        durations: dict[type, float] | None = None,
        parameter: str | dict[str, str] | None = None,
    ) -> NoiseModel:
        """
        Put ``error`` on the qubits left idle in each moment of the circuit.

        Moments are an in-order layering of the gate queue: a gate lands one
        moment after the last gate on any of its qubits, and never before the
        gate queued ahead of it, so a circuit queued layer by layer gets its
        layers as moments. The ansatze of :mod:`mpstab.models.ansatze` are
        queued that way; for a circuit with more moments than its depth a
        warning says so, and the circuit is not reordered. A single-qubit
        error acts on every idle qubit of every moment, before its first gate
        and after its last one included. A two-qubit error,
        such as an always-on ``ZZ`` coupling, acts on each ``coupling`` edge
        whose two qubits are both idle.

        Without ``durations`` every moment counts the same and ``error`` is the
        error of one moment. With them, a moment lasts as long as its longest
        gate, and a qubit idles for that time minus its own gate's, so a
        layer of virtual ``RZ`` (duration 0) adds nothing and a qubit next to
        a long two-qubit gate idles through it; ``error`` is then the error
        for the longest duration given, scaled by ``error.scaled`` to each
        idle time (exact for relaxation times and coherent angles, to first
        order for probabilities).

        For noise that acts whether the qubits are driven or not, with
        durations per gate instance, virtual gates that take no moment and
        barriers, use :meth:`add_timed`.

        Args:
            error: the error, on one qubit or on two.
            qubits: restrict the error to these qubits.
            coupling: the coupling graph, needed by two-qubit errors.
            durations: gate type to its duration, in any unit; every gate type
                of the circuit needs one.
            parameter: name of the error's parameter, for fits, as in
                :meth:`add`.

        Returns:
            ``self``, so calls can be chained.

        Example::

            from qibo import gates
            from mpstab import NoiseModel, ThermalRelaxationError

            idle = ThermalRelaxationError(t1=100e-6, t2=80e-6, time=150e-9)
            noise = NoiseModel().add_idle(
                idle, durations={gates.CZ: 150e-9, gates.RX: 30e-9, gates.RZ: 0.0}
            )
        """
        self._check(error, _GATE_ERRORS)
        self._append(
            _Rule(
                "idle",
                error,
                qubits=_qubit_set(qubits),
                coupling=None if coupling is None else _coupling(coupling),
                durations=None if durations is None else tuple(durations.items()),
                parameter=_parameter_spec(error, parameter),
            )
        )
        return self

    def add_timed(
        self,
        error: GateError,
        durations: dict,
        reference: float,
        qubits: int | Sequence[int] | None = None,
        coupling: Iterable[tuple[int, int]] | None = None,
        spacing: dict[type, float] | None = None,
        skip_own_gate: bool = True,
        time_unit: str = "ns",
        parameter: str | dict[str, str] | None = None,
    ) -> NoiseModel:
        """
        Put ``error``, scaled to the duration of each moment, at the end of
        every moment on every selected qubit, or on every ``coupling`` edge,
        whether or not the qubits play a gate in that moment: thermal
        relaxation, which acts on driven and idle qubits alike, or an
        always-on ``ZZ`` coupling, which also acts while its qubits are
        driven.

        The moments are qibo's, ``circuit.queue.moments``, of the gates that
        take time: each gate goes in the first moment where all its qubits
        are free. Three gates need care:

        - a gate of duration 0, such as a virtual ``RZ``, is left out, so it
          takes no moment and does not delay the next gates on its qubits;
        - a ``gates.I`` on several qubits is a barrier: in qibo it takes a
          moment on all its qubits, with no duration here, so the next gate on
          any of them starts a new moment. Put one between the layers of a
          circuit to keep them apart. A ``gates.I`` on one qubit is a gate
          like any other, which needs a duration;
        - a ``gates.Align(q, delay=...)`` holds qubit ``q`` for its delay,
          like a gate, and acts as the identity: a wait, such as the one
          before the readout. qibo gives the delay in nanoseconds; it is
          converted to ``time_unit``, the unit of ``durations``.

        A moment lasts as long as its longest gate, spacing included. A
        single-qubit error acts on each selected qubit (all by default) in
        every moment; a two-qubit error acts on each ``coupling`` edge with
        both qubits selected, as ``(min, max)``, except, with
        ``skip_own_gate``, in the moments where a two-qubit gate acts on
        exactly that edge. The events of a moment act after its last gate in
        the queue, in the order of the rules, as when the circuit is queued
        layer by layer. When a gate of a later moment comes before that one
        in the queue, qibo having moved a gate back into an earlier moment,
        each event acts instead after the last gate on its own qubits up to
        that moment; events on different qubits may then act in another order
        than the rules', and a two-qubit event with no such place before the
        next moments raises. Queue the circuit layer by layer, or put a
        ``gates.I`` on all its qubits between the layers, to avoid both. The
        noise after the last moment, such as relaxation during the readout,
        comes from a final ``Align`` on every qubit.

        Each event is ``error.scaled(length / reference)``: exact for the
        time of a :class:`ThermalRelaxationError` and for the angle of a
        :class:`CoherentError`, to first order for probabilities. The rule
        adds one event per moment and selected qubit or edge, the noise asked
        for and nothing more.

        Args:
            error: the error of a moment lasting ``reference``, on one qubit
                or on two. A :class:`KrausError` has no strength to scale and
                is refused.
            durations: the duration of each gate, in ``time_unit``, as
                ``{gate class: duration}``, such as ``{gates.RX: 40}``, or for
                one gate as ``{(gate class, qubits): duration}``, such as
                ``{(gates.CZ, (0, 1)): 220, (gates.RX, 3): 48}``. The most
                specific entry wins: one on the gate's qubits in their order,
                then in any order for a symmetric gate such as ``CZ``, then the
                one of the gate's most specific class. A gate of the circuit
                with no entry raises; a ``gates.Align`` needs none.
            reference: the duration ``error`` describes, in ``time_unit``.
            qubits: the qubits of a single-qubit error, or the qubits both
                ends of a coupling edge must be in; all by default.
            coupling: the coupled pairs, needed by two-qubit errors.
            spacing: ``{gate class: time}`` added after every gate of that
                class that takes time, such as the pause after a CZ.
            skip_own_gate: for a two-qubit error, leave out the moments in
                which a two-qubit gate acts on exactly that edge.
            time_unit: unit of ``durations``, ``reference`` and ``spacing``:
                ``"ns"`` (the default), ``"us"``, ``"ms"`` or ``"s"``. It
                only matters to convert the delay of a ``gates.Align``.
            parameter: name of the error's parameter, for fits, as in
                :meth:`add`. The events depend on it through
                ``error.scaled``.

        Returns:
            ``self``, so calls can be chained.

        Raises:
            ValueError: on a non-positive ``reference``, an unknown
                ``time_unit``, a negative duration, or a two-qubit error
                without ``coupling``; when the events are placed, on a gate
                with no duration, or a two-qubit event with no place in the
                queue.

        Example::

            import numpy as np
            from qibo import Circuit, gates
            from mpstab import CoherentError, NoiseModel, ThermalRelaxationError

            circuit = Circuit(3)
            for q in range(3):
                circuit.add(gates.RX(q, theta=0.3))
            circuit.add(gates.I(0, 1, 2))  # barrier
            circuit.add(gates.RZ(1, theta=0.2))  # virtual: no moment
            circuit.add(gates.CZ(0, 1))
            circuit.add(gates.I(0, 1, 2))
            for q in range(3):
                circuit.add(gates.Align(q, delay=500))  # wait before readout

            durations = {gates.RX: 40, (gates.RX, 2): 48, gates.RZ: 0,
                         (gates.CZ, (0, 1)): 220}
            noise = NoiseModel()
            # Always-on ZZ of 50 kHz on both edges, in ns: pi * xi * t.
            noise.add_timed(
                CoherentError("ZZ", np.pi * 50e3 * 1e-9),
                durations=durations,
                reference=1.0,
                coupling=[(0, 1), (1, 2)],
                spacing={gates.CZ: 20},
            )
            # Relaxation of every qubit, driven or idle, with one scale.
            for q, (t1, t2) in enumerate([(80e3, 60e3), (90e3, 70e3), (70e3, 50e3)]):
                noise.add_timed(
                    ThermalRelaxationError(t1=t1, t2=t2, time=1.0),
                    durations=durations,
                    reference=1.0,
                    qubits=q,
                    spacing={gates.CZ: 20},
                    parameter="relax",
                )
            # Moments of 48, 240 and 500 ns; no ZZ on (0, 1) during its CZ.
            print(len(noise.events(circuit)))  # 5 ZZ + 9 relaxations
        """
        self._check(error, _GATE_ERRORS)
        if isinstance(error, KrausError):
            raise TypeError(
                "KrausError has no strength to scale with the duration of a "
                "moment: use ThermalRelaxationError or AmplitudeDampingError."
            )
        if not reference > 0:
            raise ValueError(f"reference={reference}: the duration must be > 0.")
        rule = _Rule(
            "timed",
            error,
            qubits=_qubit_set(qubits),
            coupling=None if coupling is None else _coupling(coupling),
            timing=_Timing.build(durations, spacing, time_unit),
            reference=float(reference),
            skip_own_gate=bool(skip_own_gate),
            parameter=_parameter_spec(error, parameter),
        )
        if _single_or_pair(error, "Timed") == 2 and rule.coupling is None:
            raise ValueError(
                f"Two-qubit timed noise ({type(error).__name__}) needs coupling=."
            )
        self._append(rule)
        return self

    @staticmethod
    def _check(error, allowed):
        if not isinstance(error, allowed):
            names = ", ".join(cls.__name__ for cls in allowed)
            raise TypeError(
                f"{type(error).__name__} is not a mpstab error accepted here; "
                f"use one of {names}."
            )

    def _append(self, rule: _Rule):
        """Add ``rule``, checking that a shared parameter keeps one value."""
        known = self.parameters()
        for key, name in rule.parameter or ():
            value = _parameter_value(rule, key)
            if name in known and not np.isclose(
                known[name], value, rtol=1e-9, atol=1e-15
            ):
                raise ValueError(
                    f"Parameter {name!r} is {known[name]} in another rule but "
                    f"{value} in this one: rules sharing a parameter need the "
                    "same value."
                )
            known.setdefault(name, value)
        self.rules.append(rule)

    def parameters(self) -> dict[str, float]:
        """
        The value of each named parameter (``parameter=`` of the rules), in
        the order they first appear: the angle of a :class:`CoherentError`,
        ``lam`` of a :class:`DepolarizingError`, a probability of a
        :class:`PauliError`, ``gamma`` of an :class:`AmplitudeDampingError`,
        ``p`` of a :class:`StatePreparationError`, and the scale of the time
        of a :class:`ThermalRelaxationError`, 1 as added.

        Returns:
            ``{name: value}``.

        Example::

            from qibo import gates
            from mpstab import DepolarizingError, NoiseModel, ThermalRelaxationError

            noise = NoiseModel()
            noise.add(DepolarizingError(0.01), gates.CZ, parameter="p_cz")
            for q, t1 in enumerate([50e3, 60e3]):
                noise.add(
                    ThermalRelaxationError(t1=t1, t2=t1, time=40.0),
                    gates.RX,
                    qubits=q,
                    parameter="relax",
                )
            print(noise.parameters())  # {'p_cz': 0.01, 'relax': 1.0}
            stronger = noise.with_parameters({"relax": 1.5})
        """
        values: dict[str, float] = {}
        for rule in self.rules:
            for key, name in rule.parameter or ():
                values.setdefault(name, _parameter_value(rule, key))
        return values

    def with_parameters(self, values: dict[str, float]) -> NoiseModel:
        """
        A copy with the named parameters set to ``values``, the others kept:
        each value replaces the parameter in every rule that shares its name.
        For a :class:`ThermalRelaxationError` the value is the scale of the
        time it was added with, not a factor on the current one.

        Args:
            values: ``{name: value}``, a subset of :meth:`parameters`.

        Returns:
            The new :class:`NoiseModel`.

        Raises:
            ValueError: on a name no rule has, or a value outside the range
                of its error (a negative probability, for instance).
        """
        unknown = set(values) - set(self.parameters())
        if unknown:
            raise ValueError(
                f"No rule has the parameters {sorted(unknown)}; the model has "
                f"{list(self.parameters())}."
            )
        rules = []
        for rule in self.rules:
            for key, name in rule.parameter or ():
                if name in values:
                    rule = _with_parameter_value(rule, key, float(values[name]))
            rules.append(rule)
        return NoiseModel(rules)

    def scaled(self, factor: float) -> NoiseModel:
        """
        A copy with every error's strength multiplied by ``factor``: its
        probabilities, coherent angles, damping rates or relaxation times, for
        noise-strength sweeps such as zero-noise extrapolation.
        """
        return NoiseModel([rule.scaled(factor) for rule in self.rules])

    def events(self, circuit: Circuit) -> list[NoiseEvent]:
        """The model resolved on ``circuit``: one event per inserted error."""
        return self._sourced_events(circuit)[0]

    def _sourced_events(self, circuit: Circuit):
        """
        The events, and for each the index of its rule and the factor its
        rule's error was scaled by (:meth:`_Rule.sourced_events`).
        """
        events, sources = [], []
        for rule_index, rule in enumerate(self.rules):
            for event, factor in rule.sourced_events(circuit):
                events.append(event)
                sources.append((rule_index, factor))
        return events, sources

    def _check_differentiable(self):
        """
        Raise if a named relaxation is at zero strength: its events then
        carry no faults whose derivatives a gradient could give.
        """
        for rule_index, rule in enumerate(self.rules):
            for key, name in rule.parameter or ():
                if isinstance(
                    rule.error, (AmplitudeDampingError, ThermalRelaxationError)
                ) and _is_zero(rule, key):
                    raise ValueError(
                        f"Parameter {name!r} of rule {rule_index} "
                        f"({type(rule.error).__name__}) is at zero strength, "
                        "where its channel is the identity and gives no "
                        "derivative: start it above zero."
                    )

    def _rule_derivatives(self, events, sources, event_derivatives, zeros_kept):
        """
        :attr:`~mpstab.models.noise.noise_mpo.NoiseGradient.rule_derivatives`
        from the derivatives of the events, by the chain rule.
        """
        accumulated: dict[int, dict] = {}
        for rule_index, rule in enumerate(self.rules):
            keys = [
                key
                for key in _parameter_keys(rule)
                if not _is_zero(rule, key)
                or (zeros_kept and isinstance(rule.error, _PAULI_PARAMETER_ERRORS))
            ]
            if keys:
                accumulated[rule_index] = {key: 0.0 for key in keys}
        chi_caches: dict[int, dict] = {}
        for event_index, derivative in event_derivatives.items():
            rule_index, factor = sources[event_index]
            if rule_index not in accumulated:
                continue
            rule = self.rules[rule_index]
            for key in accumulated[rule_index]:
                accumulated[rule_index][key] += _rule_derivative_of_event(
                    rule,
                    key,
                    events[event_index],
                    factor,
                    derivative,
                    chi_caches.setdefault(rule_index, {}),
                )
        return {
            rule_index: (
                derivatives
                if isinstance(self.rules[rule_index].error, PauliError)
                else derivatives[None]
            )
            for rule_index, derivatives in accumulated.items()
        }

    def to_dict(self) -> dict:
        """
        The model as plain data that ``json.dump`` can write: every rule with
        its error, gates, qubits, durations and parameter names, gate classes
        by their qibo name. :meth:`from_dict` reads it back.

        Returns:
            ``{"rules": [...]}``, one dict per rule, in order.

        Raises:
            ValueError: if a rule names a gate class that is not one of
                ``qibo.gates``.

        Example::

            import json
            from qibo import gates
            from mpstab import CoherentError, DepolarizingError, NoiseModel

            noise = NoiseModel()
            noise.add(DepolarizingError(0.01), gates.CZ, parameter="p_cz")
            noise.add_timed(
                CoherentError("ZZ", 1e-4),
                durations={gates.RX: 40, gates.CZ: 200},
                reference=1.0,
                coupling=[(0, 1)],
            )
            text = json.dumps(noise.to_dict())
            stored = NoiseModel.from_dict(json.loads(text))
            assert stored.parameters() == noise.parameters()
        """
        return {"rules": [_rule_to_dict(rule) for rule in self.rules]}

    @classmethod
    def from_dict(cls, data: dict) -> NoiseModel:
        """
        The model :meth:`to_dict` stored.

        Args:
            data: the dict :meth:`to_dict` returned, possibly through JSON.

        Returns:
            The :class:`NoiseModel`.

        Raises:
            ValueError: on an unknown error type or gate class, or on rules
                sharing a parameter with different values.
        """
        model = cls()
        for rule in data["rules"]:
            model._append(_rule_from_dict(rule))
        return model

    def _parameter_derivatives(self, rule_derivatives) -> dict[str, float]:
        """The derivative with respect to each named parameter, summed over its rules."""
        result = {name: 0.0 for name in self.parameters()}
        for rule_index, rule in enumerate(self.rules):
            for key, name in rule.parameter or ():
                derivative = rule_derivatives[rule_index]
                result[name] += derivative[key] if key is not None else derivative
        return result

    def readout_maps(self, nqubits: int) -> tuple[np.ndarray, np.ndarray]:
        """
        The readout errors of each qubit as ``(scale, offset)``, each of shape
        ``(nqubits,)``: a measured Pauli factor ``P`` on qubit ``q`` reads as
        ``scale[q] P + offset[q] I``. Ones and zeros where there is no readout
        noise.
        """
        scale, offset = np.ones(nqubits), np.zeros(nqubits)
        for rule in self.rules:
            if rule.kind != "readout":
                continue
            c = 1 - rule.error.p0 - rule.error.p1
            a = rule.error.p1 - rule.error.p0
            for q in rule._qubits(nqubits):
                scale[q], offset[q] = c * scale[q], c * offset[q] + a
        return scale, offset

    def readout_attenuation(self, nqubits: int) -> np.ndarray:
        """
        The ``scale`` of :meth:`readout_maps`: the product of ``1 - p0 - p1``
        over the readout errors on each qubit, shape ``(nqubits,)``.
        """
        return self.readout_maps(nqubits)[0]

    def readout_observable(self, observable, nqubits: int) -> tuple[float, dict]:
        """
        ``observable`` as ``(constant, {pauli: coefficient})``, as
        :func:`~mpstab.hamiltonians.pauli_terms` returns it, with the readout
        errors folded in (:meth:`readout_maps`).

        A symmetric error only rescales the terms. An asymmetric one expands a
        term with ``w`` non-identity factors on asymmetric qubits into its
        ``2**w`` subterms, the empty one adding to the constant.
        """
        constant, terms = pauli_terms(observable, nqubits)
        scale, offset = self.readout_maps(nqubits)
        result: dict[str, float] = {}
        for pauli, coefficient in terms.items():
            support = [q for q, p in enumerate(pauli) if p != "I"]
            branching = [q for q in support if offset[q] != 0]
            fixed = coefficient * float(
                np.prod([scale[q] for q in support if offset[q] == 0])
            )
            for kept in product((True, False), repeat=len(branching)):
                value, labels = fixed, list(pauli)
                for q, keep in zip(branching, kept):
                    if keep:
                        value *= scale[q]
                    else:
                        value *= offset[q]
                        labels[q] = "I"
                label = "".join(labels)
                if set(label) == {"I"}:
                    constant += value
                else:
                    result[label] = result.get(label, 0.0) + value
        return constant, result

    def apply(self, circuit: Circuit) -> Circuit:
        """
        ``circuit`` with the noise inserted, as a qibo density-matrix circuit:
        Pauli errors as ``PauliNoiseChannel``, coherent ones as unitaries and
        the others as ``KrausChannel``.

        Readout errors act on the measured bits, not on the state, so they are
        not part of this circuit: apply them to the observable with
        :meth:`readout_observable`.
        """
        by_gate = {}
        for event in self.events(circuit):
            by_gate.setdefault(event.after_gate, []).append(event)
        noisy = Circuit(circuit.nqubits, density_matrix=True)
        for event in by_gate.get(-1, ()):
            noisy.add(_qibo_gate(event))
        for index, gate in enumerate(circuit.queue):
            noisy.add(gate)
            for event in by_gate.get(index, ()):
                noisy.add(_qibo_gate(event))
        return noisy


def _qibo_gate(event: NoiseEvent):
    if isinstance(event, PauliChannel):
        return gates.PauliNoiseChannel(event.qubits, list(event.probs.items()))
    if isinstance(event, KrausChannel):
        return gates.KrausChannel(event.qubits, list(event.kraus))
    support = [q for q, p in enumerate(event.generator) if p != "I"]
    matrix = pauli_matrix("".join(event.generator[q] for q in support))
    unitary = (
        np.cos(event.angle / 2) * np.eye(len(matrix))
        - 1j * np.sin(event.angle / 2) * matrix
    )
    return gates.Unitary(unitary, *support)
