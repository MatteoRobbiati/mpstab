"""
What noise and its mitigation cost a measured Pauli string, for the shot counts
of :meth:`~mpstab.evolutors.hqsmpo.HQSMPO.recipe`.

A string ``P`` measured after a noisy circuit has its signal damped by a
fidelity ``f_P``, and its readout by ``r_P``, the product of
``1 - p0 - p1`` over the qubits it is measured on. Mitigation restores the
signal at a cost in variance: a measured string enters the single-shot
variance with the factor ``m(f_P) / r_P**2``, ``m`` set by :class:`Mitigation`.

:func:`string_fidelities` computes ``f_P`` from a
:class:`~mpstab.models.noise.NoiseModel`, the Pauli twirl of its channels
propagated back through the circuit. For a Clifford circuit under Pauli noise
the damping is exact, ``<P>_noisy = f_P <P>``. A non-Clifford rotation by
``theta`` sends a string that anticommutes with it to two, with weights
``|cos theta|`` and ``|sin theta|``; ``f_P`` is then the average over
``replicas`` Clifford paths sampled with these weights, an estimate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from qibo import Circuit, gates

from mpstab.models.noise.events import CoherentRotation, KrausChannel, PauliChannel
from mpstab.models.noise.model import NoiseModel
from mpstab.qpu.synthesis.utils import CLIFFORD_CONJUGATION, qibo_gate_to_gates

#: ``U^dag P U`` for every Clifford gate name of the gate-list format,
#: ``{name: {local: image}}``, signs dropped: fidelities only see commutation.
_BACKWARD = {
    name: {image: local for local, (image, _) in table.items()}
    for name, table in CLIFFORD_CONJUGATION.items()
}

#: The Pauli a rotation axis multiplies a letter into, ``{(axis, letter): product}``,
#: for the letters that anticommute with the axis.
_PRODUCT = {
    ("X", "Y"): "Z",
    ("X", "Z"): "Y",
    ("Y", "X"): "Z",
    ("Y", "Z"): "X",
    ("Z", "X"): "Y",
    ("Z", "Y"): "X",
}


@dataclass(frozen=True)
class Mitigation:
    """
    How the damped signal of a string is restored, and its variance factor
    ``m(f)`` on a signal damped by ``f``.

    - ``"rescaling"``: divide by a calibrated ``f``, ``m = f**-2``.
    - ``"zne"``: exponential extrapolation from the noise scales ``scales``,
      ``prod_i <P>_{lambda_i}**c_i`` with the Richardson coefficients ``c_i``
      (``sum c_i = 1``, ``sum c_i lambda_i = 0``), unbiased on a signal
      ``f**lambda``: ``m = sum_i c_i**2 f**(-2 lambda_i)``.
    - ``"pec"``: probabilistic error cancellation, ``m = f**-4``, taking the
      overhead ``gamma`` of the inverse channel as ``f**-2``.

    Attributes:
        name: ``"rescaling"``, ``"zne"`` or ``"pec"``.
        scales: the noise scales of ``"zne"``.
    """

    name: str = "rescaling"
    scales: tuple = (1, 3)

    def __post_init__(self):
        if self.name not in ("rescaling", "zne", "pec"):
            raise ValueError(
                f"Unknown mitigation {self.name!r}: use 'rescaling', 'zne' or 'pec'."
            )
        scales = tuple(float(s) for s in self.scales)
        if self.name == "zne" and (len(scales) < 2 or len(set(scales)) < len(scales)):
            raise ValueError(f"ZNE needs two or more distinct scales, got {scales}.")
        object.__setattr__(self, "scales", scales)

    @property
    def coefficients(self) -> np.ndarray:
        """The Richardson coefficients of :attr:`scales`, for ``"zne"``."""
        scales = np.asarray(self.scales)
        return np.array(
            [
                np.prod([other / (other - scale) for other in scales if other != scale])
                for scale in scales
            ]
        )

    def factor(self, fidelity) -> np.ndarray:
        """The variance factor ``m(f)``, elementwise; ``inf`` where ``f = 0``."""
        f = np.abs(np.asarray(fidelity, dtype=float))
        with np.errstate(divide="ignore"):
            if self.name == "rescaling":
                return f**-2.0
            if self.name == "pec":
                return f**-4.0
            return sum(
                c**2 * f ** (-2.0 * s) for c, s in zip(self.coefficients, self.scales)
            )


def resolve_mitigation(mitigation) -> Mitigation:
    """A :class:`Mitigation` from itself or its name."""
    return mitigation if isinstance(mitigation, Mitigation) else Mitigation(mitigation)


def readout_scales(
    strings: Sequence[str], noise: NoiseModel | float | None
) -> np.ndarray:
    """
    ``r_P`` of each string: the product over its qubits of ``1 - p0 - p1``
    of the readout errors of ``noise``, or of ``1 - 2 p`` for a symmetric
    error ``p``; ones without readout noise.
    """
    if not strings:
        return np.ones(0)
    nqubits = len(strings[0])
    if noise is None:
        scale = np.ones(nqubits)
    elif isinstance(noise, NoiseModel):
        scale = noise.readout_attenuation(nqubits)
    else:
        scale = np.full(nqubits, 1.0 - 2.0 * float(noise))
    return np.array(
        [
            float(np.prod([scale[q] for q, letter in enumerate(s) if letter != "I"]))
            for s in strings
        ]
    )


def string_fidelities(
    circuit: Circuit,
    strings: Sequence[str],
    noise: NoiseModel,
    replicas: int = 64,
    seed: int = 0,
) -> np.ndarray:
    """
    The fidelity ``f_P`` of each string measured after ``circuit`` run under
    ``noise``: the product of the Pauli fidelities ``1 - 2 sum_{Q, {Q, P'} = 0}
    p_Q`` of every channel on the string ``P'`` it meets, propagating ``P``
    back to the input. Channels are Pauli-twirled: a coherent rotation by
    ``alpha`` becomes the Pauli error of its generator with probability
    ``sin(alpha / 2)**2``, a Kraus channel the diagonal of its ``chi`` matrix.
    Readout errors are not included (:func:`readout_scales`).

    Args:
        circuit: the circuit, of Clifford gates and of rotations ``RX``,
            ``RY``, ``RZ``, ``RZZ`` (any gate with a gate-list form).
        strings: the measured Pauli strings.
        noise: the noise model, resolved on ``circuit``.
        replicas: Clifford paths averaged over when the circuit has
            non-Clifford rotations; a Clifford circuit needs one.
        seed: seed of the sampled paths.

    Returns:
        ``f_P`` for each string, in ``[-1, 1]``.
    """
    steps = []
    for gate in circuit.queue:
        if isinstance(gate, gates.M):
            steps.append([])
            continue
        converted = qibo_gate_to_gates(gate)
        if converted is None:
            raise ValueError(
                f"{gate.name} on {gate.qubits} has no gate-list form: decompose "
                "it into Clifford gates and Pauli rotations."
            )
        steps.append(converted)
    channels: dict = {}
    for event in noise.events(circuit):
        channel = _twirled(event, circuit.nqubits)
        if channel is not None:
            channels.setdefault(event.after_gate, []).append(channel)
    clifford = all(len(entry) == 2 for step in steps for entry in step)
    rng = np.random.default_rng(seed)
    n_paths = 1 if clifford else replicas
    fidelities = np.zeros(len(strings))
    for index, string in enumerate(strings):
        total = 0.0
        for _ in range(n_paths):
            total += _path_fidelity(string, steps, channels, rng)
        fidelities[index] = total / n_paths
    return fidelities


def _twirled(event, nqubits):
    """An event as ``(qubits, [(label, probability)])``, its Pauli twirl."""
    if isinstance(event, PauliChannel):
        return event.qubits, list(event.probs.items())
    if isinstance(event, CoherentRotation):
        support = tuple(q for q, p in enumerate(event.generator) if p != "I")
        label = "".join(event.generator[q] for q in support)
        return support, [(label, float(np.sin(event.angle / 2) ** 2))]
    if isinstance(event, KrausChannel):
        identity = "I" * len(event.qubits)
        terms = [
            (a, float(value.real))
            for (a, b), value in event.chi.items()
            if a == b and a != identity
        ]
        return event.qubits, terms
    return None


def _path_fidelity(string, steps, channels, rng) -> float:
    labels = list(string)
    fidelity = 1.0
    for position in range(len(steps) - 1, -2, -1):
        for qubits, terms in channels.get(position, ()):
            local = [labels[q] for q in qubits]
            flipped = sum(p for label, p in terms if _anticommute(local, label))
            fidelity *= 1.0 - 2.0 * flipped
        if position < 0:
            break
        for entry in reversed(steps[position]):
            if len(entry) == 2:
                name, qubits = entry
                local = "".join(labels[q] for q in qubits)
                for q, letter in zip(qubits, _BACKWARD[name][local]):
                    labels[q] = letter
                continue
            axis, (q,), angle = entry
            axis = axis[1]
            letter = labels[q]
            if letter in ("I", axis):
                continue
            weight_cos, weight_sin = abs(np.cos(float(angle))), abs(
                np.sin(float(angle))
            )
            if rng.random() * (weight_cos + weight_sin) >= weight_cos:
                labels[q] = _PRODUCT[(axis, letter)]
    return fidelity


def _anticommute(local, label) -> bool:
    clashes = sum(a != "I" and b != "I" and a != b for a, b in zip(local, label))
    return clashes % 2 == 1
