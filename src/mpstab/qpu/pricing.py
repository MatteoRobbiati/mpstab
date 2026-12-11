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
``theta`` sends a string that anticommutes with it to two, with coefficients
``cos theta`` and ``sin theta``; ``f_P`` is then the ratio of the noisy and
the ideal sums over Clifford paths, sampled with these weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from qibo import Circuit, gates
from scipy.special import logsumexp

from mpstab.gates import gate_matrix
from mpstab.models.noise.events import CoherentRotation, KrausChannel, PauliChannel
from mpstab.models.noise.model import NoiseModel
from mpstab.qpu.synthesis.utils import CLIFFORD_CONJUGATION, qibo_gate_to_gates

#: ``U^dag P U`` for every Clifford gate name of the gate-list format,
#: ``{name: {local: (image, sign)}}``: ``U L U^dag = s M`` gives
#: ``U^dag M U = s L``.
_BACKWARD = {
    name: {image: (local, sign) for local, (image, sign) in table.items()}
    for name, table in CLIFFORD_CONJUGATION.items()
}

#: The sine branch of a rotation about ``axis`` on a letter that anticommutes
#: with it, ``R^dag S R = cos(theta) S + sign sin(theta) T``:
#: ``{(axis, letter): (T, sign)}``, from ``-i S G = sign T``.
_SINE_BRANCH = {
    ("X", "Y"): ("Z", -1),
    ("X", "Z"): ("Y", 1),
    ("Y", "X"): ("Z", 1),
    ("Y", "Z"): ("X", -1),
    ("Z", "X"): ("Y", -1),
    ("Z", "Y"): ("X", 1),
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
        with np.errstate(divide="ignore"):
            log_fidelity = np.log(np.abs(np.asarray(fidelity, dtype=float)))
        return np.exp(self.log_factor(log_fidelity))

    def log_factor(self, log_fidelity) -> np.ndarray:
        """
        ``ln m(f)`` from ``ln f``, elementwise: shot counts overflow a float
        long before their logarithms do.
        """
        log_f = np.asarray(log_fidelity, dtype=float)
        if self.name == "rescaling":
            return -2.0 * log_f
        if self.name == "pec":
            return -4.0 * log_f
        terms = [
            2.0 * np.log(abs(c)) - 2.0 * s * log_f
            for c, s in zip(self.coefficients, self.scales)
        ]
        return logsumexp(np.stack(terms), axis=0)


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
    The fidelity ``f_P = <P>_noisy / <P>`` of each string measured after
    ``circuit``, run on ``|0...0>`` under ``noise``.

    ``P`` is propagated back to the input. A Clifford gate maps it to one
    string, a rotation by ``theta`` about an axis it anticommutes with to two,
    with coefficients ``cos theta`` and ``sin theta``; every channel met
    multiplies a string ``P'`` by its Pauli fidelity
    ``1 - 2 sum_{Q, {Q, P'} = 0} p_Q``. So ``<P>_noisy = sum_paths a f
    <0|Q|0>`` over the Clifford paths, ``<P>`` the same with ``f = 1``, and
    ``f_P`` is their ratio, from ``replicas`` paths sampled with probabilities
    ``|cos theta|``, ``|sin theta|``: exact for a Clifford circuit, unbiased
    in both sums otherwise. A string with no signal (``<P> = 0`` within the
    sampling error) gets the mean fidelity of its paths.

    Channels are Pauli-twirled: a coherent rotation by ``alpha`` becomes the
    Pauli error of its generator with probability ``sin(alpha / 2)**2``, a
    Kraus channel the diagonal of its ``chi`` matrix. Readout errors are not
    included (:func:`readout_scales`).

    Args:
        circuit: the circuit, of Clifford gates, rotations ``RX``, ``RY``,
            ``RZ``, ``RZZ`` and any one-qubit gate.
        strings: the measured Pauli strings.
        noise: the noise model, resolved on ``circuit``.
        replicas: paths sampled when the circuit has non-Clifford rotations;
            a Clifford circuit needs one.
        seed: seed of the sampled paths.

    Returns:
        ``f_P`` for each string.
    """
    steps = _steps(circuit)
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
        paths = np.array([_path(string, steps, channels, rng) for _ in range(n_paths)])
        fidelity, signal = paths[:, 0], paths[:, 1]
        ideal = signal.mean()
        error = signal.std() / np.sqrt(n_paths)
        if abs(ideal) > max(3 * error, 1e-12):
            fidelities[index] = (fidelity * signal).mean() / ideal
        else:
            fidelities[index] = fidelity.mean()
    return fidelities


def path_signal(circuit: Circuit, string: str, paths: int = 1000, seed: int = 0):
    """
    ``<P>`` on ``|0...0>`` from ``paths`` Clifford paths of ``string``, the
    denominator of :func:`string_fidelities`: ``(mean, standard error)``.
    """
    steps = _steps(circuit)
    rng = np.random.default_rng(seed)
    signal = np.array([_path(string, steps, {}, rng)[1] for _ in range(paths)])
    return float(signal.mean()), float(signal.std() / np.sqrt(paths))


def _steps(circuit: Circuit) -> list:
    """Each gate of ``circuit`` in the gate-list format, measurements empty."""
    steps = []
    for gate in circuit.queue:
        if isinstance(gate, gates.M):
            steps.append([])
            continue
        converted = qibo_gate_to_gates(gate)
        if converted is None and len(gate.qubits) == 1:
            converted = _euler_rotations(gate_matrix(gate), gate.qubits[0])
        if converted is None:
            raise ValueError(
                f"{gate.name} on {gate.qubits} has no gate-list form: decompose "
                "it into Clifford gates and Pauli rotations."
            )
        steps.append(converted)
    return steps


def _euler_rotations(matrix, qubit) -> list:
    """
    A one-qubit unitary as ``RZ(a), RY(b), RZ(c)`` in the gate-list format,
    applied in that order, up to a global phase.
    """
    up, down = matrix[0, 0], matrix[1, 0]
    polar = 2 * float(np.arctan2(abs(down), abs(up)))
    if abs(down) < 1e-12:
        first, last = float(np.angle(matrix[1, 1]) - np.angle(up)), 0.0
    elif abs(up) < 1e-12:
        first, last = 0.0, float(np.angle(down) - np.angle(-matrix[0, 1]))
    else:
        first = float(np.angle(matrix[1, 1]) - np.angle(down))
        last = float(np.angle(down) - np.angle(up))
    return [
        ("RZ", [qubit], first),
        ("RY", [qubit], polar),
        ("RZ", [qubit], last),
    ]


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


def _path(string, steps, channels, rng) -> tuple:
    """
    One Clifford path of ``string`` back to the input: ``(f, w <0|Q|0>)``,
    its fidelity and its signal ``<0|Q|0>`` times its sign and importance
    weight ``prod (|cos theta| + |sin theta|)`` over the rotations that
    branched it.
    """
    labels = list(string)
    fidelity, weight = 1.0, 1.0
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
                image, sign = _BACKWARD[name][local]
                for q, letter in zip(qubits, image):
                    labels[q] = letter
                weight *= sign
                continue
            axis, (q,), angle = entry
            axis = axis[1]
            letter = labels[q]
            if letter in ("I", axis):
                continue
            cosine, sine = np.cos(float(angle)), np.sin(float(angle))
            total = abs(cosine) + abs(sine)
            if rng.random() * total < abs(cosine):
                weight *= np.sign(cosine) * total
            else:
                labels[q], sign = _SINE_BRANCH[(axis, letter)]
                weight *= sign * np.sign(sine) * total
    signal = weight if all(letter in "IZ" for letter in labels) else 0.0
    return fidelity, signal


def _anticommute(local, label) -> bool:
    clashes = sum(a != "I" and b != "I" and a != b for a, b in zip(local, label))
    return clashes % 2 == 1
