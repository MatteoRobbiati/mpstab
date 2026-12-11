"""
Diagonalise a Pauli-sum observable with a short sequence of Pauli rotations.

A Hermitian ``O = sum_P c_P P`` that squares to the identity (any Pauli string
conjugated by a unitary does) can be rotated into a single string. Each step
of :func:`greedy_diagonalizer` takes the largest string ``P*`` as the target and
a string ``Q`` that anticommutes with it, and rotates by
``exp(-i theta G / 2)`` with ``G = i P* Q``. The angle sends
``(c_P*, c_Q)`` to ``(sqrt(c_P*^2 + c_Q^2), 0)``: only ``Q`` feeds the target,
the other strings that anticommute with ``G`` mix among themselves. This is
unitary partitioning applied one string at a time, a Jacobi sweep in the Pauli
basis.

After ``m`` rotations ``D_m``, ``D_m O D_m^dag = c P* + O_m``. A device that
appends ``D_m`` to its circuit measures ``P*`` in one setting, plus the
residual ``O_m``, whose weight ``sum c_P^2`` the sweep lowers by ``c_Q^2`` per
rotation.

A free-fermion operator, a sum of Majorana bilinears under the Jordan-Wigner
map along the qubit order, needs no search: :func:`gaussian_diagonalizer`
rotates it onto one-qubit ``Z`` strings, measured in one setting, with Givens
rotations of neighbouring Majorana modes, each a ``Z`` or an ``XX`` rotation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.linalg import schur

from mpstab.pauli import POWERS_OF_I, multiply_codes, pauli_codes, pauli_labels

#: Coefficients below this, relative to the operator's norm, are rounding.
_ROUNDOFF = 1e-13


@dataclass(frozen=True)
class Diagonalization:
    """
    The rotations :func:`greedy_diagonalizer` found, and what they leave.

    Attributes:
        rotations: ``((generator, angle), ...)``, each ``exp(-i angle G / 2)``,
            in circuit order: the first one is applied first, right after the
            circuit the operator is measured on.
        target: the string ``P*`` the rotations concentrate the operator on.
        coefficient: its coefficient ``c`` after all the rotations.
        residual: the rest of the rotated operator, ``{pauli: c_P}``, the
            identity included if the operator has one.
        residual_weights: ``sum c_P^2`` over the non-identity strings other
            than the target, after each prefix of the rotations: entry ``m``
            belongs to ``rotations[:m]``, so there are ``len(rotations) + 1``.
    """

    rotations: tuple
    target: str
    coefficient: float
    residual: dict
    residual_weights: tuple

    def rotated_operator(self) -> dict:
        """``D O D^dag`` as ``{pauli: c_P}``: the target plus the residual."""
        operator = dict(self.residual)
        operator[self.target] = operator.get(self.target, 0.0) + self.coefficient
        return operator


def greedy_diagonalizer(
    operator: dict,
    tol: float = 1e-12,
    max_rotations: int | None = None,
    cost: str | Callable[[str], float] = "cnot_ladder",
) -> Diagonalization:
    """
    Rotate ``operator`` towards a single Pauli string, one Jacobi rotation at a
    time.

    The target ``P*`` is the string with the largest ``|c_P|``. Each step
    picks, among the strings ``Q`` that anticommute with it, the one with the
    largest ``c_Q^2 / cost(G_Q)``, where ``G_Q = i P* Q`` is the rotation's
    generator; a generator of cost zero is taken first, largest ``c_Q^2``
    first. The rotation moves all of ``c_Q^2`` onto the target, so the
    target's weight grows monotonically and every rotation is exact.

    The sweep stops when the residual weight is at most ``tol`` times the
    operator's non-identity weight, after ``max_rotations`` rotations, or
    when no string anticommutes with the target. The last case happens only if
    ``operator`` does not square to a multiple of the identity, e.g. a
    truncated fold or a sum of several observables: then the residual is what
    is left to measure.

    Args:
        operator: a Hermitian operator as ``{pauli_string: coefficient}``,
            qubit-0-leftmost. Complex coefficients must be real up to rounding.
        tol: relative residual weight at which to stop.
        max_rotations: cap on the rotations; ``None`` for no cap.
        cost: the price of a rotation's generator. ``"cnot_ladder"`` (default)
            counts the ``2 (w - 1)`` CNOTs of the textbook circuit for a
            weight-``w`` string; ``"weight"`` counts ``w``; a callable maps the
            generator string to its cost, e.g. its weight after a Clifford
            frame.

    Returns:
        A :class:`Diagonalization`.

    Raises:
        ValueError: if ``operator`` has no non-identity string, or a
            coefficient with a non-negligible imaginary part.
    """
    terms = _PauliSum.from_dict(operator)
    price = _cost_function(cost)
    nonidentity = terms.codes.any(axis=1)
    if not nonidentity.any():
        raise ValueError("The operator has no non-identity Pauli string to target.")
    total = float(np.sum(terms.coefficients[nonidentity] ** 2))
    magnitudes = np.where(nonidentity, np.abs(terms.coefficients), -1.0)
    target = terms.codes[int(np.argmax(magnitudes))].copy()
    target_key = target.tobytes()

    rotations = []
    residual_weights = [terms.weight_outside(target_key)]
    while max_rotations is None or len(rotations) < max_rotations:
        if residual_weights[-1] <= tol * total:
            break
        candidates = np.flatnonzero(
            _anticommutes(terms.codes, target) & (terms.coefficients != 0.0)
        )
        if candidates.size == 0:
            break
        generators, phases = multiply_codes(target[None, :], terms.codes[candidates])
        weights = terms.coefficients[candidates] ** 2
        costs = np.array([price(row) for row in generators], dtype=float)
        free = costs <= 0.0
        scores = np.where(free, weights, -np.inf) if free.any() else weights / costs
        chosen = int(np.argmax(scores))

        # G = i P* Q = i**(phase + 1) R, with phase odd: a real sign times R.
        sign = float(np.real(POWERS_OF_I[(phases[chosen] + 1) % 4]))
        theta = float(
            np.arctan(
                terms.coefficients[candidates[chosen]] / terms.coefficient(target_key)
            )
        )
        generator = generators[chosen]
        terms.rotate(generator, sign * theta)
        rotations.append((pauli_labels(generator[None])[0], sign * theta))
        residual_weights.append(terms.weight_outside(target_key))

    residual = terms.to_dict()
    coefficient = residual.pop(pauli_labels(target[None])[0], 0.0)
    return Diagonalization(
        rotations=tuple(rotations),
        target=pauli_labels(target[None])[0],
        coefficient=float(coefficient),
        residual=residual,
        residual_weights=tuple(residual_weights),
    )


def gaussian_diagonalizer(operator: dict, tolerance: float = 1e-3) -> Diagonalization:
    """
    Rotate a free-fermion operator onto commuting one-qubit ``Z`` strings.

    With the Majorana modes ``gamma_{2j} = Z_0 ... Z_{j-1} X_j`` and
    ``gamma_{2j+1} = Z_0 ... Z_{j-1} Y_j``, a sum of bilinears is
    ``O = sum_{a<b} A_ab i gamma_a gamma_b`` with ``A`` real antisymmetric.
    Its real Schur form gives ``O = sum_j lambda_j i (x_j . gamma)(y_j . gamma)``
    over orthonormal pairs ``x_j, y_j``. Givens rotations of neighbouring modes
    ``(c, c + 1)``, ``exp(phi gamma_c gamma_{c+1} / 2)``, carry ``x_1`` and
    ``y_1`` onto the two lowest modes of the support, then ``x_2, y_2`` onto
    the next two, and so on, so ``O`` becomes ``sum_j +-lambda_j Z_j``. The
    generator of a rotation is ``Z_j`` for ``c = 2j`` and ``X_j X_{j+1}`` for
    ``c = 2j + 1``. A rank-2 operator, a rotated ``Z``, over ``m`` modes takes
    at most ``2m - 3`` rotations.

    Strings that are not bilinears are rotated with the rest and stay in the
    residual, to be measured; there may be at most ``tolerance`` of the
    non-identity weight in them.

    Args:
        operator: a Hermitian operator as ``{pauli_string: coefficient}``,
            qubit-0-leftmost, the Jordan-Wigner order along the qubits.
        tolerance: the largest share of ``sum c_P^2`` allowed outside the
            bilinears.

    Returns:
        A :class:`Diagonalization` whose target is the largest ``Z`` string;
        the residual holds the other ``Z`` strings and whatever was outside
        the bilinears.

    Raises:
        ValueError: if ``operator`` has no bilinear, or more than
            ``tolerance`` of its weight outside them.
    """
    terms = _PauliSum.from_dict(operator)
    nqubits = terms.codes.shape[1]
    matrix = np.zeros((2 * nqubits, 2 * nqubits))
    bilinear = other = 0.0
    for string, value in terms.to_dict().items():
        pair = _majorana_pair(string)
        if pair is None:
            other += 0.0 if set(string) == {"I"} else value**2
            continue
        a, b, sign = pair
        matrix[a, b] += sign * value
        matrix[b, a] -= sign * value
        bilinear += value**2
    if bilinear == 0.0:
        raise ValueError("The operator has no Majorana bilinear to rotate.")
    if other > tolerance * (bilinear + other):
        raise ValueError(
            f"Not a free-fermion operator: {other / (bilinear + other):.3g} of its "
            f"weight is outside the Majorana bilinears, above tolerance={tolerance:g}."
        )

    rows = np.flatnonzero(np.abs(matrix).sum(axis=1) > _ROUNDOFF * terms.scale)
    low, high = int(rows.min()) - int(rows.min()) % 2, int(rows.max())
    form, basis = schur(matrix[low : high + 1, low : high + 1], output="real")
    pairs, index = [], 0
    while index < len(form) - 1:
        if abs(form[index + 1, index]) > _ROUNDOFF * terms.scale:
            pairs.append((abs(form[index, index + 1]), index))
            index += 2
        else:
            index += 1
    vectors = []
    for _, column in sorted(pairs, key=lambda pair: -pair[0]):
        for offset in (0, 1):
            vector = np.zeros(2 * nqubits)
            vector[low : high + 1] = basis[:, column + offset]
            vectors.append(vector)

    rotations = []
    for slot, vector in enumerate(vectors):
        for mode in range(high, low + slot, -1):
            c, d = mode - 1, mode
            if abs(vector[d]) <= _ROUNDOFF:
                continue
            phi = float(np.arctan2(vector[d], vector[c]))
            cos, sin = np.cos(phi), np.sin(phi)
            for other_vector in vectors[slot:]:
                vc, vd = other_vector[c], other_vector[d]
                other_vector[c], other_vector[d] = (
                    cos * vc + sin * vd,
                    cos * vd - sin * vc,
                )
            rotations.append((_neighbour_generator(c, nqubits), -phi))

    rotated = rotate_operator(operator, rotations)
    nonidentity = [s for s in rotated if set(s) != {"I"}]
    target = max(nonidentity, key=lambda s: abs(rotated[s]))
    target_key = pauli_codes(target).astype(np.int8).tobytes()
    weights = [terms.weight_outside(target_key)]
    for generator, angle in rotations:
        terms.rotate(pauli_codes(generator).astype(np.int8), float(angle))
        weights.append(terms.weight_outside(target_key))
    residual = dict(rotated)
    coefficient = residual.pop(target)
    return Diagonalization(
        rotations=tuple(rotations),
        target=target,
        coefficient=float(coefficient),
        residual=residual,
        residual_weights=tuple(weights),
    )


def _majorana_pair(string: str):
    """
    ``(a, b, sign)`` with ``string = sign * i gamma_a gamma_b``, ``a < b``, or
    ``None`` if ``string`` is not a Majorana bilinear.
    """
    support = [q for q, letter in enumerate(string) if letter != "I"]
    if not support:
        return None
    first, last = support[0], support[-1]
    if first == last:
        # i gamma_{2j} gamma_{2j+1} = -Z_j
        return (2 * first, 2 * first + 1, -1) if string[first] == "Z" else None
    if string[first] not in "XY" or string[last] not in "XY":
        return None
    if any(string[q] != "Z" for q in range(first + 1, last)):
        return None
    # i gamma_{2j} gamma_b = Y_j Z... B_l, i gamma_{2j+1} gamma_b = -X_j Z... B_l
    a, sign = (2 * first, 1) if string[first] == "Y" else (2 * first + 1, -1)
    return a, 2 * last + (string[last] == "Y"), sign


def _neighbour_generator(mode: int, nqubits: int) -> str:
    """
    The Pauli string ``s`` with ``i gamma_c gamma_{c+1} = -s``: ``Z_j`` for
    ``c = 2j``, ``X_j X_{j+1}`` for ``c = 2j + 1``.
    """
    letters = ["I"] * nqubits
    if mode % 2 == 0:
        letters[mode // 2] = "Z"
    else:
        letters[mode // 2] = letters[mode // 2 + 1] = "X"
    return "".join(letters)


def rotate_operator(operator: dict, rotations) -> dict:
    """
    ``U_m ... U_1 O U_1^dag ... U_m^dag`` for ``U_k = exp(-i angle_k G_k / 2)``:
    the operator to measure after appending the rotations, in order, to the
    circuit ``O`` was to be measured on.

    Args:
        operator: ``{pauli_string: coefficient}``, Hermitian.
        rotations: ``(generator, angle)`` pairs in circuit order, e.g.
            :attr:`Diagonalization.rotations` or a prefix of them.

    Returns:
        The rotated operator as ``{pauli_string: coefficient}``.
    """
    terms = _PauliSum.from_dict(operator)
    for generator, angle in rotations:
        terms.rotate(pauli_codes(generator), float(angle))
    return terms.to_dict()


def _cost_function(cost) -> Callable[[np.ndarray], float]:
    """A generator's cost from its codes, for the name or callable ``cost``."""
    if callable(cost):
        return lambda codes: float(cost(pauli_labels(codes[None])[0]))
    if cost == "cnot_ladder":
        return lambda codes: 2.0 * max(int(np.count_nonzero(codes)) - 1, 0)
    if cost == "weight":
        return lambda codes: float(np.count_nonzero(codes))
    raise ValueError(
        f"Unknown cost {cost!r}, expected 'cnot_ladder', 'weight' or a callable."
    )


def _anticommutes(codes: np.ndarray, pauli: np.ndarray) -> np.ndarray:
    """Which rows of ``codes`` anticommute with the single string ``pauli``."""
    clash = (codes != 0) & (pauli[None, :] != 0) & (codes != pauli[None, :])
    return np.count_nonzero(clash, axis=1) % 2 == 1


class _PauliSum:
    """
    A real-coefficient Pauli sum as a code matrix, rotated in place.

    Rows are looked up by the bytes of their codes. Strings whose coefficient
    falls to rounding are dropped after every rotation.
    """

    def __init__(self, codes: np.ndarray, coefficients: np.ndarray):
        self.codes = codes
        self.coefficients = coefficients
        self.scale = float(np.sqrt(np.sum(coefficients**2))) or 1.0
        self._reindex()

    @classmethod
    def from_dict(cls, operator: dict) -> _PauliSum:
        strings = list(operator)
        values = np.array([complex(operator[s]) for s in strings], dtype=complex)
        norm = float(np.sqrt(np.sum(np.abs(values) ** 2))) or 1.0
        if np.any(np.abs(values.imag) > 1e-8 * norm):
            raise ValueError(
                "The operator has coefficients with a non-negligible imaginary "
                "part; only Hermitian operators can be diagonalised."
            )
        codes = pauli_codes(strings).astype(np.int8)
        return cls(codes, values.real.copy())

    def _reindex(self):
        self.index = {row.tobytes(): i for i, row in enumerate(self.codes)}

    def coefficient(self, key: bytes) -> float:
        row = self.index.get(key)
        return 0.0 if row is None else float(self.coefficients[row])

    def rotate(self, generator: np.ndarray, angle: float):
        """``O -> U O U^dag`` for ``U = exp(-i angle G / 2)``."""
        rows = np.flatnonzero(_anticommutes(self.codes, generator))
        if rows.size == 0:
            return
        # U S U^dag = cos(angle) S - i sin(angle) G S for S anticommuting with
        # G, and G S = i**phase T with phase odd, so the new term is real.
        products, phases = multiply_codes(generator[None, :], self.codes[rows])
        feeds = (
            self.coefficients[rows]
            * np.sin(angle)
            * -np.real(POWERS_OF_I[(phases + 1) % 4])
        )
        self.coefficients[rows] *= np.cos(angle)
        new_rows, new_values = [], []
        for row, value in zip(products, feeds):
            key = row.tobytes()
            existing = self.index.get(key)
            if existing is not None:
                self.coefficients[existing] += value
            else:
                self.index[key] = len(self.coefficients) + len(new_rows)
                new_rows.append(row)
                new_values.append(value)
        if new_rows:
            self.codes = np.vstack([self.codes, np.array(new_rows, dtype=np.int8)])
            self.coefficients = np.concatenate([self.coefficients, new_values])
        kept = np.abs(self.coefficients) > _ROUNDOFF * self.scale
        if not kept.all():
            self.codes, self.coefficients = self.codes[kept], self.coefficients[kept]
            self._reindex()

    def weight_outside(self, key: bytes) -> float:
        """``sum c_P^2`` over the non-identity strings other than ``key``."""
        outside = self.codes.any(axis=1)
        row = self.index.get(key)
        if row is not None:
            outside[row] = False
        return float(np.sum(self.coefficients[outside] ** 2))

    def to_dict(self) -> dict:
        return dict(
            zip(pauli_labels(self.codes), (float(c) for c in self.coefficients))
        )
