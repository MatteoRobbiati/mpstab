"""
The Hadamard-free gauge of a sampled MPS.

A two-qubit Clifford without Hadamards maps every computational basis state to
another one, up to a sign: it is a signed permutation of the four basis states
of its two qubits. Applied to an MPS, such a gate can lower the entanglement of
the bond between its qubits, and it costs nothing to undo on the samples: a
bitstring ``z'`` drawn from ``G |psi>`` is the bitstring ``z = M z'`` (mod 2)
of ``|psi>``, with ``M`` the GF(2) matrix of the gates' linear maps.

Up to one-qubit gates, which leave entanglement unchanged, there are twelve
such gates: the six invertible 2x2 matrices over GF(2) (identity, the two
CNOTs, SWAP and its two compositions with a CNOT), each with or without a CZ
after it. :class:`HadamardFreeGauge` keeps the gates chosen along a replay, in
order, conjugates the Pauli strings of later rotations through them, and
builds ``M``.
"""

from __future__ import annotations

import numba
import numpy as np

from mpstab.gf2 import gf2_matmul
from mpstab.pauli import PAULI_MATRICES

#: The six invertible 2x2 matrices over GF(2), acting on the bits ``(z_k,
#: z_k+1)`` of a basis state; index 0 is the identity.
LINEAR_MAPS = np.array(
    [
        [[1, 0], [0, 1]],
        [[1, 0], [1, 1]],
        [[1, 1], [0, 1]],
        [[0, 1], [1, 0]],
        [[1, 1], [1, 0]],
        [[0, 1], [1, 1]],
    ],
    dtype=np.int64,
)


def _candidate_matrix(linear_map: np.ndarray, controlled_z: bool) -> np.ndarray:
    """
    The 4x4 matrix of ``|z> -> (-1)^(CZ) |linear_map z>`` on the basis
    states ``|z_k z_k+1>`` of two neighbouring qubits, index ``2 z_k + z_k+1``.
    """
    matrix = np.zeros((4, 4))
    for index in range(4):
        bits = np.array([index >> 1, index & 1])
        image = linear_map @ bits % 2
        sign = -1.0 if controlled_z and image[0] and image[1] else 1.0
        matrix[2 * image[0] + image[1], index] = sign
    return matrix


def _gf2_inverse_2x2(matrix: np.ndarray) -> np.ndarray:
    """Inverse of an invertible 2x2 matrix over GF(2)."""
    return np.array([[matrix[1, 1], matrix[0, 1]], [matrix[1, 0], matrix[0, 0]]])


#: The twelve candidate gates, ``(linear map, CZ or not)``; index 0 is the identity.
CANDIDATES = [(index, cz) for index in range(len(LINEAR_MAPS)) for cz in (False, True)]
CANDIDATE_MATRICES = np.stack(
    [_candidate_matrix(LINEAR_MAPS[m], cz) for m, cz in CANDIDATES]
)

#: Each candidate as a reindexing of a two-site tensor ``theta[l, p, r]``, ``p
#: = 2 s_k + s_k+1``: the gated tensor is ``CANDIDATE_SIGNS[g, p] theta[l,
#: CANDIDATE_PERMUTATIONS[g, p], r]``.
CANDIDATE_PERMUTATIONS = np.array(
    [
        [int(np.flatnonzero(matrix[row])[0]) for row in range(4)]
        for matrix in CANDIDATE_MATRICES
    ]
)
CANDIDATE_SIGNS = np.array(
    [
        [matrix[row, CANDIDATE_PERMUTATIONS[g, row]] for row in range(4)]
        for g, matrix in enumerate(CANDIDATE_MATRICES)
    ]
)

#: GF(2) inverse of each candidate's linear map: the relabelling ``z = M z'``
#: multiplies the columns ``k, k+1`` of ``M`` by it.
INVERSE_LINEAR_MAPS = np.stack(
    [_gf2_inverse_2x2(LINEAR_MAPS[m]) for m, _ in CANDIDATES]
)

#: Pauli letters coded as ``x + 2 z``: I, X, Z, Y.
_LETTERS = "IXZY"


def _conjugation_tables():
    """
    ``g P g^dag`` for every candidate ``g`` and two-qubit Pauli ``P``, with
    ``P`` coded ``4 code(first) + code(second)``: the image's code and
    whether its sign is ``-1``. The candidates are real orthogonal, so the
    image is ``g P g^T``, read off by its overlap with each Pauli.
    """
    paulis = [
        np.kron(PAULI_MATRICES[_LETTERS[pair >> 2]], PAULI_MATRICES[_LETTERS[pair & 3]])
        for pair in range(16)
    ]
    image_codes = np.zeros((len(CANDIDATES), 16), dtype=np.int64)
    sign_flips = np.zeros((len(CANDIDATES), 16), dtype=np.int64)
    for g, matrix in enumerate(CANDIDATE_MATRICES):
        for pair, pauli in enumerate(paulis):
            image = matrix @ pauli @ matrix.T
            overlaps = np.array(
                [np.trace(other.conj().T @ image) / 4 for other in paulis]
            )
            target = int(np.argmax(np.abs(overlaps)))
            image_codes[g, pair] = target
            sign_flips[g, pair] = overlaps[target].real < 0
    return image_codes, sign_flips


CONJUGATED_PAIR_CODES, CONJUGATION_SIGN_FLIPS = _conjugation_tables()


@numba.njit(cache=True)
def _conjugate_codes(
    codes, gate_candidates, gate_sites, image_codes, sign_flips
) -> int:
    """
    ``G P G^dag`` for ``G`` the gates in order, on the letter codes of ``P``
    in place; returns 1 if the sign flipped.
    """
    flipped = 0
    for index in range(gate_candidates.shape[0]):
        candidate, site = gate_candidates[index], gate_sites[index]
        pair = 4 * codes[site] + codes[site + 1]
        image = image_codes[candidate, pair]
        flipped ^= sign_flips[candidate, pair]
        codes[site] = image >> 2
        codes[site + 1] = image & 3
    return flipped


@numba.njit(cache=True)
def _relabel_matrix(nqubits, gate_candidates, gate_sites, inverse_linear_maps):
    """
    ``M`` with ``z = M z'`` (mod 2): the identity, with the columns ``k,
    k+1`` multiplied by the inverse linear map of every gate, in order.
    """
    matrix = np.eye(nqubits, dtype=np.int64)
    for index in range(gate_candidates.shape[0]):
        inverse, site = inverse_linear_maps[gate_candidates[index]], gate_sites[index]
        for row in range(nqubits):
            first, second = matrix[row, site], matrix[row, site + 1]
            matrix[row, site] = (first * inverse[0, 0] + second * inverse[1, 0]) & 1
            matrix[row, site + 1] = (first * inverse[0, 1] + second * inverse[1, 1]) & 1
    return matrix


class HadamardFreeGauge:
    """
    The two-qubit Hadamard-free gates applied to an MPS, in order.

    Each gate is a candidate index (into :data:`CANDIDATES`) and the first of
    the two neighbouring qubits it acts on. The gauge ``G`` is their product,
    the first gate rightmost.
    """

    def __init__(self, nqubits: int):
        """
        Args:
            nqubits: number of qubits of the state.
        """
        self.nqubits = nqubits
        self.candidates: list[int] = []
        self.sites: list[int] = []

    def __len__(self) -> int:
        """The number of gates."""
        return len(self.candidates)

    def append(self, candidate: int, site: int):
        """Add a gate on qubits ``site, site + 1``, applied after the others."""
        self.candidates.append(candidate)
        self.sites.append(site)

    def _gate_arrays(self):
        return (
            np.array(self.candidates, dtype=np.int64),
            np.array(self.sites, dtype=np.int64),
        )

    def conjugate(self, pauli: str) -> tuple[str, int]:
        """
        ``G P G^dag``: the Pauli string a rotation about ``P`` becomes once
        the gauge is applied to the state.

        Args:
            pauli: Pauli string label, one letter per qubit.

        Returns:
            ``(pauli_string, sign)``, with ``sign`` equal to ``+1`` or ``-1``.
        """
        if not self.candidates:
            return pauli, 1
        codes = np.array([_LETTERS.index(letter) for letter in pauli], dtype=np.int64)
        flipped = _conjugate_codes(
            codes, *self._gate_arrays(), CONJUGATED_PAIR_CODES, CONJUGATION_SIGN_FLIPS
        )
        return "".join(_LETTERS[code] for code in codes), -1 if flipped else 1

    def relabel_matrix(self) -> np.ndarray:
        """The GF(2) matrix ``M`` with ``z = M z'`` (mod 2), as 0/1 ``uint8``."""
        return _relabel_matrix(
            self.nqubits, *self._gate_arrays(), INVERSE_LINEAR_MAPS
        ).astype(np.uint8)

    def relabel(self, bitstrings: np.ndarray) -> np.ndarray:
        """
        The bitstrings ``z = M z'`` of the ungauged state, from rows ``z'``
        sampled from the gauged one.

        Args:
            bitstrings: ``(nshots, nqubits)`` 0/1 array.

        Returns:
            ``(nshots, nqubits)`` 0/1 ``uint8`` array.
        """
        if not self.candidates:
            return np.asarray(bitstrings, dtype=np.uint8)
        return gf2_matmul(bitstrings, self.relabel_matrix().T)
