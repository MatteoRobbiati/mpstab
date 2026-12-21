"""
Conjugation of many Pauli strings through a short list of Clifford gates.

The Paulis are stored bit-sliced: for every qubit, one row of 64-bit words
holds its X bits across all the strings, another its Z bits, and one more row
the signs. A gate then updates a few rows word by word, 64 strings at a time,
with the update rules of Aaronson and Gottesman. This is the work the
measurement frame needs after its single pass through the user's circuit: its
own layers of H, S, CZ and CNOT gates, applied to every measured Pauli and to
every rotation generator.
"""

from __future__ import annotations

import numba
import numpy as np

#: Gate codes understood by :func:`conjugate_through`.
GATE_CODES = {"H": 0, "S": 1, "SDG": 2, "CZ": 3, "CNOT": 4}

#: The inverse of each gate, by name.
INVERSE_GATES = {"H": "H", "S": "SDG", "SDG": "S", "CZ": "CZ", "CNOT": "CNOT"}

#: Letter of the Pauli with bits ``(x, z)``, at index ``x + 2 z``.
_LETTERS = np.frombuffer(b"IXZY", dtype=np.uint8)


def pauli_bits(paulis) -> tuple[np.ndarray, np.ndarray]:
    """
    ``(x_bits, z_bits)`` of Pauli strings: row ``j`` holds string ``j``'s X
    and Z parts, ``Y`` setting both.

    Args:
        paulis: Pauli string labels of one length.

    Returns:
        Two ``(len(paulis), nqubits)`` ``uint8`` arrays.
    """
    letters = np.frombuffer("".join(paulis).encode(), dtype=np.uint8).reshape(
        len(paulis), -1
    )
    x_bits = ((letters == ord("X")) | (letters == ord("Y"))).astype(np.uint8)
    z_bits = ((letters == ord("Z")) | (letters == ord("Y"))).astype(np.uint8)
    return x_bits, z_bits


def pauli_labels_of(x_bits: np.ndarray, z_bits: np.ndarray) -> list:
    """The Pauli string labels of bit rows, the inverse of :func:`pauli_bits`."""
    letters = _LETTERS[x_bits.astype(np.int64) + 2 * z_bits.astype(np.int64)]
    return [row.tobytes().decode() for row in letters]


@numba.njit(cache=True)
def _conjugate_sliced(x_words, z_words, sign_words, codes, first_qubits, second_qubits):
    """
    ``g P g^dag`` for every gate ``g`` in order, on bit-sliced Paulis, in place.

    The sign rules are those of Aaronson and Gottesman for ``H``, ``S`` and
    ``CNOT`` (control first), with ``S^dag`` and ``CZ`` derived from them.
    """
    n_words = x_words.shape[1]
    for gate in range(codes.shape[0]):
        code, first, second = codes[gate], first_qubits[gate], second_qubits[gate]
        for word in range(n_words):
            x_first, z_first = x_words[first, word], z_words[first, word]
            if code == 0:  # H
                sign_words[word] ^= x_first & z_first
                x_words[first, word], z_words[first, word] = z_first, x_first
            elif code == 1:  # S
                sign_words[word] ^= x_first & z_first
                z_words[first, word] = z_first ^ x_first
            elif code == 2:  # S^dag
                sign_words[word] ^= x_first & ~z_first
                z_words[first, word] = z_first ^ x_first
            elif code == 3:  # CZ
                x_second, z_second = x_words[second, word], z_words[second, word]
                sign_words[word] ^= x_first & x_second & (z_first ^ z_second)
                z_words[first, word] = z_first ^ x_second
                z_words[second, word] = z_second ^ x_first
            else:  # CNOT, first the control
                x_second, z_second = x_words[second, word], z_words[second, word]
                sign_words[word] ^= x_first & z_second & ~(x_second ^ z_first)
                x_words[second, word] = x_second ^ x_first
                z_words[first, word] = z_first ^ z_second


def _slice(bits: np.ndarray) -> np.ndarray:
    """``(strings, qubits)`` bits as ``(qubits, words)`` 64-bit words, string ``s`` in bit ``s % 64`` of word ``s // 64``."""
    n_strings = bits.shape[0]
    padded = np.zeros((bits.shape[1], -(-n_strings // 64) * 64), dtype=np.uint8)
    padded[:, :n_strings] = bits.T
    return np.packbits(padded, axis=1, bitorder="little").view(np.uint64)


def _unslice(words: np.ndarray, n_strings: int) -> np.ndarray:
    """The inverse of :func:`_slice`."""
    bits = np.unpackbits(words.view(np.uint8), axis=-1, bitorder="little")
    return bits[..., :n_strings].T


def conjugate_through(paulis, signs, gates) -> list:
    """
    ``g P g^dag`` of Pauli strings through Clifford gates, applied in order.

    Args:
        paulis: Pauli string labels of one length.
        signs: their signs, ``+1`` or ``-1``.
        gates: ``(name, qubits)`` pairs, ``name`` in :data:`GATE_CODES` and
            ``qubits`` one qubit, or two for ``CZ`` and ``CNOT`` (control
            first). The first gate is conjugated first, i.e. the operator
            applied is ``g_m ... g_1 P g_1^dag ... g_m^dag``.

    Returns:
        One ``(pauli, sign)`` per input string, in order.
    """
    paulis = list(paulis)
    if not paulis:
        return []
    x_bits, z_bits = pauli_bits(paulis)
    x_words, z_words = _slice(x_bits), _slice(z_bits)
    sign_words = _slice((np.asarray(signs) < 0).astype(np.uint8)[:, None])[0].copy()
    codes = np.array([GATE_CODES[name] for name, _ in gates], dtype=np.int64)
    first_qubits = np.array([qubits[0] for _, qubits in gates], dtype=np.int64)
    second_qubits = np.array([qubits[-1] for _, qubits in gates], dtype=np.int64)
    _conjugate_sliced(x_words, z_words, sign_words, codes, first_qubits, second_qubits)
    n_strings = len(paulis)
    labels = pauli_labels_of(_unslice(x_words, n_strings), _unslice(z_words, n_strings))
    new_signs = 1 - 2 * _unslice(sign_words[None, :], n_strings)[:, 0].astype(np.int64)
    return list(zip(labels, new_signs.tolist()))


def backpropagate_through(paulis, signs, gates) -> list:
    """
    ``C^dag P C`` of Pauli strings, for the circuit ``C`` that runs ``gates``
    in order: the backpropagation of :meth:`~mpstab.engines.StabilizersEngine.backpropagate`.

    Args:
        paulis: Pauli string labels of one length.
        signs: their signs, ``+1`` or ``-1``.
        gates: ``(name, qubits)`` pairs as :func:`conjugate_through` takes
            them, the first gate the first the circuit runs.

    Returns:
        One ``(pauli, sign)`` per input string, in order.
    """
    inverse = [(INVERSE_GATES[name], qubits) for name, qubits in reversed(gates)]
    return conjugate_through(paulis, signs, inverse)
