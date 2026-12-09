"""
Pauli strings in the XZ (symplectic) encoding.

Each single-qubit Pauli is two bits -- one for X, one for Z -- so an ``n``-qubit
string is a single ``2n``-bit Python integer, and multiplication up to phase is
one XOR. The phase is tracked separately as a power of ``i`` in ``{0, 1, 2, 3}``,
since ``X Z = -i Y`` means the encoding alone does not determine it.

Conventions used throughout this module:

* **Bit layout.** Qubit ``q`` owns bits ``2q`` (the X bit) and ``2q + 1`` (the
  Z bit), so qubit 0 sits in the lowest bits and character ``q`` of an ``IXYZ``
  label is qubit ``q``. Per qubit, ``I = 0b00``, ``X = 0b01``, ``Z = 0b10`` and
  ``Y = 0b11``.
* **Phase.** An encoding ``xz`` with phase exponent ``k`` stands for the
  operator ``i^k * prod_q X_q^{x_q} Z_q^{z_q}``, with the X factor written to
  the left of the Z factor on each qubit. Since ``X Z = -i Y``, a ``Y`` is
  ``i X Z``: an explicit label carries one extra factor of ``i`` per ``Y``
  compared with the bare XZ product, and the conversions below add or remove
  it.

This is the representation :class:`~mpstab.engines.stabilizers.NativeStabilizersEngine`
propagates observables in.
"""

from copy import copy

from mpstab.pauli import SYMPLECTIC_CODES, SYMPLECTIC_LABELS

#: Two-bit encoding of each single-qubit Pauli label.
single_pauli_to_xz = dict(SYMPLECTIC_CODES)
#: Inverse of :data:`single_pauli_to_xz`.
xz_to_single_pauli = dict(enumerate(SYMPLECTIC_LABELS))

#: Phase prefix of a label mapped to its exponent ``k`` in ``i^k``.
phase_to_xz = {"i": 1, "-": 2, "-i": 3}
#: Phase exponent ``k`` mapped back to its label prefix.
xz_to_phase = {0: "", 1: "i", 2: "-", 3: "-i"}
#: Phase prefix mapped to the complex number it stands for.
string_to_complex = {"": 1.0, "i": 1.0j, "-": -1.0, "-i": -1.0j}


def string_to_xz(description: str) -> int:
    """
    Encode an explicit ``IXYZ`` string into its XZ integer.

    Args:
        description: unsigned label, character ``q`` acting on qubit ``q``.

    Returns:
        The XZ encoding; the phase is not part of it (see :func:`initial_phase`).
    """
    return sum(
        (
            single_pauli_to_xz[pauli_label] << (2 * qubit)
            for qubit, pauli_label in enumerate(description)
        ),
        start=0,
    )


def xz_to_string(xz_encoding: int, n_qubits: int) -> str:
    """
    Decode an ``n_qubits``-qubit XZ integer back into an explicit ``IXYZ`` string.

    Args:
        xz_encoding: the XZ encoding.
        n_qubits: length of the label to produce, so trailing identities are kept.

    Returns:
        The unsigned label.
    """
    return "".join(
        [
            xz_to_single_pauli[3 & xz_encoding >> (2 * qubit)]
            for qubit in range(n_qubits)
        ]
    )


def xz_to_string_phase(xz_encoding: int, phase: int, n_qubits: int) -> str:
    """
    The phase prefix of the explicit string, as one of ``""``, ``"i"``, ``"-"`` or
    ``"-i"``.

    Undoes the ``i`` per ``Y`` that :func:`initial_phase` folded in, so the
    result matches the ``IXYZ`` string rather than the encoding.

    Args:
        xz_encoding: the XZ encoding.
        phase: the phase exponent ``k`` of the encoded operator.
        n_qubits: number of qubits to scan for ``Y``.

    Returns:
        The phase prefix of the explicit label.
    """
    shift = 0
    for qubit in range(n_qubits):
        # Both the X and the Z bit of this qubit are set: it is a Y, and
        # multiplying by -i (exponent 3) removes the i that Y = i X Z carries.
        shift += (
            phase_to_xz["-i"]
            if ((xz_encoding >> 2 * qubit) & (xz_encoding >> (2 * qubit + 1))) & 1
            else 0
        )
    phase = update_phase(phase, shift)
    return xz_to_phase[phase]


def xz_prod(first_xz_encoding: int, second_xz_encoding: int) -> int:
    """
    Multiply two Pauli strings up to phase: a bitwise XOR of their encodings.

    Per qubit, ``X^a Z^b . X^c Z^d`` is proportional to ``X^(a+c) Z^(b+d)``, and
    since ``X^2 = Z^2 = I`` the exponents add modulo 2, which is XOR. The sign
    from reordering is computed separately by :func:`phase_filp`.

    Args:
        first_xz_encoding: encoding of the left factor.
        second_xz_encoding: encoding of the right factor.

    Returns:
        The encoding of the product.
    """
    return first_xz_encoding ^ second_xz_encoding


def has_X(xz_encoding: int, qubit: int) -> bool:
    """
    Whether the Pauli at ``qubit`` has an X component, i.e. is ``X`` or ``Y``.

    Args:
        xz_encoding: the XZ encoding.
        qubit: the qubit to inspect.

    Returns:
        ``True`` if the X bit of ``qubit`` is set.
    """
    return bool(1 << (2 * qubit) & xz_encoding)


def has_Z(xz_encoding: int, qubit: int) -> bool:
    """
    Whether the Pauli at ``qubit`` has a Z component, i.e. is ``Z`` or ``Y``.

    Args:
        xz_encoding: the XZ encoding.
        qubit: the qubit to inspect.

    Returns:
        ``True`` if the Z bit of ``qubit`` is set.
    """
    return bool(2 << (2 * qubit) & xz_encoding)


def reset_qubit(xz_encoding: int, qubit: int) -> int:
    """
    The same string with ``qubit`` set to the identity.

    Args:
        xz_encoding: the XZ encoding.
        qubit: the qubit to clear.

    Returns:
        The encoding with both bits of ``qubit`` cleared.
    """
    return xz_encoding & (~(3 << (2 * qubit)))


def ith_qubit(xz_encoding: int, qubit: int) -> int:
    """
    The encoding of the single Pauli at ``qubit``.

    Args:
        xz_encoding: the XZ encoding.
        qubit: the qubit to read.

    Returns:
        A two-bit value, as in :data:`single_pauli_to_xz`.
    """
    return 3 & (xz_encoding >> (2 * qubit))


def replace_qubit(xz_encoding: int, qubit: int, replacement: int) -> int:
    """
    The same string with ``qubit`` set to ``replacement``.

    Args:
        xz_encoding: the XZ encoding.
        qubit: the qubit to overwrite.
        replacement: two-bit encoding of the new single-qubit Pauli.

    Returns:
        The updated encoding.
    """
    return reset_qubit(xz_encoding, qubit) | (replacement << 2 * qubit)


def num_qubits(xz_encoding: int) -> int:
    """
    How many qubits an encoding covers, ignoring trailing identities.

    So ``XIZXYII`` reports 5, not 7.

    Args:
        xz_encoding: the XZ encoding.

    Returns:
        The number of two-bit qubit slots up to the highest set bit.
    """
    # bin() has a "0b" prefix: (len - 2) significant bits, rounded up to pairs.
    return int((len(bin(xz_encoding)) - 1) // 2)


def phase_filp(first_xz_encoding: int, second_xz_encoding: int, n_qubits: int) -> bool:
    """
    Whether multiplying two Pauli strings flips the overall sign.

    With the X-before-Z convention, the product on one qubit is
    ``X^a Z^b . X^c Z^d = (-1)^(b c) X^(a+c) Z^(b+d)``: moving the first
    factor's ``Z`` past the second factor's ``X`` costs a ``-1``, because
    ``Z X = -X Z``. The overall sign is the parity of the number of qubits where
    the first string has a Z bit and the second an X bit.

    Args:
        first_xz_encoding: encoding of the left factor.
        second_xz_encoding: encoding of the right factor.
        n_qubits: number of qubits to scan.

    Returns:
        ``True`` if the product picks up a factor of ``-1``.
    """
    # Shift the first string's Z bits (2q + 1) onto the X positions (2q) and
    # mask with the second string's X bits: bit 2q is set where Z X must swap.
    z_first_and_x_second = (first_xz_encoding >> 1) & second_xz_encoding
    flip = False
    for qubit in range(n_qubits):
        flip = not flip if ((z_first_and_x_second >> (2 * qubit)) & 1) else flip
    return flip


def initial_phase(xz_encoding: int, n_qubits: int, starting_phase: int = 0) -> int:
    """
    The phase the encoding implies, on top of ``starting_phase``.

    ``Y`` is stored as the pair ``XZ``, and ``X Z = -i Y``, so each ``Y`` in the
    string contributes a factor of ``i``.

    Args:
        xz_encoding: the XZ encoding of an explicit label.
        n_qubits: number of qubits to scan for ``Y``.
        starting_phase: phase exponent from the label's explicit prefix.

    Returns:
        The phase exponent ``k`` of the encoded operator.
    """
    shift = 0
    for qubit in range(n_qubits):
        # Both the X and the Z bit of this qubit are set: it is a Y.
        shift += (
            phase_to_xz["i"]
            if ((xz_encoding >> 2 * qubit) & (xz_encoding >> (2 * qubit + 1))) & 1
            else 0
        )
    return update_phase(starting_phase, shift)


def update_phase(phase, shift):
    """
    Multiply a phase ``i^phase`` by ``i^shift``.

    Args:
        phase: the current phase exponent.
        shift: the exponent to add.

    Returns:
        The new exponent, reduced modulo 4 (``i^4 = 1``).
    """
    return (phase + shift) & 3


# HUMAN FRIENDLY INTERFACE


class Pauli:
    """
    An XZ-encoded Pauli string with a global phase in ``{1, -1, i, -i}``.

    Attributes:
        xz: the XZ encoding (see the module docstring for the bit layout).
        n: number of qubits.
        phase: exponent ``k`` such that the operator is ``i^k`` times the
            X-before-Z product of :attr:`xz`.
    """

    def __init__(self, description: str | int, n: int | None = None) -> None:
        """
        Args:
            description: an ``IXYZ`` string, optionally prefixed by ``i``, ``-`` or
                ``-i``; or an XZ encoding as an integer.
            n: number of qubits, only used with an integer ``description``, where
                trailing identities are otherwise unrecoverable.
        """
        if type(description) is int:
            self.xz = description
            self.n = n if n is not None else num_qubits(description)
            self.phase = initial_phase(self.xz, self.n)
            return

        # Strip up to two prefix characters ("-" then "i"), adding their phases.
        starting_phase = 0
        if description[0] in phase_to_xz.keys():
            starting_phase += phase_to_xz[description[0]]
            description = description[1:]
            if description[0] in phase_to_xz.keys():
                starting_phase += phase_to_xz[description[0]]
                description = description[1:]

        self.xz = string_to_xz(description)
        self.n = len(description)
        self.phase = initial_phase(self.xz, self.n, starting_phase)

    def __repr__(self) -> str:
        return self.to_string(ignore_phase=False)

    def to_string(self, ignore_phase=False):
        """
        The explicit ``IXYZ`` string, with its phase prefix unless suppressed.

        Args:
            ignore_phase: if ``True``, return only the unsigned label.

        Returns:
            E.g. ``"-iXZ"``, or ``"XZ"`` with ``ignore_phase=True``.
        """
        string = xz_to_string(self.xz, self.n)
        if not ignore_phase:
            string = xz_to_string_phase(self.xz, self.phase, self.n) + string
        return string

    def complex_phase(self):
        """
        The phase of the explicit label as a complex number.

        Returns:
            One of ``1``, ``-1``, ``1j`` or ``-1j``.
        """
        return string_to_complex[xz_to_string_phase(self.xz, self.phase, self.n)]

    def __matmul__(self, other: "Pauli") -> "Pauli":
        """
        The product with ``other``, as a new instance; never in place.

        Args:
            other: the right factor.

        Returns:
            ``self . other``, with encoding, phase and sign bookkeeping combined.
        """
        result = copy(self)
        result.xz = xz_prod(self.xz, other.xz)
        # The phases of the two factors multiply...
        result._update_phase(other.phase)

        # ...and reordering the X and Z factors may add a sign.
        if phase_filp(self.xz, other.xz, self.n):
            result._update_phase(phase_to_xz["-"])
        return result

    def __getitem__(self, qubit: int) -> int:
        """The two-bit encoding of the Pauli on ``qubit``."""
        return ith_qubit(self.xz, qubit)

    def __setitem__(self, qubit: int, pauli: int) -> None:
        """Overwrite the Pauli on ``qubit`` with the two-bit encoding ``pauli``."""
        self.xz = replace_qubit(self.xz, qubit, pauli)

    def _has_X(self, qubit: int) -> bool:
        """Whether the Pauli on ``qubit`` is ``X`` or ``Y``."""
        return has_X(self.xz, qubit)

    def _has_Z(self, qubit: int) -> bool:
        """Whether the Pauli on ``qubit`` is ``Z`` or ``Y``."""
        return has_Z(self.xz, qubit)

    def _update_phase(self, phase_shift: int) -> None:
        """Multiply the phase in place by ``i^phase_shift``."""
        self.phase = update_phase(self.phase, phase_shift)

    def apply(self, tableau) -> None:
        """
        Conjugate this string in place by a
        :class:`~mpstab.engines.stabilizers.native.tableaus.Tableau`.

        The tableau gives the image of X and Z on each qubit it touches, and
        conjugation is multiplicative, so the images of the components present on
        those qubits are multiplied together and substituted back in.

        Example: conjugating ``Y_0 = i X_0 Z_0`` by ``H`` gives
        ``i H(X)H(Z) = i Z_0 X_0 = -Y_0``; the ``i`` is already in
        :attr:`phase`, and the product of the images supplies the rest.

        Args:
            tableau: the conjugation rule of one gate.
        """
        # Accumulate the images over the qubits the tableau touches, in the
        # X-before-Z order of the encoding.
        image = Pauli(0, n=len(tableau.qubits))
        for position, qubit in enumerate(tableau.qubits):
            if self._has_X(qubit):
                image = image @ tableau.XTableau.conjugates[position]
            if self._has_Z(qubit):
                image = image @ tableau.ZTableau.conjugates[position]

        # The image is written on the tableau's local qubits 0, 1, ...; copy it
        # back onto the global qubits it stands for.
        for position, qubit in enumerate(tableau.qubits):
            self[qubit] = image[position]
        self._update_phase(image.phase)
