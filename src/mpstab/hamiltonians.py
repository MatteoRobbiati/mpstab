"""Observables, normalised into the one form mpstab works with.

The expectation and gradient methods of :class:`~mpstab.HSMPO`, with and
without noise, take their ``observable`` argument in one of three forms:

- a Pauli string, such as ``"ZZII"``: one observable, one result;
- a ``{pauli_string: coefficient}`` dict, such as
  ``{"ZZII": 0.5, "IXXI": -1.0}``, or a qibo ``SymbolicHamiltonian``: one
  observable, the weighted sum of its terms, one result;
- a list of observables, each a Pauli string, a dict or a
  ``SymbolicHamiltonian``, such as
  ``["ZZII", "IXXI", {"ZZII": 0.5, "IXXI": -1.0}]``: several observables, one
  result per entry, in the same order.

A dict is a sum, a list is several observables. Methods about one observable
only, such as :meth:`~mpstab.HSMPO.minimize_expectation`, take the first two
forms. :func:`observable_list` reads the argument by this rule, and
:func:`pauli_terms` turns one observable into
the ``{pauli_string: coefficient}`` map plus constant that everything
downstream -- MPO construction, Clifford backpropagation, measurement planning
-- works with.

Example::

    from mpstab import HSMPO
    from mpstab.models.ansatze import KickedIsing

    hsmpo = HSMPO(KickedIsing(nqubits=4, n_steps=2, theta_h=0.7))

    # A Pauli string: one value.
    value = hsmpo.expectation(observable="ZZII")

    # A dict: one value, 0.5 <ZZII> - <IXXI>.
    value = hsmpo.expectation(observable={"ZZII": 0.5, "IXXI": -1.0})

    # A list: an array, [<ZZII>, <IXXI>, 0.5 <ZZII> - <IXXI>].
    values = hsmpo.expectation(
        observable=["ZZII", "IXXI", {"ZZII": 0.5, "IXXI": -1.0}]
    )
"""

from __future__ import annotations

from typing import List, Union

from qibo import symbols
from qibo.backends import Backend
from qibo.hamiltonians import SymbolicHamiltonian

from mpstab.pauli import validate_pauli_string

#: One observable: a Pauli string, a ``{pauli_string: coefficient}`` dict or a
#: qibo ``SymbolicHamiltonian``.
Observable = Union[str, dict, SymbolicHamiltonian]

#: What an ``observable=`` argument takes: one :data:`Observable`, or a list of
#: them for one result per entry.
Observables = Union[Observable, List[Observable]]


def observable_list(observable: Observables) -> tuple[list, bool]:
    """
    The observables an ``observable=`` argument stands for, and whether it is a
    list of them.

    Args:
        observable: one observable, a Pauli string, a
            ``{pauli_string: coefficient}`` dict or a qibo
            ``SymbolicHamiltonian``; or a list of them.

    Returns:
        ``([observable], False)`` for one observable, and
        ``(list(observable), True)`` for a list, so that a method can compute
        one result per entry and return the only one, or all of them.

    Raises:
        ValueError: for an empty list, or a list with an entry that is not one
            observable, such as a list inside the list: a sum of Pauli
            strings is one observable, a dict.

    Example::

        from mpstab.hamiltonians import observable_list

        observable_list("ZZII")                        # (["ZZII"], False)
        observable_list({"ZZII": 0.5, "IXXI": -1.0})   # ([{...}], False)
        observable_list(["ZZII", "IXXI"])              # (["ZZII", "IXXI"], True)
        observable_list(["ZZII", {"IXXI": -1.0}])      # (["ZZII", {...}], True)
    """
    if not isinstance(observable, (list, tuple)):
        return [observable], False
    single_types = (str, dict, SymbolicHamiltonian)
    if not observable or not all(isinstance(one, single_types) for one in observable):
        raise ValueError(
            "A list of observables takes one observable per entry: a Pauli "
            "string, a {pauli_string: coefficient} dict or a qibo "
            "SymbolicHamiltonian, such as ['ZZII', {'ZZII': 0.5, 'IXXI': -1.0}], "
            "and gives one result per entry. A sum of Pauli strings is one "
            "observable, a dict, not a list."
        )
    return list(observable), True


def pauli_terms(observable: Observable, nqubits: int) -> tuple[float, dict]:
    """
    Normalise one observable into ``(constant, {pauli_string: coefficient})``.

    Accepted formats:

    - a Pauli string, e.g. ``"XZIZ"``, taken with coefficient 1;
    - a ``{pauli_string: coefficient}`` mapping, returned as given;
    - a qibo ``SymbolicHamiltonian``, whose terms are padded with identities to
      the full width and summed when two terms share a string.

    The constant offset is returned separately rather than as an all-identity
    term, so callers add it once instead of measuring it.

    Raises:
        ValueError: for a list, which is several observables
            (:func:`observable_list`), or any other type.
    """
    if isinstance(observable, str):
        validate_pauli_string(observable, nqubits)
        return 0.0, {observable: 1.0}

    if isinstance(observable, dict):
        for pauli in observable:
            validate_pauli_string(pauli, nqubits)
        return 0.0, dict(observable)

    if isinstance(observable, SymbolicHamiltonian):
        terms: dict = {}
        coefficients, names, targets = observable.simple_terms
        for coefficient, term_names, term_targets in zip(coefficients, names, targets):
            labels = ["I"] * nqubits
            for name, qubit in zip(term_names, term_targets):
                labels[qubit] = name
            pauli = "".join(labels)
            terms[pauli] = terms.get(pauli, 0.0) + coefficient.real
        return observable.constant.real, terms

    if isinstance(observable, (list, tuple)):
        raise ValueError(
            "A list is several observables, one result each, which this function "
            "does not take. For a sum of Pauli strings, pass a {pauli_string: "
            "coefficient} dict, such as {'ZZII': 0.5, 'IXXI': -1.0}."
        )

    raise ValueError(
        f"Unsupported observable type {type(observable).__name__}. Pass a Pauli "
        "string, a {pauli_string: coefficient} dict or a qibo SymbolicHamiltonian."
    )


def pauli_string_to_hamiltonian(
    pauli: str, backend: Backend | None = None
) -> SymbolicHamiltonian:
    """The qibo ``SymbolicHamiltonian`` for a single Pauli string, e.g. ``"XZIY"``."""
    validate_pauli_string(pauli)
    form = 1
    for qubit, label in enumerate(pauli):
        form *= getattr(symbols, label)(qubit)
    return SymbolicHamiltonian(form=form, backend=backend)
