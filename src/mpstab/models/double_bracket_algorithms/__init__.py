"""
Double-bracket quantum algorithms emulated on matrix product states.

The recursions of these algorithms compile phases about the current state
from the circuit that prepared it, so their circuits grow exponentially with
the steps. The emulators apply each phase as a rank-one update instead, at a
cost linear in the number of steps:

- :class:`DBQITE`: double-bracket imaginary-time evolution;
- :class:`DBMEX`: several low-lying eigenstates at once, the rank-one phase
  replaced by a rank-``r`` one;
- :class:`DBQSP`: double-bracket quantum signal processing, a polynomial of
  ``H`` given by its roots;
- :func:`thermofield_double` and :func:`imaginary_time_roots`: thermal states
  through the thermofield double, with either.

All share :class:`DoubleBracketEmulator`: :class:`BlockTEBD` evolutions and
true-SVD truncation on :class:`ArrayMPS`.
"""

from mpstab.models.double_bracket_algorithms.base import DoubleBracketEmulator
from mpstab.models.double_bracket_algorithms.dbmex import DBMEX
from mpstab.models.double_bracket_algorithms.dbqite import DBQITE
from mpstab.models.double_bracket_algorithms.dbqsp import DBQSP
from mpstab.models.double_bracket_algorithms.evolution import BlockTEBD
from mpstab.models.double_bracket_algorithms.mps import ArrayMPS, overlap
from mpstab.models.double_bracket_algorithms.thermal import (
    imaginary_time_roots,
    thermofield_double,
)

__all__ = [
    "DBMEX",
    "DBQITE",
    "DBQSP",
    "DoubleBracketEmulator",
    "BlockTEBD",
    "ArrayMPS",
    "overlap",
    "thermofield_double",
    "imaginary_time_roots",
]
