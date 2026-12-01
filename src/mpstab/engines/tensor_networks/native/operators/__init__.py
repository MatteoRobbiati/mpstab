"""
Matrix product operators for the pure-Python tensor network.

:class:`MPO` is the shared chain layout;
:mod:`~mpstab.engines.tensor_networks.native.operators.gates` builds the gates
and :mod:`~mpstab.engines.tensor_networks.native.operators.observables` the
Pauli observables on top of it.
"""

from mpstab.engines.tensor_networks.native.operators.mpo import MPO

__all__ = ["MPO"]
