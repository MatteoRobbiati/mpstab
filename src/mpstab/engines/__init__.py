"""
The computational engines a surrogate runs on.

A simulator such as :class:`~mpstab.evolutors.hsmpo.HSMPO` splits a circuit
into a Clifford part and a non-Clifford part, and hands each to its own
engine:

- a **stabilizers engine** backpropagates Pauli observables through the
  Clifford gates (:class:`StimEngine`, backed by stim);
- a **tensor-network engine** stores the state as a matrix product state
  (MPS), evolves it through the non-Clifford rotations and contracts
  expectation values (:class:`QuimbEngine`, backed by quimb, the default;
  :class:`CuTensorNetEngine`, on NVIDIA GPUs through cuTensorNet;
  :class:`TenpyEngine`, numpy site arrays with TeNPy's DMRG).

The abstract classes :class:`StabilizersEngine` and
:class:`TensorNetworkEngine` are the interface a custom engine implements. A
tensor-network engine only describes how it stores states and operators (as
lists of site arrays, see :class:`SiteMPS` and :class:`SiteMPO`, on the array
module and factorizations of a :class:`Linalg`), and inherits the MPS
algorithms from :class:`TensorNetworkEngine`.

Pick the engines when building a simulator::

    HSMPO(ansatz, stab_engine=StimEngine(), tn_engine=CuTensorNetEngine())

:class:`NativeStabilizersEngine` and :class:`NativeTensorNetworkEngine` are
pure-Python implementations of that interface, kept as readable examples of
how each engine works. They are slower than stim and quimb and cover less: no
DMRG and no operator-side conjugation, so no head/tail split in
:class:`~mpstab.evolutors.hqsmpo.HQSMPO`.
"""

from mpstab.engines.stabilizers.abstract import StabilizersEngine
from mpstab.engines.stabilizers.native import NativeStabilizersEngine
from mpstab.engines.stabilizers.stim import StimEngine
from mpstab.engines.tensor_networks._core.linalg import Linalg
from mpstab.engines.tensor_networks._core.sites import SiteMPO, SiteMPS
from mpstab.engines.tensor_networks.abstract import TensorNetworkEngine
from mpstab.engines.tensor_networks.cutensornet import CuTensorNetEngine
from mpstab.engines.tensor_networks.native import NativeTensorNetworkEngine
from mpstab.engines.tensor_networks.quimb import QuimbEngine
from mpstab.engines.tensor_networks.tenpy import TenpyEngine

__all__ = [
    "CuTensorNetEngine",
    "Linalg",
    "NativeStabilizersEngine",
    "NativeTensorNetworkEngine",
    "QuimbEngine",
    "SiteMPO",
    "SiteMPS",
    "StabilizersEngine",
    "StimEngine",
    "TenpyEngine",
    "TensorNetworkEngine",
]
