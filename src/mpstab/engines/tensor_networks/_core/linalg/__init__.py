"""
The array module and factorizations the MPS kernels run on, one backend per
module: the abstract :class:`~.base.Linalg`, NumPy and LAPACK on the CPU
(:mod:`.cpu`), CuPy on the GPU (:mod:`.gpu`).
"""

from mpstab.engines.tensor_networks._core.linalg.base import DEFAULT_SVD_CUTOFF, Linalg
from mpstab.engines.tensor_networks._core.linalg.cpu import NUMPY, NumpyLinalg
from mpstab.engines.tensor_networks._core.linalg.gpu import (
    CupyLinalg,
    CuTensorNetLinalg,
)

__all__ = [
    "CupyLinalg",
    "CuTensorNetLinalg",
    "DEFAULT_SVD_CUTOFF",
    "Linalg",
    "NUMPY",
    "NumpyLinalg",
]
