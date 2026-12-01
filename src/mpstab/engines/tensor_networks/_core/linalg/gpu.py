"""
GPU backends: CuPy arrays, with CuPy's or cuTensorNet's factorizations.

cupy is an optional dependency, imported here only if installed; a backend
needs it (or another array module with its API, passed explicitly) only when
it is built.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from mpstab.engines.tensor_networks._core.linalg.base import Linalg

try:
    import cupy
except ImportError:
    cupy = None


class CupyLinalg(Linalg):
    """
    CuPy arrays, with the thin QR and SVD of ``cupy.linalg`` (cuSOLVER). The
    truncated splits are the :class:`~mpstab.engines.Linalg` defaults, so
    truncation follows the shared ``"rsum2"`` rule.
    """

    def __init__(self, cupy_module: Any = None):
        """
        Args:
            cupy_module: the cupy module to run on, or ``None`` for the
                installed one. Any module with cupy's API works.

        Raises:
            ImportError: if ``cupy_module`` is ``None`` and cupy is not
                installed.
        """
        if cupy_module is None:
            if cupy is None:
                raise ImportError(
                    'CupyLinalg needs cupy: pip install "mpstab[cutensornet]"'
                )
            cupy_module = cupy
        self.xp = cupy_module

    def to_numpy(self, array) -> np.ndarray:
        """Copy a device array to the host as a numpy array."""
        return self.xp.asnumpy(array)

    def qr(self, matrix):
        """Thin QR ``(matrix_q, matrix_r)`` by ``cupy.linalg.qr``."""
        return self.xp.linalg.qr(matrix, mode="reduced")

    def svd(self, matrix):
        """Thin SVD ``(matrix_u, singular_values, matrix_vh)`` by ``cupy.linalg``."""
        return self.xp.linalg.svd(matrix, full_matrices=False)


class CuTensorNetLinalg(CupyLinalg):
    """
    The kernels' factorizations on the GPU: CuPy arrays, QR and SVD by
    cuTensorNet's tensor decompositions.
    """

    def __init__(self, cuquantum: Any, reuse_handle: bool = True):
        """
        Args:
            cuquantum: the cupy and cuTensorNet entry points, a
                :class:`~mpstab.engines.tensor_networks.cutensornet.CuQuantumAPI`.
            reuse_handle: create one cuTensorNet handle per device, on first
                use, and pass it to every call.
        """
        super().__init__(cuquantum.cupy)
        self._cuquantum = cuquantum
        self.reuse_handle = reuse_handle and cuquantum.create_handle is not None
        #: One cuTensorNet handle per device, created on first use there.
        self._handles: dict = {}

    @property
    def options(self) -> dict | None:
        """
        The options of every cuTensorNet call: the current device's handle,
        so switching devices with ``cupy.cuda.Device(i).use()`` is followed.
        ``None`` when handles are not reused, so cuTensorNet makes its own.
        """
        if not self.reuse_handle:
            return None
        device = self.xp.cuda.runtime.getDevice()
        handle = self._handles.get(device)
        if handle is None:
            handle = self._handles[device] = self._cuquantum.create_handle()
        return {"handle": handle}

    def close(self):
        """Destroy the handles this backend created."""
        handles, self._handles = self._handles, {}
        if self._cuquantum.destroy_handle is None:
            return
        for device, handle in handles.items():
            with self.xp.cuda.Device(device):
                self._cuquantum.destroy_handle(handle)

    def __del__(self):
        """Release the cuTensorNet handles when the backend is collected."""
        try:
            self.close()
        except Exception:  # interpreter shutdown: CUDA may already be gone
            pass

    def qr(self, matrix):
        """Thin QR ``(matrix_q, matrix_r)`` by cuTensorNet's tensor decomposition.

        The subscripts ``"ij->ik,kj"`` split the matrix over a new shared index
        ``k``, which is exactly the thin QR of a matrix.
        """
        matrix_q, matrix_r = self._cuquantum.decompose(
            "ij->ik,kj",
            matrix,
            method=self._cuquantum.QRMethod(),
            options=self.options,
        )
        return matrix_q, matrix_r

    def svd(self, matrix):
        """Thin SVD ``(matrix_u, singular_values, matrix_vh)`` by cuTensorNet.

        Same subscripts as :meth:`qr`; with the SVD method the singular values
        come back separately, so ``matrix = matrix_u @ diag(s) @ matrix_vh``.
        """
        matrix_u, singular_values, matrix_vh = self._cuquantum.decompose(
            "ij->ik,kj",
            matrix,
            method=self._cuquantum.SVDMethod(),
            options=self.options,
        )
        return matrix_u, singular_values, matrix_vh
