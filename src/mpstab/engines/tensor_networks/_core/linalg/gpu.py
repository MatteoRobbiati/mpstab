"""GPU backends: CuPy arrays, with cuTensorNet's factorizations."""

from __future__ import annotations

from typing import Any

import numpy as np

from mpstab.engines.tensor_networks._core.linalg.base import Linalg


class CuTensorNetLinalg(Linalg):
    """
    The kernels' factorizations on the GPU: CuPy arrays, QR and SVD by
    cuTensorNet's tensor decompositions. The truncated splits are the
    :class:`~mpstab.engines.Linalg` defaults, so truncation follows the shared
    ``"rsum2"`` rule.
    """

    def __init__(self, cuquantum: Any, reuse_handle: bool = True):
        self._cq = cuquantum
        self.xp = cuquantum.cupy
        self.reuse_handle = reuse_handle and cuquantum.create_handle is not None
        #: One cuTensorNet handle per device, created on first use there.
        self._handles: dict = {}

    @property
    def options(self) -> dict | None:
        """
        The options of every cuTensorNet call: the current device's handle,
        so switching devices with ``cupy.cuda.Device(i).use()`` is followed.
        """
        if not self.reuse_handle:
            return None
        device = self.xp.cuda.runtime.getDevice()
        handle = self._handles.get(device)
        if handle is None:
            handle = self._handles[device] = self._cq.create_handle()
        return {"handle": handle}

    def close(self):
        """Destroy the handles this backend created."""
        handles, self._handles = self._handles, {}
        if self._cq.destroy_handle is None:
            return
        for device, handle in handles.items():
            with self.xp.cuda.Device(device):
                self._cq.destroy_handle(handle)

    def __del__(self):
        try:
            self.close()
        except Exception:  # interpreter shutdown: CUDA may already be gone
            pass

    def asarray(self, array):
        return self.xp.asarray(array)

    def to_numpy(self, array) -> np.ndarray:
        return self.xp.asnumpy(array)

    def qr(self, matrix):
        q, r = self._cq.decompose(
            "ij->ik,kj", matrix, method=self._cq.QRMethod(), options=self.options
        )
        return q, r

    def svd(self, matrix):
        u, s, vh = self._cq.decompose(
            "ij->ik,kj", matrix, method=self._cq.SVDMethod(), options=self.options
        )
        return u, s, vh
