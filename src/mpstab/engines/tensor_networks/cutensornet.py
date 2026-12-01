"""
Tensor-network engine on NVIDIA GPUs, backed by cuTensorNet.

States and operators live on the GPU as CuPy site arrays (:class:`SiteMPS`,
:class:`SiteMPO`). The engine supplies only the representation hooks of
:class:`~mpstab.engines.TensorNetworkEngine`; every algorithm (windowed Pauli
rotations, expectation values, operator conjugation, transition amplitudes) is
the shared one, run on the GPU through a :class:`~mpstab.engines.Linalg` whose
QR and SVD are cuTensorNet's tensor decompositions
(``cuquantum.tensornet.tensor.decompose``). Expectation values of general
operators are contracted as one network by cuTensorNet's ``contract``, with
its path optimizer.

Truncation uses the same ``"rsum2"`` rule as :class:`~mpstab.engines.QuimbEngine`
(the singular values of each split are read back to the host to pick the kept
rank), so both engines produce the same states up to floating-point roundoff.

Needs ``cupy`` and ``cuquantum``, both imported when the engine is first
built: ``pip install "mpstab[cutensornet]"`` (CUDA 12 wheels). The engine runs
on CuPy's current device; select another GPU with
``cupy.cuda.Device(i).use()``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from mpstab.engines.tensor_networks._core.linalg import CuTensorNetLinalg
from mpstab.engines.tensor_networks._core.sites import (
    SiteMPO,
    SiteMPS,
    pauli_mpo_sites,
    product_state_sites,
)
from mpstab.engines.tensor_networks.abstract import TensorNetworkEngine

# cupy and cuquantum are optional dependencies. cuquantum moved its Python API
# from ``cuquantum.cutensornet`` (23.x-24.x) to ``cuquantum.tensornet`` (25.x).
try:
    import cupy
except ImportError:
    cupy = None
try:
    from cuquantum.tensornet import contract
    from cuquantum.tensornet.tensor import QRMethod, SVDMethod, decompose
except ImportError:
    try:
        from cuquantum import contract
        from cuquantum.cutensornet.tensor import QRMethod, SVDMethod, decompose
    except ImportError:
        contract = decompose = QRMethod = SVDMethod = None
try:
    from cuquantum.bindings import cutensornet as _cutensornet_bindings
except ImportError:
    try:
        from cuquantum import cutensornet as _cutensornet_bindings
    except ImportError:
        _cutensornet_bindings = None

_INSTALL_HINT = (
    "CuTensorNetEngine needs cupy and cuquantum (NVIDIA cuTensorNet): "
    'pip install "mpstab[cutensornet]"'
)


@dataclass(frozen=True)
class CuQuantumAPI:
    """
    The cupy and cuTensorNet entry points the engine uses: everything it
    calls on the GPU goes through these.

    :class:`CuTensorNetEngine` builds one from the installed packages; passing
    another (``cuquantum=``) runs the engine on any implementation with the
    same signatures, e.g. a NumPy stand-in to test the engine without a GPU.
    """

    cupy: Any
    contract: Callable
    decompose: Callable
    QRMethod: type
    SVDMethod: type
    create_handle: Callable | None = None
    destroy_handle: Callable | None = None


def _load_cuquantum() -> CuQuantumAPI:
    """
    cupy and cuTensorNet's Python API, as imported at module load.

    The handle functions are optional: without them every decomposition
    creates its own cuTensorNet handle.

    Returns:
        The :class:`CuQuantumAPI` of the installed packages.

    Raises:
        ImportError: if either package is missing.
    """
    if cupy is None or decompose is None:
        raise ImportError(_INSTALL_HINT)
    create_handle = getattr(_cutensornet_bindings, "create", None)
    destroy_handle = getattr(_cutensornet_bindings, "destroy", None)
    return CuQuantumAPI(
        cupy, contract, decompose, QRMethod, SVDMethod, create_handle, destroy_handle
    )


class CuTensorNetEngine(TensorNetworkEngine):
    """
    MPS evolution and MPO expectation values on an NVIDIA GPU via cuTensorNet.

    It covers what :class:`~mpstab.evolutors.hsmpo.HSMPO` and
    :class:`~mpstab.evolutors.hqsmpo.HQSMPO` need, including the head/tail
    split, the noisy estimators' transition amplitudes and the analytic
    gradient with ``method="flips"``. DMRG, the adjoint gradient (which needs
    :meth:`~mpstab.engines.TensorNetworkEngine.apply_pauli_sum`) and the
    plain-MPS baseline :attr:`~mpstab.evolutors.hsmpo.HSMPO.truncation_fidelity_pure_tn`
    stay with :class:`~mpstab.engines.QuimbEngine`.

    Initial states must be product states (one-qubit gates only), which is
    all :class:`~mpstab.evolutors.hsmpo.HSMPO` builds.
    """

    #: CUDA cannot be used in a child forked after the parent initialized it.
    process_start_method = "spawn"

    def __init__(
        self,
        svd_cutoff: float | None = None,
        dtype: str = "complex128",
        reuse_handle: bool = True,
        cuquantum: CuQuantumAPI | None = None,
    ):
        """
        Args:
            svd_cutoff: singular-value cutoff (``"rsum2"`` mode, relative) when
                compressing. ``None`` keeps quimb's default (``1e-10``), so
                results match :class:`~mpstab.engines.QuimbEngine`; ``0.0``
                truncates only through ``max_bond_dimension``.
            dtype: ``"complex128"`` or ``"complex64"``. Single precision halves
                memory and is markedly faster on consumer GPUs, at about
                ``1e-7`` relative accuracy.
            reuse_handle: create one cuTensorNet handle per device, on first
                use, and pass it to every call instead of letting each
                decomposition create its own. Handles are destroyed with the
                engine.
            cuquantum: the cupy and cuTensorNet functions to run on, or
                ``None`` to use the installed packages. Must pickle for
                ``noisy_expectation`` with ``n_workers``.

        Raises:
            ImportError: if cupy or cuquantum is not installed.
            ValueError: on an unsupported ``dtype``.
        """
        if dtype not in ("complex128", "complex64"):
            raise ValueError(
                f"Unsupported dtype {dtype!r}, expected 'complex128' or 'complex64'."
            )
        self.svd_cutoff = svd_cutoff
        self.dtype = dtype
        self.reuse_handle = reuse_handle
        self._injected_cuquantum = cuquantum
        self._setup()

    def _setup(self):
        """
        Import the GPU stack and build the linear-algebra backend.

        Kept separate from ``__init__`` because an unpickled engine (in a
        worker process) has to redo exactly this step.
        """
        self._cuquantum = (
            self._injected_cuquantum
            if self._injected_cuquantum is not None
            else _load_cuquantum()
        )
        self._linalg = CuTensorNetLinalg(self._cuquantum, self.reuse_handle)

    def __getstate__(self):
        """The engine's attributes for pickling, without modules and handles."""
        # Modules and handles do not pickle, which sending the engine to
        # another process (noisy_expectation with n_workers) needs: the child
        # imports the packages again, or unpickles an injected API.
        state = self.__dict__.copy()
        del state["_cuquantum"], state["_linalg"]
        return state

    def __setstate__(self, state):
        """Restore a pickled engine, rebuilding its GPU stack."""
        self.__dict__.update(state)
        self._setup()

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(svd_cutoff={self.svd_cutoff!r}, "
            f"dtype={self.dtype!r})"
        )

    @property
    def linalg(self) -> CuTensorNetLinalg:
        """
        CuPy arrays with cuTensorNet's QR and SVD: what the shared kernels
        run on for this engine.
        """
        return self._linalg

    def _device(self, array):
        """
        Copy a host (numpy) array to the GPU, in the engine's dtype.

        Args:
            array: a numpy array.

        Returns:
            A CuPy array on the current device.
        """
        return self._cuquantum.cupy.asarray(array, dtype=self.dtype)

    # -- representation --------------------------------------------------

    def build_circuit_mps(
        self,
        n: int,
        initial_state_circuit: Any,
        max_bond_dimension: int | None = None,
    ) -> SiteMPS:
        """
        The product state a qibo circuit of one-qubit gates prepares, as a
        bond-1 :class:`SiteMPS` on the GPU (every site is normalized, so any
        center is canonical).

        Args:
            n: number of qubits.
            initial_state_circuit: the qibo circuit of one-qubit gates.
            max_bond_dimension: unused, a product state has bond 1.

        Returns:
            A :class:`SiteMPS` with center 0.

        Raises:
            ValueError: if the circuit entangles any pair of qubits.
        """
        host_sites = product_state_sites(n, initial_state_circuit)
        return SiteMPS([self._device(host_site) for host_site in host_sites], center=0)

    def pauli_mpo(self, pauli_string: str | object) -> SiteMPO:
        """
        The bond-1 :class:`SiteMPO` of a Pauli string, which remembers the
        string so :meth:`pauli_string_of` can recognise it.

        Args:
            pauli_string: one letter among ``I``, ``X``, ``Y``, ``Z`` per qubit.

        Returns:
            A :class:`SiteMPO` on the GPU.
        """
        pauli = "".join(pauli_string).upper()
        return SiteMPO(
            [self._device(host_site) for host_site in pauli_mpo_sites(pauli)], pauli
        )

    def pauli_string_of(self, operator: SiteMPO) -> str | None:
        """
        The Pauli string a :meth:`pauli_mpo` result stands for.

        Args:
            operator: a :class:`SiteMPO`.

        Returns:
            The string, or ``None`` for an operator not built from one.
        """
        return operator.pauli if isinstance(operator, SiteMPO) else None

    def state_sites(self, state_circuit: SiteMPS) -> SiteMPS:
        """
        The state itself: a :class:`SiteMPS` is its own canonical view.

        Args:
            state_circuit: a :class:`SiteMPS`.

        Returns:
            The same object.

        Raises:
            TypeError: if the state is not a :class:`SiteMPS`.
        """
        if not isinstance(state_circuit, SiteMPS):
            raise TypeError(
                f"{type(self).__name__} states are SiteMPS, got "
                f"{type(state_circuit).__name__}."
            )
        return state_circuit

    def state_from_sites(self, sites: list, center: int) -> SiteMPS:
        """
        A :class:`SiteMPS` on the given site arrays.

        Args:
            sites: one ``(left, phys, right)`` CuPy array per site.
            center: their orthogonality center.

        Returns:
            A :class:`SiteMPS` holding ``sites`` (not copied).
        """
        return SiteMPS(sites, center)

    def operator_sites(self, operator: SiteMPO) -> list:
        """
        The operator's ``(left, 4, right)`` CuPy site arrays.

        Args:
            operator: a :class:`SiteMPO`.

        Returns:
            A new list holding the operator's arrays (not copied).
        """
        return list(operator.sites)

    def operator_from_sites(self, sites: list, like: Any) -> SiteMPO:
        """
        A :class:`SiteMPO` on the given site arrays.

        Args:
            sites: one ``(left, 4, right)`` CuPy array per site.
            like: unused, a :class:`SiteMPO` carries no metadata to copy.

        Returns:
            A :class:`SiteMPO` with no Pauli string attached.
        """
        return SiteMPO(sites)

    def operator_site_arrays(self, operator: SiteMPO) -> list:
        """
        The MPO's sites as numpy ``(left, right, out, in)`` arrays, copied
        from the GPU to the host.

        Args:
            operator: a :class:`SiteMPO`.

        Returns:
            One complex numpy array per site.
        """
        host_arrays = []
        for operator_site in operator.sites:
            left_bond, _, right_bond = operator_site.shape
            # (left, 2 * out + in, right) -> (left, out, in, right)
            # -> (left, right, out, in)
            host_arrays.append(
                self._cuquantum.cupy.asnumpy(
                    operator_site.reshape(left_bond, 2, 2, right_bond).transpose(
                        0, 3, 1, 2
                    )
                ).astype(complex)
            )
        return host_arrays

    def copy_state(self, state_circuit: SiteMPS) -> SiteMPS:
        """
        A copy sharing the site arrays, which no operation writes into.

        Args:
            state_circuit: a :class:`SiteMPS`.

        Returns:
            A new :class:`SiteMPS`.
        """
        return state_circuit.copy()

    def bond_dimension(self, state_circuit: SiteMPS) -> int:
        """
        The largest bond dimension of the state.

        Args:
            state_circuit: a :class:`SiteMPS`.

        Returns:
            Its largest bond.
        """
        return state_circuit.max_bond()

    # -- cuTensorNet contraction -------------------------------------------

    def _operator_expectation(self, state_sites, operator_sites) -> complex:
        """
        Unnormalized ``<psi|O|psi>`` as one network, ``bra - MPO - ket``,
        contracted by cuTensorNet with its own path optimizer.

        The network is handed to ``contract`` in its interleaved form: each
        operand followed by the list of integer labels ("modes") of its
        indices; equal labels are summed over. Each kind of index gets a block
        of ``n_sites + 1`` consecutive labels, one per position along the
        chain, so the bond between sites ``site`` and ``site + 1`` is labelled
        by position ``site + 1``.

        Args:
            state_sites: the state's ``(left, phys, right)`` site arrays.
            operator_sites: the operator's ``(left, 4, right)`` site arrays.

        Returns:
            The complex contraction value.
        """
        n_sites = len(state_sites)
        # The kinds of index in the network: the bonds of the bra, of the
        # operator and of the ket, and the operator's output (shared with the
        # bra) and input (shared with the ket) qubit indices.
        bra_bond, operator_bond, ket_bond, output_qubit, input_qubit = range(5)

        def mode_label(index_kind: int, position: int) -> int:
            """The integer label of the index of ``index_kind`` at ``position``."""
            return index_kind * (n_sites + 1) + position

        operands = []
        for site in range(n_sites):
            ket_site = state_sites[site]
            operator_site = operator_sites[site]
            left_bond, _, right_bond = operator_site.shape
            operands += [
                ket_site.conj(),
                [
                    mode_label(bra_bond, site),
                    mode_label(output_qubit, site),
                    mode_label(bra_bond, site + 1),
                ],
                operator_site.reshape(left_bond, 2, 2, right_bond),
                [
                    mode_label(operator_bond, site),
                    mode_label(output_qubit, site),
                    mode_label(input_qubit, site),
                    mode_label(operator_bond, site + 1),
                ],
                ket_site,
                [
                    mode_label(ket_bond, site),
                    mode_label(input_qubit, site),
                    mode_label(ket_bond, site + 1),
                ],
            ]
        # The open boundary bonds are size 1: list them as output modes and
        # read the single entry.
        bond_kinds = (bra_bond, operator_bond, ket_bond)
        boundary = [mode_label(bond_kind, 0) for bond_kind in bond_kinds] + [
            mode_label(bond_kind, n_sites) for bond_kind in bond_kinds
        ]
        options = self._linalg.options
        value = self._cuquantum.contract(*operands, boundary, options=options)
        return complex(value.reshape(-1)[0])
