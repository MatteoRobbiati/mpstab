"""
Tensor-network engine backed by quimb.

States are quimb ``MatrixProductState`` objects and operators quimb
``MatrixProductOperator`` objects. On the numpy backend the engine only
translates between quimb's tensors and the plain ``(left, phys, right)`` site
arrays the shared kernels of :class:`~mpstab.engines.TensorNetworkEngine` work
on; on the jax and torch backends it runs quimb's own contractions, so that
autodiff can follow every operation.

quimb stores the tensors of a chain with their indices in the order
``(left, right, phys)``, and drops the missing bond at the two ends of the
chain (a first site is ``(right, phys)``, a last one ``(left, phys)``). The
helpers below convert between that layout and the kernels' layout, where
every site has both bonds (size 1 at the ends) and the physical index sits in
the middle.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np
from qibo.gates.abstract import ParametrizedGate
from quimb.tensor import (
    DMRG2,
    CircuitMPS,
    MatrixProductOperator,
    MatrixProductState,
    MPO_identity,
    MPO_product_operator,
    bonds,
)

from mpstab.engines.tensor_networks._core import kernels
from mpstab.engines.tensor_networks.abstract import TensorNetworkEngine
from mpstab.gates import PHASE_GATES
from mpstab.pauli import PAULI_MATRICES

# jax and torch are optional quimb backends.
try:
    import jax.numpy as jnp

    from mpstab.engines.tensor_networks import _jax_linalg
except ImportError:
    jnp = None
try:
    import torch
except ImportError:
    torch = None

#: qibo gate names mapped to their quimb equivalents.
GATE_MAP = {
    "h": "H",
    "x": "X",
    "y": "Y",
    "z": "Z",
    "s": "S",
    "t": "T",
    "rx": "RX",
    "ry": "RY",
    "rz": "RZ",
    "rxx": "RXX",
    "ryy": "RYY",
    "rzz": "RZZ",
    "u3": "U3",
    "cx": "CX",
    "cnot": "CNOT",
    "cy": "CY",
    "cz": "CZ",
    "iswap": "ISWAP",
    "swap": "SWAP",
    "ccx": "CCX",
    "ccy": "CCY",
    "ccz": "CCZ",
    "toffoli": "TOFFOLI",
    "cswap": "CSWAP",
    "fredkin": "FREDKIN",
    "fsim": "fsim",
    "measure": "measure",
}

#: Relative cutoff for compressions meant to be exact up to roundoff.
_EXACT_CUTOFF = 1e-14

#: Pauli strings stacked into one block-diagonal MPO before compressing it.
_PAULI_SUM_CHUNK = 64

#: Attribute marking an MPO built by :meth:`QuimbEngine.pauli_mpo` with the
#: Pauli string it represents. quimb's ``copy`` drops it, so any arithmetic on
#: the MPO (``2 * mpo``, a conjugation) falls back to a generic contraction.
_PAULI_ATTR = "_mpstab_pauli"

#: Attribute caching an MPS's gauge:
#: ``(center, tensor_ids, site_arrays, site_indices)``.
_GAUGE_ATTR = "_mpstab_gauge"


def _pauli_product_mpo(pauli_string: str):
    """
    The bond-dimension-1 MPO of a Pauli string: a tensor product of one 2x2
    Pauli matrix per site, with no entanglement between sites.

    Args:
        pauli_string: one letter among ``I``, ``X``, ``Y``, ``Z`` per qubit
            (lower case accepted).

    Returns:
        A quimb ``MatrixProductOperator``.
    """
    return MPO_product_operator(
        [PAULI_MATRICES[label.upper()] for label in pauli_string]
    )


class _CanonicalMPS:
    """
    A quimb ``MatrixProductState`` seen as a list of ``(left, phys, right)``
    arrays in mixed canonical form, for :mod:`._core.kernels`.

    This is the site view :meth:`QuimbEngine.state_sites` returns. It
    supports ``len``, item access and item assignment over the sites, an
    integer ``center`` attribute (the orthogonality center) and ``commit()``,
    which writes the changes back into the MPS.

    The orthogonality center is cached on the MPS itself together with the
    exact array object held by each site, and trusted only while the MPS holds
    exactly those arrays and no other tensor. The cached arrays are read-only,
    so anything else that changes the MPS has to replace them, and the next
    view then re-canonicalizes from scratch. ``deepcopy`` keeps the cached
    gauge pointing at the copy's arrays, but numpy hands those copies back
    writable, so a writable array also invalidates the cache: a deep copy is
    re-canonicalized once, whether or not anything wrote into it.

    Arrays are loaded lazily, and only the ones a kernel changed are written
    back, so the cost of an operation scales with the sites it touches.

    Attributes:
        mps: the wrapped quimb MPS.
        n_sites: number of sites (qubits) of the chain.
        center: the orthogonality center.
        tensor_ids: quimb's id of each site's tensor, in chain order.
        site_indices: each site's quimb index names, in quimb's
            ``(left, right, phys)`` order.
        stored_arrays: each site's array as quimb holds it, or ``None`` for a
            site assigned since the last commit (a "dirty" site).
        loaded_arrays: ``{site: array}`` of the sites already converted to the
            kernels' ``(left, phys, right)`` layout.
    """

    def __init__(self, mps: MatrixProductState):
        """
        Wrap ``mps``, reusing its cached gauge when still valid, or
        canonicalizing it otherwise.

        Args:
            mps: the quimb MPS to view (canonicalized in place if needed).
        """
        self.mps = mps
        self.n_sites = mps.L
        tensor_map = mps.tensor_map
        gauge = getattr(mps, _GAUGE_ATTR, None)
        if gauge is not None:
            center, tensor_ids, cached_arrays, site_indices = gauge
            # Exactly n_sites tensors: an extra one (``gate_(..., contract=False)``)
            # changes the state while leaving the site arrays untouched. And
            # still read-only: a deep copy's arrays are writable, so they may
            # have been written into.
            if len(tensor_ids) == self.n_sites == len(tensor_map) and all(
                tensor_id in tensor_map
                and tensor_map[tensor_id].data is cached_array
                and not cached_array.flags.writeable
                for tensor_id, cached_array in zip(tensor_ids, cached_arrays)
            ):
                self.center = center
                self.tensor_ids = tensor_ids
                self.site_indices = site_indices
                self.stored_arrays = list(cached_arrays)
                self.loaded_arrays = {}
                return
        self._standardize()

    def _standardize(self):
        """
        Put every tensor in quimb's ``(left, right, phys)`` order and
        canonicalize the chain with its center at site 0.

        A fixed index order lets :meth:`__getitem__` and :meth:`commit`
        convert with plain transposes; the canonicalization is a gauge change
        that leaves the state itself untouched.
        """
        mps, n_sites = self.mps, self.n_sites
        self.tensor_ids, self.site_indices = [], []
        for site in range(n_sites):
            (tensor_id,) = mps._get_tids_from_tags(mps.site_tag(site), which="any")
            bond_indices = []
            if site > 0:
                bond_indices.append(mps.bond(site - 1, site))
            if site < n_sites - 1:
                bond_indices.append(mps.bond(site, site + 1))
            site_indices = (*bond_indices, mps.site_ind(site))
            mps.tensor_map[tensor_id].transpose_(*site_indices)
            self.tensor_ids.append(tensor_id)
            self.site_indices.append(site_indices)
        self.stored_arrays = [
            mps.tensor_map[tensor_id].data for tensor_id in self.tensor_ids
        ]
        self.loaded_arrays = {}
        self.center = kernels.move_center(self, n_sites - 1, 0)

    def __len__(self) -> int:
        """The number of sites."""
        return self.n_sites

    def __getitem__(self, site: int) -> np.ndarray:
        """
        The array of ``site`` in the kernels' ``(left, phys, right)`` layout.

        quimb's array is converted on first access (adding the size-1 bonds
        missing at the chain ends) and kept for later accesses.
        """
        if site not in self.loaded_arrays:
            site_array = np.asarray(self.stored_arrays[site])
            if self.n_sites == 1:
                site_array = site_array[None, :, None]  # (p,) -> (1, p, 1)
            elif site == 0:
                site_array = site_array.T[None]  # (r, p) -> (1, p, r)
            elif site == self.n_sites - 1:
                site_array = site_array[:, :, None]  # (l, p) -> (l, p, 1)
            else:
                site_array = site_array.transpose(0, 2, 1)  # (l, r, p) -> (l, p, r)
            self.loaded_arrays[site] = site_array
        return self.loaded_arrays[site]

    def __setitem__(self, site: int, array: np.ndarray):
        """
        Replace the array of ``site`` (``(left, phys, right)`` layout); it
        reaches the MPS only on :meth:`commit`.
        """
        self.loaded_arrays[site] = array
        self.stored_arrays[site] = None  # dirty: write back on commit

    def commit(self):
        """
        Write the changed arrays back to the MPS and cache the gauge.

        Each assigned site is converted back to quimb's layout and stored in
        its tensor. All site arrays are then made read-only and recorded on
        the MPS with the current center, so the next view can trust the
        canonical form without recomputing it.
        """
        tensor_map, n_sites = self.mps.tensor_map, self.n_sites
        for site, array in self.loaded_arrays.items():
            if self.stored_arrays[site] is not None:
                continue  # loaded but not changed
            if n_sites == 1:
                quimb_array = array[0, :, 0]  # (1, p, 1) -> (p,)
            elif site == 0:
                quimb_array = array[0].T  # (1, p, r) -> (r, p)
            elif site == n_sites - 1:
                quimb_array = array[:, :, 0]  # (l, p, 1) -> (l, p)
            else:
                quimb_array = array.transpose(0, 2, 1)  # (l, p, r) -> (l, r, p)
            tensor = tensor_map[self.tensor_ids[site]]
            tensor.modify(data=quimb_array, inds=self.site_indices[site])
            self.stored_arrays[site] = tensor.data
        # Read-only, so an in-place write raises instead of silently
        # invalidating the cached gauge, here or on a ``copy_state`` copy
        # sharing these arrays.
        for stored_array in self.stored_arrays:
            stored_array.flags.writeable = False
        setattr(
            self.mps,
            _GAUGE_ATTR,
            (
                self.center,
                self.tensor_ids,
                tuple(self.stored_arrays),
                self.site_indices,
            ),
        )


def _mpo_to_sites(mpo: MatrixProductOperator) -> list[np.ndarray]:
    """
    The MPO's site tensors as ``(left, 4, right)`` complex arrays, the middle
    index being ``2 * out + in`` (quimb's upper index is the output).

    Merging the two physical indices into one makes an operator look like an
    MPS with physical dimension 4, so the same kernels can canonicalize and
    truncate it.

    Args:
        mpo: a quimb MPO.

    Returns:
        One array per site, with size-1 bonds at the chain ends.
    """
    n_sites = mpo.L
    operator_sites = []
    for site in range(n_sites):
        index_order = [mpo.upper_ind(site), mpo.lower_ind(site)]
        if site > 0:
            index_order.insert(0, mpo.bond(site - 1, site))
        if site < n_sites - 1:
            index_order.append(mpo.bond(site, site + 1))
        site_array = np.asarray(mpo[site].transpose(*index_order).data, dtype=complex)
        if site == 0:
            site_array = site_array[None]  # add the missing left bond
        if site == n_sites - 1:
            site_array = site_array[..., None]  # add the missing right bond
        left_bond, right_bond = site_array.shape[0], site_array.shape[-1]
        operator_sites.append(site_array.reshape(left_bond, 4, right_bond))
    return operator_sites


def _sites_to_mpo(sites: list[np.ndarray], like: MatrixProductOperator):
    """
    Inverse of :func:`_mpo_to_sites`: a quimb MPO from ``(left, 4, right)``
    site arrays.

    Args:
        sites: one ``(left, 4, right)`` array per site, middle index
            ``2 * out + in``.
        like: the MPO whose index names and tags the result copies.

    Returns:
        A quimb ``MatrixProductOperator``.
    """
    n_sites = len(sites)
    quimb_arrays = []
    # Index letters: l/r left/right bond, k upper (output), b lower (input).
    for site, site_array in enumerate(sites):
        split_array = site_array.reshape(
            site_array.shape[0], 2, 2, site_array.shape[-1]
        )  # (l, k, b, r)
        if n_sites == 1:
            quimb_arrays.append(split_array[0, :, :, 0])
        elif site == 0:
            quimb_arrays.append(split_array[0].transpose(2, 0, 1))  # (r, k, b)
        elif site == n_sites - 1:
            quimb_arrays.append(split_array[..., 0])  # (l, k, b)
        else:
            quimb_arrays.append(split_array.transpose(0, 3, 1, 2))  # (l, r, k, b)
    return MatrixProductOperator(
        quimb_arrays,
        shape="lrud",
        upper_ind_id=like.upper_ind_id,
        lower_ind_id=like.lower_ind_id,
        site_tag_id=like.site_tag_id,
        tags=[tag for tag in like.tags if tag not in set(like.site_tags)],
    )


def _qibo_circuit_to_quimb(nqubits: int, qibo_circuit, **circuit_kwargs) -> CircuitMPS:
    """
    Convert a qibo circuit into a quimb ``CircuitMPS``, applying its gates one
    by one. Measurement gates are skipped.

    Args:
        nqubits: circuit width.
        qibo_circuit: the qibo circuit to convert.
        circuit_kwargs: forwarded to the ``CircuitMPS`` constructor, e.g.
            ``max_bond`` and ``to_backend``.

    Returns:
        The quimb circuit; its ``psi`` attribute is the final MPS.

    Raises:
        ValueError: on a gate with no quimb equivalent in :data:`GATE_MAP`.
    """
    circuit = CircuitMPS(nqubits, **circuit_kwargs)

    for gate in qibo_circuit.queue:
        name = getattr(gate, "name", None)
        quimb_name = GATE_MAP.get(name)
        if quimb_name == "measure" or name in PHASE_GATES:
            continue
        if quimb_name is None:
            raise ValueError(f"Gate {name} is not supported by the quimb engine.")

        parameters = getattr(gate, "parameters", ())
        qubits = getattr(gate, "qubits", ())
        # Trainable parametrized gates are marked so autodiff backends can
        # differentiate through their parameters.
        parametrized = isinstance(gate, ParametrizedGate) and getattr(
            gate, "trainable", True
        )
        if parametrized:
            circuit.apply_gate(quimb_name, *parameters, *qubits, parametrized=True)
        else:
            circuit.apply_gate(quimb_name, *parameters, *qubits)

    return circuit


def _pauli_sum_mpo(paulis: list[str], coefficients) -> MatrixProductOperator:
    """
    ``sum_t c_t P_t`` as an MPO: block-diagonal site tensors, one block per
    string, compressed once to its exact rank.

    Each Pauli string is a bond-1 MPO; stacking ``T`` of them along a new bond
    index gives a bond-``T`` MPO that is their sum, with the coefficients
    folded into the first site. The first site is a row (one entry per term),
    the last a column, the middle ones diagonal in the term index.

    Args:
        paulis: Pauli strings of equal length.
        coefficients: one coefficient per string.

    Returns:
        A quimb ``MatrixProductOperator``, compressed with :data:`_EXACT_CUTOFF`.
    """
    nqubits = len(paulis[0])
    coefficients = np.asarray(coefficients, dtype=complex)
    # site_stacks[site][term] is the 2x2 Pauli matrix of that term on that site.
    site_stacks = [
        np.stack([PAULI_MATRICES[pauli[site]] for pauli in paulis])
        for site in range(nqubits)
    ]
    site_stacks[0] = site_stacks[0] * coefficients[:, None, None]  # (term, up, down)
    if nqubits == 1:
        return MatrixProductOperator([site_stacks[0].sum(axis=0)])
    quimb_arrays = [site_stacks[0]]
    for site_stack in site_stacks[1:-1]:
        block = np.zeros((len(paulis), *site_stack.shape), dtype=complex)
        block[np.arange(len(paulis)), np.arange(len(paulis))] = site_stack
        quimb_arrays.append(block)  # (left, right, up, down)
    quimb_arrays.append(site_stacks[-1])
    operator = MatrixProductOperator(quimb_arrays)
    operator.compress(cutoff=_EXACT_CUTOFF)
    return operator


def _array_module(backend: str):
    """
    The array module of a quimb backend.

    Args:
        backend: ``"numpy"``, ``"jax"`` or ``"torch"``.

    Returns:
        ``numpy``, ``jax.numpy`` or ``torch``.

    Raises:
        ValueError: on an unknown backend name.
        ImportError: if the backend's package is not installed.
    """
    if backend == "numpy":
        return np
    if backend not in ("jax", "torch"):
        raise ValueError(
            f"Unsupported quimb backend {backend!r}, expected 'numpy', 'jax' or 'torch'."
        )
    module = jnp if backend == "jax" else torch
    if module is None:
        raise ImportError(
            f"The {backend!r} quimb backend needs {backend}: "
            f'pip install "mpstab[{"pytorch" if backend == "torch" else "jax"}]"'
        )
    if backend == "jax":
        # jax's SVD derivative is nan on repeated zero singular values, which
        # an MPS evolved from a product state hits at its first compressions.
        _jax_linalg.install()
    return module


class QuimbEngine(TensorNetworkEngine):
    """
    MPS evolution and MPO expectation values via quimb.

    States are quimb ``MatrixProductState`` objects and operators quimb
    ``MatrixProductOperator`` objects, so the MPS also feeds quimb's DMRG.

    On the numpy backend the engine only supplies the representation hooks
    (:meth:`state_sites`, :meth:`operator_sites`, :meth:`operator_from_sites`)
    and every algorithm is the shared one of
    :class:`~mpstab.engines.TensorNetworkEngine`. The jax and torch backends,
    which may need to differentiate through the state, run quimb's own
    contractions and compressions instead.

    Attributes:
        backend: the quimb array backend, ``"numpy"``, ``"jax"`` or
            ``"torch"``.
        np: the array module of ``backend`` (``numpy``, ``jax.numpy`` or
            ``torch``).
        svd_cutoff: see :attr:`TensorNetworkEngine.svd_cutoff`.
    """

    def __init__(
        self,
        backend: str = "numpy",
        svd_cutoff: float | None = None,
    ):
        """
        Args:
            backend: array backend, ``"numpy"``, ``"jax"`` or ``"torch"``.
            svd_cutoff: singular-value cutoff when compressing the MPS after a
                rotation. ``None`` keeps quimb's default (``1e-10``, relative),
                and ``0.0`` truncates only through ``max_bond_dimension``. Many
                small-angle rotations leave Schmidt values below the default,
                so exact comparisons need ``0.0``.

        Raises:
            ValueError: on an unknown backend.
            ImportError: if the backend's package is not installed.
        """
        self.svd_cutoff = svd_cutoff
        self.np = _array_module(backend)
        self.backend = backend

    def __getstate__(self):
        """The engine's attributes for pickling, without the array module."""
        # The array module does not pickle, which sending the engine to another
        # process (noisy_expectation with n_workers) needs; the backend name
        # is enough to restore it.
        state = self.__dict__.copy()
        del state["np"]
        return state

    def __setstate__(self, state):
        """Restore a pickled engine, re-importing its array module."""
        self.__dict__.update(state)
        self.np = _array_module(self.backend)

    def _to_backend(self, mpo):
        """
        Move an MPO's arrays onto the engine's backend, when it needs it.

        quimb builds MPOs from numpy arrays; jax accepts them as they are, but
        torch needs its own tensors.

        Args:
            mpo: a quimb MPO, modified in place.

        Returns:
            The same MPO.
        """
        if self.backend == "torch":
            mpo.apply_to_arrays(self.np.as_tensor)
        return mpo

    def _pauli_exp(self, pauli_string: str, angle: float):
        """
        The backend MPO for ``exp(-i angle/2 P)``, from Euler's formula
        ``cos(angle/2) I - i sin(angle/2) P`` (valid because ``P^2 = I``).

        The sum of two bond-1 MPOs is a bond-2 MPO, built with the backend's
        ``cos`` and ``sin`` so autodiff can follow ``angle``.

        Args:
            pauli_string: the Pauli string ``P``.
            angle: the rotation angle (a backend scalar on jax and torch).

        Returns:
            A quimb MPO on the engine's backend.
        """
        identity = self._to_backend(MPO_identity(len(pauli_string), phys_dim=2))
        pauli = self._to_backend(_pauli_product_mpo(pauli_string))
        if self.backend == "torch":
            angle = self.np.as_tensor(angle)

        return (self.np.cos(angle / 2) * identity).add_MPO(
            -1j * self.np.sin(angle / 2) * pauli
        )

    @property
    def _uses_shared_kernels(self) -> bool:
        """
        Whether the shared site-array algorithms apply. They run on plain
        NumPy, so the jax and torch backends, which may need to differentiate
        through the state, keep quimb's own contractions.
        """
        return self.backend == "numpy"

    @property
    def has_site_view(self) -> bool:
        """Only on numpy: jax and torch run quimb's own, differentiable path."""
        return self._uses_shared_kernels

    @property
    def has_operator_sites(self) -> bool:
        """Only on numpy: jax and torch run quimb's own, differentiable path."""
        return self._uses_shared_kernels

    # -- representation --------------------------------------------------

    def build_circuit_mps(
        self,
        n: int,
        initial_state_circuit: Any,
        max_bond_dimension: int | None = None,
    ):
        """
        Build the MPS by running ``initial_state_circuit`` through quimb.

        Args:
            n: number of qubits.
            initial_state_circuit: the qibo circuit preparing the state.
            max_bond_dimension: truncation cap, or ``None`` for no cap.

        Returns:
            A quimb ``MatrixProductState`` on the engine's backend.
        """
        return _qibo_circuit_to_quimb(
            nqubits=n,
            qibo_circuit=initial_state_circuit,
            max_bond=max_bond_dimension,
            to_backend=self.np.asarray,
        ).psi

    def pauli_mpo(self, pauli_string: str | object):
        """
        Build the MPO for a Pauli string, tagged with the string itself so
        :meth:`pauli_string_of` can recognise it later.

        Args:
            pauli_string: one letter among ``I``, ``X``, ``Y``, ``Z`` per qubit.

        Returns:
            A bond-1 quimb ``MatrixProductOperator`` on the engine's backend.
        """
        mpo = _pauli_product_mpo(pauli_string)
        mpo.add_tag("MPO")
        setattr(mpo, _PAULI_ATTR, "".join(pauli_string).upper())
        return self._to_backend(mpo)

    def pauli_string_of(self, operator: MatrixProductOperator) -> str | None:
        """
        The string a :meth:`pauli_mpo` result stands for.

        Args:
            operator: a quimb MPO.

        Returns:
            The upper-case Pauli string, or ``None`` for any other MPO.
        """
        return getattr(operator, _PAULI_ATTR, None)

    def state_sites(self, state_circuit: MatrixProductState) -> _CanonicalMPS:
        """
        The MPS's site arrays in mixed canonical form, read lazily and written
        back on ``commit``. The orthogonality center is cached on the MPS, so
        consecutive operations do not re-canonicalize it; a state with no valid
        cache (fresh, or changed outside the engine) is canonicalized in place
        first, a gauge change that leaves the state itself untouched.

        Args:
            state_circuit: a quimb MPS.

        Returns:
            The site view of the MPS.

        Raises:
            NotImplementedError: on the jax and torch backends.
        """
        if not self._uses_shared_kernels:
            raise NotImplementedError(
                f"The site view is plain NumPy; the {self.backend!r} backend "
                "runs quimb's own contractions instead."
            )
        return _CanonicalMPS(state_circuit)

    def operator_sites(self, operator: MatrixProductOperator) -> list:
        """
        The MPO as ``(left, 4, right)`` arrays, middle index ``2 * out + in``.

        Args:
            operator: a quimb MPO.

        Returns:
            One complex numpy array per site.
        """
        return _mpo_to_sites(operator)

    def operator_from_sites(self, sites: list, like: MatrixProductOperator):
        """
        A quimb MPO from ``(left, 4, right)`` site arrays.

        Args:
            sites: one array per site, middle index ``2 * out + in``.
            like: the MPO whose index names and tags the result copies.

        Returns:
            A quimb ``MatrixProductOperator``.
        """
        return _sites_to_mpo(sites, like)

    def state_from_sites(self, sites: list, center: int = 0) -> MatrixProductState:
        """
        A quimb MPS from ``(left, phys, right)`` site arrays, two sites or more.

        Args:
            sites: one array per site.
            center: orthogonality center of ``sites``. It is not carried over:
                the next site view re-canonicalizes.

        Returns:
            A quimb ``MatrixProductState``.

        Raises:
            ValueError: on fewer than two sites.
        """
        n_sites = len(sites)
        if n_sites < 2:
            raise ValueError("A quimb MPS from site arrays needs two sites or more.")
        # quimb's "lrp" layout drops the size-1 bonds at the chain ends.
        quimb_arrays = [sites[0][0].T]  # (1, p, r) -> (r, p)
        quimb_arrays += [
            site_array.transpose(0, 2, 1) for site_array in sites[1 : n_sites - 1]
        ]  # (l, p, r) -> (l, r, p)
        quimb_arrays.append(sites[-1][:, :, 0])  # (l, p, 1) -> (l, p)
        return MatrixProductState(quimb_arrays, shape="lrp")

    def copy_state(self, state_circuit: MatrixProductState):
        """
        An independent copy of the state.

        On the numpy backend the copy has its own tensors but shares their
        arrays: the shared kernels, like quimb's own operations, replace a
        tensor's array rather than write into it, so neither state can change
        the other. The cached canonical form is carried over, so the copy
        needs no re-canonicalization. Other backends get a deep copy.

        Args:
            state_circuit: a quimb MPS.

        Returns:
            A new quimb MPS.
        """
        if not self._uses_shared_kernels:
            return copy.deepcopy(state_circuit)
        state_copy = state_circuit.copy()
        gauge = getattr(state_circuit, _GAUGE_ATTR, None)
        if gauge is not None:
            setattr(state_copy, _GAUGE_ATTR, gauge)
        return state_copy

    # -- quimb's own path on the autodiff backends -------------------------

    def expval(
        self, state_circuit: MatrixProductState, operator: MatrixProductOperator
    ):
        """
        Expectation value of ``operator`` on ``state_circuit``, normalised.

        On the numpy backend this is the shared algorithm. Otherwise the whole
        ``<psi|O|psi>`` network is contracted by quimb: the operator MPO has
        upper (output) index ``k{i}`` and lower (input) index ``b{i}``, so the
        ket is reindexed ``k -> b`` while the conjugated bra keeps ``k{i}`` to
        meet the output. Reindexing the bra instead would evaluate
        ``<psi|O^T|psi>``, which differs for any operator with an odd number
        of Y's.

        Args:
            state_circuit: a quimb MPS.
            operator: a quimb MPO on as many sites.

        Returns:
            The real expectation value: a float on numpy, a backend scalar
            otherwise.
        """
        if self._uses_shared_kernels:
            return super().expval(state_circuit, operator)
        norm = self.squared_norm(state_circuit).real
        ket = state_circuit.reindex(
            {f"k{site}": f"b{site}" for site in range(state_circuit.L)}
        )
        bra = state_circuit.H
        return (bra & operator & ket).contract(
            backend=self.backend, optimize="greedy"
        ).real / norm

    def pauli_expvals(self, state_circuit: MatrixProductState, paulis):
        """
        Normalised expectation values of many Pauli strings on one state.

        Args:
            state_circuit: a quimb MPS.
            paulis: iterable of Pauli strings.

        Returns:
            A real array on the numpy backend, a list of backend scalars
            otherwise, so jax and torch values stay traced for autodiff.
        """
        if self._uses_shared_kernels:
            return super().pauli_expvals(state_circuit, paulis)
        return [self.expval(state_circuit, self.pauli_mpo(pauli)) for pauli in paulis]

    def pauli_transitions(
        self,
        bra_state: MatrixProductState,
        ket_state: MatrixProductState,
        paulis,
        normalize: bool = True,
    ):
        """
        Transition amplitudes ``<bra|P|ket>`` of many Pauli strings.

        Args:
            bra_state: a quimb MPS for ``<bra|``.
            ket_state: a quimb MPS for ``|ket>``.
            paulis: iterable of Pauli strings.
            normalize: divide by the norms of both states.

        Returns:
            A complex array on the numpy backend, a list of backend scalars
            otherwise.
        """
        if self._uses_shared_kernels:
            return super().pauli_transitions(bra_state, ket_state, paulis, normalize)
        norm = (
            np.sqrt(
                bra_state.norm(squared=True).real * ket_state.norm(squared=True).real
            )
            if normalize
            else 1.0
        )
        # Same index convention as expval: the ket's physical index becomes
        # the operator's input index b{site}.
        ket = ket_state.reindex({f"k{site}": f"b{site}" for site in range(ket_state.L)})
        return [
            (bra_state.H & self.pauli_mpo(pauli) & ket).contract(
                backend=self.backend, optimize="greedy"
            )
            / norm
            for pauli in paulis
        ]

    def apply_pauli_sum(
        self,
        state_circuit: MatrixProductState,
        paulis,
        coefficients,
        max_bond_dimension: int | None,
    ) -> MatrixProductState:
        """
        A new state ``sum_t c_t P_t |state>``.

        The terms are stacked into block-diagonal MPOs of
        :data:`_PAULI_SUM_CHUNK` terms each, compressed exactly and summed (a
        sum of local strings keeps a small bond), and the result is applied to
        the state and compressed to ``max_bond_dimension``. Chunking bounds
        the bond dimension of each uncompressed block.

        Args:
            state_circuit: a quimb MPS (left untouched).
            paulis: iterable of Pauli strings ``P_t``.
            coefficients: iterable of the matching coefficients ``c_t``.
            max_bond_dimension: bond cap of the result, or ``None``.

        Returns:
            A new quimb MPS.
        """
        paulis, coefficients = list(paulis), list(coefficients)
        operator = None
        for start in range(0, len(paulis), _PAULI_SUM_CHUNK):
            chunk = slice(start, start + _PAULI_SUM_CHUNK)
            block = _pauli_sum_mpo(paulis[chunk], coefficients[chunk])
            if operator is None:
                operator = block
            else:
                operator = operator.add_MPO(block)
                operator.compress(cutoff=_EXACT_CUTOFF)
        operator = self._to_backend(operator)
        options = {} if self.svd_cutoff is None else {"cutoff": self.svd_cutoff}
        return operator.apply(
            state_circuit, compress=True, max_bond=max_bond_dimension, **options
        )

    def squared_norm(self, state_circuit: MatrixProductState):
        """
        ``<psi|psi>`` of a quimb MPS.

        Args:
            state_circuit: a quimb MPS.

        Returns:
            A float read off the canonical center on the numpy backend,
            quimb's backend scalar otherwise so it stays differentiable.
        """
        if self._uses_shared_kernels:
            return super().squared_norm(state_circuit)
        return state_circuit.norm(squared=True)

    def pauli_rot(
        self,
        state_circuit: MatrixProductState,
        generator: str,
        angle: float,
        max_bond_dimension: int,
    ):
        """
        Apply ``exp(-i angle/2 generator)`` to the state in place, then
        compress: the shared windowed kernel on the numpy backend, quimb's
        ``gate_with_mpo`` (which recompresses the whole chain, with the same
        truncation rule) otherwise.

        Args:
            state_circuit: a quimb MPS, modified in place.
            generator: the Pauli string generating the rotation.
            angle: the rotation angle.
            max_bond_dimension: bond cap after compression.
        """
        if self._uses_shared_kernels:
            return super().pauli_rot(
                state_circuit, generator, angle, max_bond_dimension
            )
        self.apply_rotation(
            state_circuit, self._pauli_exp(generator, angle), max_bond_dimension
        )

    def rotation_operator(self, generator: str, angle: float):
        """
        ``exp(-i angle/2 generator)`` in a form :meth:`apply_rotation` accepts.

        Args:
            generator: the Pauli string generating the rotation.
            angle: the rotation angle.

        Returns:
            A ``(generator, angle)`` tuple on the numpy backend, the backend
            MPO otherwise.
        """
        if self._uses_shared_kernels:
            return generator.upper(), float(angle)
        return self._pauli_exp(generator, angle)

    def apply_rotation(
        self,
        state_circuit: MatrixProductState,
        rotation,
        max_bond_dimension: int | None,
    ):
        """
        Apply a :meth:`rotation_operator` result to the state in place.

        Args:
            state_circuit: a quimb MPS, modified in place.
            rotation: a ``(generator, angle)`` tuple or a backend MPO.
            max_bond_dimension: bond cap after compression, or ``None``.
        """
        if isinstance(rotation, tuple):
            generator, angle = rotation
            return self.pauli_rot(state_circuit, generator, angle, max_bond_dimension)
        options = {} if self.svd_cutoff is None else {"cutoff": self.svd_cutoff}
        state_circuit.gate_with_mpo(
            rotation, inplace=True, max_bond=max_bond_dimension, **options
        )

    def conjugate_operator(
        self,
        operator: MatrixProductOperator,
        generator: str,
        angle: float,
        max_bond_dimension: int,
    ):
        """
        ``R^dag . operator . R`` for ``R = exp(-i angle/2 generator)``: the
        shared windowed kernel on the numpy backend, two quimb MPO-MPO
        products otherwise (``R(angle)^dag == R(-angle)``). Only the second is
        capped at ``max_bond_dimension``: the intermediate ``R^dag . operator``
        can have twice the rank of the result (e.g. a generator commuting with
        the operator, when the result is the operator itself), so capping it
        would truncate an operator that fits.

        Args:
            operator: a quimb MPO.
            generator: the Pauli string generating the rotation.
            angle: the rotation angle.
            max_bond_dimension: bond cap of the conjugated operator.

        Returns:
            The conjugated quimb MPO.
        """
        if self._uses_shared_kernels:
            return super().conjugate_operator(
                operator, generator, angle, max_bond_dimension
            )
        rotation = self._pauli_exp(generator, angle)
        rotation_dag = self._pauli_exp(generator, -angle)

        # The intermediate is compressed only up to roundoff (bond at most
        # twice the operator's), the conjugated operator to the cap.
        operator = rotation_dag.apply(operator, compress=True)
        return operator.apply(rotation, compress=True, max_bond=max_bond_dimension)

    # conjugate_operator_many is the base one: the shared kernel on numpy and,
    # since has_operator_sites is False on jax and torch, one quimb
    # conjugate_operator per rotation there.

    # -- everything else -----------------------------------------------------

    def bond_dimension(self, state_circuit: MatrixProductState) -> int:
        """
        The largest bond dimension of the MPS.

        Args:
            state_circuit: a quimb MPS.

        Returns:
            Its largest bond.
        """
        return state_circuit.max_bond()

    def operator_site_arrays(self, operator: MatrixProductOperator) -> list:
        """
        The MPO's site tensors as numpy arrays ordered ``(left, right, k, b)``,
        ``k`` the upper (output) and ``b`` the lower (input) index, boundary
        bonds as singleton axes.

        Args:
            operator: a quimb MPO.

        Returns:
            One complex numpy array per site.
        """
        site_arrays = []
        for site in range(operator.L):
            tensor = operator[site]
            left_bond_indices = (
                list(bonds(operator[site - 1], tensor)) if site > 0 else []
            )
            right_bond_indices = (
                list(bonds(tensor, operator[site + 1])) if site < operator.L - 1 else []
            )
            index_order = (
                left_bond_indices
                + right_bond_indices
                + [operator.upper_ind(site), operator.lower_ind(site)]
            )
            site_array = np.asarray(tensor.transpose(*index_order).data, dtype=complex)
            if not left_bond_indices:
                site_array = site_array[None, ...]
            if not right_bond_indices:
                site_array = site_array[:, None, ...]
            site_arrays.append(site_array)
        return site_arrays

    def pauli_sum_mpo(self, terms: dict) -> MatrixProductOperator:
        """
        The MPO of ``sum_P c_P P``, summed with quimb's MPO addition.

        Args:
            terms: ``{pauli_string: c_P}`` map.

        Returns:
            A quimb ``MatrixProductOperator``.

        Raises:
            ValueError: if ``terms`` is empty.
        """
        if not terms:
            raise ValueError("Cannot build the MPO of an empty Pauli sum.")
        term_mpos = [
            coefficient * self.pauli_mpo(pauli) for pauli, coefficient in terms.items()
        ]
        total = term_mpos[0]
        for term_mpo in term_mpos[1:]:
            total = total + term_mpo
        return total

    def minimize_energy(
        self,
        operator: MatrixProductOperator,
        initial_state: MatrixProductState,
        bond_dims: list,
        cutoff: float,
        tol: float,
        max_sweeps: int,
        verbosity: int,
    ) -> dict:
        """
        Two-site DMRG with quimb's ``DMRG2``, on a copy of ``initial_state``.

        Args:
            operator: the Hamiltonian MPO.
            initial_state: the starting MPS (left untouched).
            bond_dims: bond dimension of each sweep.
            cutoff: singular-value cutoff of the sweeps.
            tol: energy tolerance that declares convergence.
            max_sweeps: maximum number of sweeps.
            verbosity: quimb's verbosity level.

        Returns:
            A dict with the optimized ``state``, its ``energy``, whether it
            ``converged`` and the per-sweep ``energy_history``.
        """
        dmrg = DMRG2(
            operator,
            bond_dims=bond_dims,
            cutoffs=cutoff,
            p0=copy.deepcopy(initial_state),
        )
        converged = dmrg.solve(tol=tol, max_sweeps=max_sweeps, verbosity=verbosity)
        return {
            "state": dmrg.state,
            "energy": float(np.real(dmrg.energy)),
            "converged": converged,
            "energy_history": [
                float(np.real(sweep_energy))
                for sweep_energy in getattr(dmrg, "energies", None) or []
            ],
        }

    def circuit_truncation_fidelity(
        self, nqubits: int, circuit, max_bond_dimension: int | None
    ) -> float:
        """
        quimb's ``CircuitMPS.fidelity_estimate`` after running ``circuit``
        gate by gate as a plain MPS: the product of the fidelities kept at
        each truncation.

        Args:
            nqubits: circuit width.
            circuit: the qibo circuit.
            max_bond_dimension: bond cap of the plain MPS, or ``None``.

        Returns:
            The estimated fidelity with the exact state.
        """
        return _qibo_circuit_to_quimb(
            nqubits=nqubits, qibo_circuit=circuit, max_bond=max_bond_dimension
        ).fidelity_estimate()
