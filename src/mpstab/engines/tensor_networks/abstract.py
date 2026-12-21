"""
The interface a tensor-network engine must implement.

A tensor-network engine stores the quantum state as a matrix product state
(MPS) and observables as matrix product operators (MPO). This module defines
:class:`TensorNetworkEngine`, the abstract base class every such engine derives
from. It separates *how* an engine stores its objects (engine-specific) from
*what* is computed with them (shared): an engine that can present its states
and operators as plain site arrays inherits every algorithm implemented here.
"""

from __future__ import annotations

import copy
import multiprocessing
from abc import ABC, abstractmethod
from typing import Any, Iterable

import numpy as np

from mpstab.engines.tensor_networks._core import kernels, replay, sampling
from mpstab.engines.tensor_networks._core.gauge import HadamardFreeGauge
from mpstab.engines.tensor_networks._core.linalg import (
    DEFAULT_SVD_CUTOFF,
    NUMPY,
    Linalg,
)
from mpstab.engines.tensor_networks._core.sites import CanonicalMPO

#: What each method takes and returns is engine-specific: an engine may
#: represent states and operators however it likes, as long as the objects it
#: hands back are the ones it is later given. Nothing outside the engine looks
#: inside them: whatever mpstab needs from a state or an operator goes through a
#: method here, and operators leave the engine only as plain arrays
#: (:meth:`TensorNetworkEngine.operator_site_arrays`).


class TensorNetworkEngine(ABC):
    """
    MPS state evolution and MPO expectation values.

    The engine splits into two layers.

    **Representation** (engine-specific). How states and operators are stored,
    and how they are seen as site arrays:

    - :meth:`build_circuit_mps` and :meth:`pauli_mpo` (abstract);
    - :meth:`state_sites`: a state as ``(left, phys, right)`` site arrays in
      mixed canonical form, read and written in place;
    - :meth:`operator_sites` and :meth:`operator_from_sites`: an operator as
      ``(left, 4, right)`` site arrays and back;
    - :attr:`linalg`: the array module and factorizations those arrays live
      on, NumPy by default.

    Here ``left`` and ``right`` are the bond dimensions linking a site to its
    neighbours (1 at the two ends of the chain), ``phys`` is the physical
    dimension of a qubit (2), and the ``4`` of an operator site is its output
    and input qubit indices flattened together as ``2 * out + in``.

    **Algorithms** (shared, concrete). Expectation values, rotations, norms,
    transition amplitudes and operator conjugation are implemented once here,
    by the windowed kernels of :mod:`._core.kernels`, on top of that site view.
    An engine that provides the representation hooks gets all of them, with
    the same truncation rule (:attr:`svd_cutoff`); it may still override any of
    them, e.g. to keep a differentiable code path, as
    :class:`~mpstab.engines.QuimbEngine` does on jax and torch, or to run its
    own algorithm, as :class:`~mpstab.engines.NativeTensorNetworkEngine` does.

    Optional features raise ``NotImplementedError`` only when used:

    - :meth:`pauli_sum_mpo` and :meth:`minimize_energy`: DMRG;
    - :meth:`circuit_truncation_fidelity`: the pure-tensor-network baseline of
      :attr:`~mpstab.evolutors.hsmpo.HSMPO.truncation_fidelity_pure_tn`.
    """

    #: Singular-value cutoff (``"rsum2"`` mode, relative) when compressing after
    #: a rotation or a conjugation. ``None`` keeps quimb's default
    #: (:data:`~._core.linalg.base.DEFAULT_SVD_CUTOFF`), and ``0.0`` truncates only
    #: through ``max_bond_dimension``.
    svd_cutoff: float | None = None

    #: How worker processes are started when the engine is sent to them
    #: (``noisy_expectation`` with ``n_workers``): a ``multiprocessing`` start
    #: method, or ``None`` for the platform default. An engine holding a GPU
    #: context, which a forked child cannot use, asks for ``"spawn"``.
    process_start_method: str | None = None

    def _overrides(self, method: str) -> bool:
        """
        Whether the engine's class overrides a method of this base class.

        The capability flags (:attr:`has_site_view`, ...) are derived from this:
        an engine advertises a feature simply by implementing its hook.

        Args:
            method: name of a method defined on :class:`TensorNetworkEngine`.

        Returns:
            ``True`` if ``type(self)`` defines its own version of ``method``.
        """
        return getattr(type(self), method) is not getattr(TensorNetworkEngine, method)

    @property
    def has_site_view(self) -> bool:
        """
        Whether the shared algorithms can run on this engine's states, through
        :meth:`state_sites`. When ``False``, :meth:`pauli_expvals` falls back
        to one :meth:`expval` per string and :meth:`pauli_transitions` is
        unavailable.

        The default is whether the engine implements :meth:`state_sites`; an
        engine whose site view depends on its configuration, such as
        :class:`~mpstab.engines.QuimbEngine` on an autodiff backend, says so
        explicitly.
        """
        return self._overrides("state_sites")

    @property
    def has_operator_sites(self) -> bool:
        """
        Whether operators go in and out of the engine as site arrays, so
        :meth:`conjugate_operator_many` can run the shared kernel. When
        ``False``, it falls back to the engine's own :meth:`conjugate_operator`.

        The default is whether the engine implements :meth:`operator_from_sites`
        and :meth:`operator_sites` (or :meth:`operator_site_arrays`).
        """
        return self._overrides("operator_from_sites") and (
            self._overrides("operator_sites") or self._overrides("operator_site_arrays")
        )

    @property
    def has_pauli_sum(self) -> bool:
        """
        Whether the engine applies Pauli sums to a state
        (:meth:`apply_pauli_sum`), which the adjoint gradient needs. With a site
        view and :meth:`state_from_sites` as well, the gradient runs fused on
        the shared kernels.
        """
        return self._overrides("apply_pauli_sum")

    def _unsupported(
        self,
        feature: str,
        supported_by: str = "QuimbEngine and CuTensorNetEngine do",
        hint: str = "",
    ):
        """
        The error an optional method raises on an engine without it, naming
        the engines that do have it.

        Args:
            feature: human-readable name of the missing feature.
            supported_by: end of the sentence naming the engines that have it.
            hint: extra text appended to the message, e.g. a workaround.

        Returns:
            A ``NotImplementedError`` for the caller to raise.
        """
        return NotImplementedError(
            f"{type(self).__name__} does not implement {feature}; "
            f"{supported_by}.{hint}"
        )

    def worker_context(self):
        """
        The ``multiprocessing`` context to start the engine's worker processes
        in, from :attr:`process_start_method`. Every process pool that receives
        the engine (noisy expectations, gradients) starts in it.

        Returns:
            A ``multiprocessing`` context, or ``None`` for the platform default.
        """
        start_method = self.process_start_method
        return (
            None if start_method is None else multiprocessing.get_context(start_method)
        )

    # ------------------------------------------------------------------
    # Representation: what every engine defines for itself.
    # ------------------------------------------------------------------

    @abstractmethod
    def build_circuit_mps(
        self,
        n: int,
        initial_state_circuit: Any,
        max_bond_dimension: int | None = None,
    ):
        """
        Build an MPS on ``n`` qubits in the state a qibo circuit prepares.

        Args:
            n: number of qubits.
            initial_state_circuit: the qibo circuit preparing the state.
            max_bond_dimension: truncation cap, or ``None`` for no cap.

        Returns:
            The engine's state object, which every other state method accepts.
        """

    @abstractmethod
    def pauli_mpo(self, pauli_string: str | Any):
        """
        Build the MPO for a Pauli string.

        Args:
            pauli_string: one letter among ``I``, ``X``, ``Y``, ``Z`` per qubit,
                as a string or any iterable of letters.

        Returns:
            The engine's operator object, which every operator method accepts.
        """

    @property
    def linalg(self) -> Linalg:
        """
        The array module and factorizations of the engine's site arrays: the
        kernels run on whatever arrays :meth:`state_sites` hands them, with
        these routines. NumPy unless the engine keeps its arrays elsewhere.
        """
        return NUMPY

    @property
    def truncation_cutoff(self) -> float:
        """
        The relative singular-value cutoff the kernels truncate with:
        :attr:`svd_cutoff`, or the library default when that is ``None``.
        """
        cutoff = self.svd_cutoff
        return DEFAULT_SVD_CUTOFF if cutoff is None else cutoff

    def state_sites(self, state_circuit: Any):
        """
        The state as a mutable sequence of ``(left, phys, right)`` site arrays
        in mixed canonical form, the shared algorithms' view of it.

        Mixed canonical form means every site left of the orthogonality center
        is a left isometry and every site right of it a right isometry, so the
        whole state's norm and any local quantity can be read off the sites
        near the center alone.

        The returned view has an integer ``center`` attribute, the
        orthogonality center, which the algorithms update; ``len``, item access
        and item assignment over the sites; and a ``commit()`` method, called
        once an algorithm is done, which writes the changed sites back into
        the state (a no-op for an engine whose state is the view itself).
        Assigned arrays replace the old ones, which are never written into.

        Args:
            state_circuit: the engine's state object.

        Returns:
            The site view described above.

        Raises:
            NotImplementedError: if the engine has no site view.
        """
        raise self._unsupported("the canonical site view (state_sites)")

    def operator_sites(self, operator: Any) -> list:
        """
        The operator as ``(left, 4, right)`` site arrays on :attr:`linalg`, the
        middle index ``2 * out + in``, in any gauge.

        The default converts the ``(left, right, out, in)`` arrays of
        :meth:`operator_site_arrays`: it moves ``right`` to the end and merges
        ``out`` and ``in`` into the single middle index.

        Args:
            operator: the engine's operator object.

        Returns:
            One array per site, on the engine's array module.
        """
        operator_sites = []
        for site_array in self.operator_site_arrays(operator):
            left_bond, right_bond = site_array.shape[0], site_array.shape[1]
            operator_sites.append(
                self.linalg.asarray(site_array.transpose(0, 2, 3, 1)).reshape(
                    left_bond, 4, right_bond
                )
            )
        return operator_sites

    def operator_from_sites(self, sites: list, like: Any):
        """
        The engine's operator for ``(left, 4, right)`` site arrays, inverse of
        :meth:`operator_sites`.

        Args:
            sites: one ``(left, 4, right)`` array per site.
            like: the operator the sites came from, whose metadata (index
                names, tags) the result may copy.

        Returns:
            The engine's operator object.

        Raises:
            NotImplementedError: if the engine cannot import operators.
        """
        raise self._unsupported("operator import (operator_from_sites)")

    def state_from_sites(self, sites: list, center: int):
        """
        The engine's state for ``(left, phys, right)`` site arrays in mixed
        canonical form, inverse of :meth:`site_arrays`: what an algorithm that
        works on plain site arrays hands back to the engine.

        Args:
            sites: one ``(left, phys, right)`` array per site.
            center: the orthogonality center of ``sites``.

        Returns:
            The engine's state object.

        Raises:
            NotImplementedError: if the engine cannot import states.
        """
        raise self._unsupported("state import (state_from_sites)")

    def site_arrays(self, state_circuit: Any) -> tuple[list, int]:
        """
        A snapshot of the state's site view.

        The arrays are shared with the state, which the kernels never write
        into, so the list is a cheap checkpoint: later operations on the state
        replace its arrays and leave the snapshot as it was.

        Args:
            state_circuit: the engine's state object.

        Returns:
            The list of the state's ``(left, phys, right)`` arrays in mixed
            canonical form, and the orthogonality center.
        """
        view = self.state_sites(state_circuit)
        mps_sites = [view[site] for site in range(len(view))]
        center = view.center
        view.commit()
        return mps_sites, center

    def operator_site_arrays(self, operator: Any) -> list:
        """
        The operator's site tensors as numpy arrays ordered
        ``(left, right, out, in)``, boundary bonds as singleton axes.

        This is how an operator leaves the engine: the Pauli-basis expansion,
        the shadow estimator and the operator norms in
        :mod:`~mpstab.qpu.measurement.pauli_expansion` all work on these
        arrays, whatever engine folded the operator.

        Args:
            operator: the engine's operator object.

        Returns:
            One host (numpy) array per site.

        Raises:
            NotImplementedError: if the engine cannot export operators.
        """
        raise self._unsupported("operator export (operator_site_arrays)")

    def pauli_string_of(self, operator: Any) -> str | None:
        """
        The Pauli string an operator built by :meth:`pauli_mpo` stands for.

        A known string lets :meth:`expval` take the windowed path instead of a
        full contraction.

        Args:
            operator: the engine's operator object.

        Returns:
            The upper-case string, or ``None`` for any other operator (and
            always ``None`` by default).
        """
        return None

    def copy_state(self, state_circuit: Any):
        """
        An independent copy of a state: evolving either one in place leaves
        the other untouched.

        The default is a deep copy; engines whose operations never write into
        existing arrays override it with a cheaper one that shares them.

        Args:
            state_circuit: the engine's state object.

        Returns:
            A new state object.
        """
        return copy.deepcopy(state_circuit)

    def bond_dimension(self, state_circuit: Any) -> int | None:
        """
        The largest bond dimension of the state, shown in progress bars.

        Args:
            state_circuit: the engine's state object.

        Returns:
            The largest bond, or ``None`` (the default) when the engine does
            not report it.
        """
        return None

    # ------------------------------------------------------------------
    # Algorithms: shared by every engine through the site view.
    # ------------------------------------------------------------------

    def sample_bitstrings(self, state_circuit: Any, nshots: int, rng) -> np.ndarray:
        """
        Computational-basis measurements of the state, all shots at once.

        The chain rule of Ferris and Vidal (:func:`~._core.sampling.sample_bitstrings`):
        with the orthogonality center on the first site, every site to its
        right is a right isometry, so the probability of each outcome on a
        site, given the outcomes before it, is the squared norm of the chain
        contracted up to that site. Every shot advances one site at a time
        together with the others, so a shot costs ``O(n chi^2)``. The state
        need not be normalised: each conditional distribution is.

        Args:
            state_circuit: the engine's state object; moving its center is a
                gauge change that leaves the state itself untouched.
            nshots: number of bitstrings.
            rng: a numpy ``Generator``.

        Returns:
            A ``(nshots, n)`` numpy array of 0/1 outcomes, qubit 0 first.

        Raises:
            NotImplementedError: if the engine has no site view.
        """
        if not self.has_site_view:
            raise self._unsupported("bitstring sampling (sample_bitstrings)")
        linalg = self.linalg
        view = self.state_sites(state_circuit)
        view.center = kernels.move_center(view, view.center, 0, linalg)
        mps_sites = [linalg.to_numpy(view[site]) for site in range(len(view))]
        view.commit()
        return sampling.sample_bitstrings(mps_sites, nshots, rng)

    def gauged_replay(
        self,
        state_circuit: Any,
        rotations: Iterable,
        max_bond_dimension: int | None,
    ) -> tuple[HadamardFreeGauge, float]:
        """
        Apply the rotations in order, in place, keeping the state in the
        Hadamard-free gauge.

        After every rotation a greedy disentangler applies, bond by bond, the
        two-qubit Hadamard-free gate (one of the twelve products of CNOTs and
        swaps with or without a CZ) that leaves the least entanglement across it
        (:func:`~._core.replay.gauged_replay`); later rotations are conjugated
        through the gates chosen so far. The state ends as ``G |psi>``, with
        ``|psi>`` the rotated state and ``G`` the returned gauge. ``G`` maps
        basis states to basis states, so a computational-basis sample ``z'``
        of ``G |psi>`` is the sample ``z = gauge.relabel(z')`` of ``|psi>``:
        sampling needs the gauged state only, whose bonds are often far
        smaller.

        Args:
            state_circuit: the engine's state object, modified in place.
            rotations: ``(generator, angle)`` pairs, each ``exp(-i angle/2
                generator)``, in the order applied.
            max_bond_dimension: bond cap after every truncation, or ``None``.

        Returns:
            ``(gauge, kept_fraction)``: the
            :class:`~._core.gauge.HadamardFreeGauge` ``G``, and the fraction of
            the squared norm the truncations kept, ``1`` when nothing was
            discarded.

        Raises:
            NotImplementedError: if the engine has no site view.
        """
        if not self.has_site_view:
            raise self._unsupported("the gauged replay (gauged_replay)")
        view = self.state_sites(state_circuit)
        view.center, gauge, kept_fraction = replay.gauged_replay(
            view,
            view.center,
            rotations,
            max_bond_dimension,
            self.truncation_cutoff,
            self.linalg,
        )
        view.commit()
        return gauge, kept_fraction

    def squared_norm(self, state_circuit: Any):
        """
        ``<psi|psi>``: 1 for an exact state, lower by the weight truncation
        has discarded.

        In mixed canonical form every site but the center is an isometry, so
        the norm is that of the center tensor alone: no full contraction.

        Args:
            state_circuit: the engine's state object.

        Returns:
            The squared norm, a real number.
        """
        view = self.state_sites(state_circuit)
        norm = kernels.squared_norm(view, view.center, self.linalg)
        view.commit()
        return norm

    def pauli_expvals(self, state_circuit: Any, paulis) -> np.ndarray:
        """
        Normalised expectation values of many Pauli strings on one state.

        The strings are grouped by their first non-identity site, with the
        orthogonality center moved to each group in turn, and the strings of a
        group share the environments of their common prefixes
        (:func:`~._core.kernels.pauli_expectations_from`): a whole Hamiltonian
        costs one sweep of the chain plus each string past the prefix it
        shares, rather than a full contraction per term. Moving the center is
        a pure gauge change that leaves the state itself untouched. An engine
        without a site view gets one :meth:`expval` per string instead.

        Args:
            state_circuit: the engine's state object.
            paulis: iterable of Pauli strings, each as long as the chain.

        Returns:
            A real array with one value per string, in the input order.
        """
        paulis = list(paulis)
        if not self.has_site_view:
            # An engine with its own algorithms: one expectation value each.
            return np.array(
                [
                    np.real(self.expval(state_circuit, self.pauli_mpo(pauli)))
                    for pauli in paulis
                ]
            )
        linalg = self.linalg
        view = self.state_sites(state_circuit)
        norm = kernels.squared_norm(view, view.center, linalg)
        values = np.empty(len(paulis))

        # First non-identity site -> indices of the strings starting there;
        # the identity (no window) is filed under None.
        groups = {}
        for pauli_index, pauli in enumerate(paulis):
            window = kernels.bounds(pauli)
            first_site = None if window is None else window[0]
            groups.setdefault(first_site, []).append(pauli_index)
        if None in groups:
            values[groups.pop(None)] = norm
        # Left to right, so the center only sweeps forward.
        for first_site in sorted(groups):
            view.center = kernels.move_center(view, view.center, first_site, linalg)
            members = groups[first_site]
            values[members] = kernels.pauli_expectations_from(
                view, view.center, [paulis[index] for index in members], linalg
            ).real
        view.commit()
        return values / norm

    def expval(self, state_circuit: Any, operator: Any):
        """
        Expectation value of ``operator`` on ``state_circuit``, normalised:
        truncation costs the state its unit norm, so the contraction is divided
        by it.

        A Pauli string (:meth:`pauli_string_of`) goes through
        :meth:`pauli_expvals`; any other operator is contracted site by site
        against the state (:meth:`_operator_expectation`).

        Args:
            state_circuit: the engine's state object.
            operator: the engine's operator object, on as many sites as the
                state.

        Returns:
            ``<psi|O|psi> / <psi|psi>``, its real part.

        Raises:
            ValueError: if the operator and the state differ in length.
        """
        view = self.state_sites(state_circuit)
        pauli = self.pauli_string_of(operator)
        if pauli is not None and len(pauli) == len(view):
            view.commit()
            return self.pauli_expvals(state_circuit, [pauli])[0]
        operator_sites = self.operator_sites(operator)
        if len(operator_sites) != len(view):
            view.commit()
            raise ValueError(
                f"The operator acts on {len(operator_sites)} sites, "
                f"the state has {len(view)}."
            )
        norm = kernels.squared_norm(view, view.center, self.linalg)
        value = self._operator_expectation(view, operator_sites)
        view.commit()
        return np.real(value) / norm

    def _operator_expectation(self, state_sites, operator_sites) -> complex:
        """
        Unnormalized ``<psi|O|psi>`` from the two sets of site arrays. Engines
        with a tensor-network contractor may override it.

        Args:
            state_sites: the state's ``(left, phys, right)`` site arrays.
            operator_sites: the operator's ``(left, 4, right)`` site arrays.

        Returns:
            The complex contraction value.
        """
        return kernels.operator_expectation(state_sites, operator_sites, self.linalg)

    def pauli_transitions(
        self, bra_state: Any, ket_state: Any, paulis, normalize: bool = True
    ):
        """
        Transition amplitudes ``<bra|P|ket>`` of many Pauli strings between two
        states.

        The identity environments from both ends are built once for all the
        strings (:func:`~._core.kernels.pauli_transitions`), so each string
        only contracts its own support.

        Args:
            bra_state: the engine's state object for ``<bra|``.
            ket_state: the engine's state object for ``|ket>``.
            paulis: iterable of Pauli strings.
            normalize: divide each state by its own norm.

        Returns:
            A complex array with one amplitude per string, in the input order.

        Raises:
            NotImplementedError: if the engine has no site view.
        """
        if not self.has_site_view:
            raise NotImplementedError(
                f"{type(self).__name__} does not compute transition amplitudes, "
                "which analytic gradients and non-Pauli noise channels need."
            )
        linalg = self.linalg
        bra_sites, bra_center = self.site_arrays(bra_state)
        ket_sites, ket_center = self.site_arrays(ket_state)
        values = kernels.pauli_transitions(bra_sites, ket_sites, list(paulis), linalg)
        if not normalize:
            return values
        norm = np.sqrt(
            kernels.squared_norm(bra_sites, bra_center, linalg)
            * kernels.squared_norm(ket_sites, ket_center, linalg)
        )
        return values / norm

    def pauli_rot(
        self,
        state_circuit: Any,
        generator: str,
        angle: float,
        max_bond_dimension: int | None,
    ):
        """
        Apply ``exp(-i angle/2 generator)`` to the state in place, then
        compress.

        Only the sites between the first and last non-identity letter of the
        generator are touched, and that window alone is recompressed
        (:func:`~._core.kernels.pauli_rotation`), with the ``"rsum2"`` cutoff
        :attr:`svd_cutoff` and the cap ``max_bond_dimension``.

        Args:
            state_circuit: the engine's state object, modified in place.
            generator: the Pauli string generating the rotation.
            angle: the rotation angle.
            max_bond_dimension: bond cap after compression, or ``None``.
        """
        view = self.state_sites(state_circuit)
        view.center = kernels.pauli_rotation(
            view,
            view.center,
            generator.upper(),
            float(angle),
            max_bond=max_bond_dimension,
            cutoff=self.truncation_cutoff,
            linalg=self.linalg,
        )
        view.commit()

    def pauli_rots(
        self, state_circuit: Any, rotations: Iterable, max_bond_dimension: int | None
    ):
        """
        Apply the ``(generator, angle)`` rotations in order, in place.

        With a site view the whole batch runs on one view, read and written
        back once, so a rotation costs only the sites it touches; that is what
        makes long chains of rotations on many qubits cheap, and spares a GPU
        engine a synchronisation per rotation. Rotations on one site or two
        neighbouring ones are first fused into dense gates
        (:func:`~._core.kernels.fuse_local_rotations`): without truncation the
        state is the one a :meth:`pauli_rot` each gives, and with it each gate
        is compressed once instead of once per rotation. Without a site view it
        is a loop over :meth:`pauli_rot`. An engine whose :meth:`pauli_rot`
        runs its own algorithm on a site view overrides this too.

        Args:
            state_circuit: the engine's state object, modified in place.
            rotations: ``(generator, angle)`` pairs, in the order applied.
            max_bond_dimension: bond cap after compression, or ``None``.
        """
        if not self.has_site_view:
            for generator, angle in rotations:
                self.pauli_rot(state_circuit, generator, angle, max_bond_dimension)
            return
        operations = kernels.fuse_local_rotations(
            [(generator.upper(), float(angle)) for generator, angle in rotations]
        )
        view = self.state_sites(state_circuit)
        for operation in operations:
            if operation[0] == "gate":
                _, first_site, gate_matrix = operation
                view.center = kernels.apply_gate(
                    view,
                    view.center,
                    first_site,
                    gate_matrix,
                    max_bond_dimension,
                    self.truncation_cutoff,
                    self.linalg,
                )
                continue
            _, generator, angle = operation
            view.center = kernels.pauli_rotation(
                view,
                view.center,
                generator,
                angle,
                max_bond=max_bond_dimension,
                cutoff=self.truncation_cutoff,
                linalg=self.linalg,
            )
        view.commit()

    def bond_bound(self, rotations) -> tuple[int, int]:
        """
        ``(max, sum)`` over the cuts of ``log2`` of the bond dimension the
        ``(generator, angle)`` rotations can reach from a product state, exact
        for the state whatever the engine: a chain whose bound stays within a
        cap is never truncated by it. Rotations on neighbouring sites count as
        the gates :meth:`pauli_rots` fuses them into, by operator Schmidt rank
        (:func:`~._core.kernels.bond_bound`).

        Args:
            rotations: ``(generator, angle)`` pairs, in the order applied.

        Returns:
            ``(max, sum)`` over the cuts of the ``log2`` bond-dimension bound.
        """
        rotations = [
            (generator.upper(), _concrete_angle(angle))
            for generator, angle in rotations
        ]
        if not rotations:
            return 0, 0
        return kernels.bond_bound(
            kernels.fuse_local_rotations(rotations), len(rotations[0][0])
        )

    def rotation_operator(self, generator: str, angle: float):
        """
        Build ``exp(-i angle/2 generator)`` once, in a form
        :meth:`apply_rotation` accepts, so a rotation applied many times is
        not rebuilt on every call.

        The default just stores the arguments, which is all the windowed
        kernel needs; engines with a costly operator construction override
        both methods.

        Args:
            generator: the Pauli string generating the rotation.
            angle: the rotation angle.

        Returns:
            An opaque rotation object, by default ``(generator, angle)``.
        """
        return generator, angle

    def apply_rotation(self, state_circuit: Any, rotation: Any, max_bond_dimension):
        """
        Apply a rotation built by :meth:`rotation_operator` to the state, in
        place. Must give the same state as :meth:`pauli_rot` with the same
        generator and angle.

        Args:
            state_circuit: the engine's state object, modified in place.
            rotation: a :meth:`rotation_operator` result.
            max_bond_dimension: bond cap after compression, or ``None``.
        """
        generator, angle = rotation
        self.pauli_rot(state_circuit, generator, angle, max_bond_dimension)

    def conjugate_operator(
        self, operator: Any, generator: str, angle: float, max_bond_dimension: int
    ):
        """
        Heisenberg-conjugate ``operator`` by ``R = exp(-i angle/2 generator)``,
        returning ``R^dag . operator . R``.

        Folds the rotation into the observable so that
        ``<R psi| O |R psi> = <psi| R^dag O R |psi>``, compressing to
        ``max_bond_dimension`` with the cutoff :attr:`svd_cutoff`.

        Args:
            operator: the engine's operator object (left untouched).
            generator: the Pauli string generating the rotation.
            angle: the rotation angle.
            max_bond_dimension: bond cap after compression.

        Returns:
            The conjugated operator, a new operator object.
        """
        return self.conjugate_operator_many(
            operator, [(generator, angle)], max_bond_dimension
        )

    def conjugate_operator_many(
        self, operator: Any, rotations: Iterable, max_bond_dimension: int | None
    ):
        """
        Conjugate ``operator`` by each ``(generator, angle)`` rotation in turn,
        as repeated :meth:`conjugate_operator` calls would: the first rotation
        is folded first, i.e. it ends up innermost.

        The operator is unpacked once into canonical site arrays
        (:meth:`operator_sites`), and each conjugation touches only its
        generator's window (:func:`~._core.kernels.operator_conjugation`), so a
        whole tail costs about as much as evolving a state through it.

        An engine without operator site arrays but with its own
        :meth:`conjugate_operator` gets one call of it per rotation instead.

        Even at ``max_bond_dimension=None`` the cutoff applies, and the exact
        operator rank of a scrambled observable grows exponentially, so folding
        a long tail accrues truncation error; see
        :meth:`~mpstab.evolutors.hqsmpo.HQSMPO.tail_truncation` to quantify it.

        Args:
            operator: the engine's operator object.
            rotations: iterable of ``(generator, angle)`` pairs.
            max_bond_dimension: bond cap after each compression, or ``None``.

        Returns:
            The conjugated operator, a new operator object.

        Raises:
            NotImplementedError: if the engine supports neither path.
        """
        if not self.has_operator_sites:
            if not self._overrides("conjugate_operator"):
                raise self._unsupported("operator conjugation (conjugate_operator)")
            # An engine with its own conjugation: one call per rotation.
            for generator, angle in rotations:
                operator = self.conjugate_operator(
                    operator, generator, angle, max_bond_dimension
                )
            return operator
        linalg = self.linalg
        operator_sites = list(self.operator_sites(operator))
        # The operator sites come in any gauge: canonicalize them (center at
        # site 0) so the windowed kernel can truncate optimally.
        center = kernels.move_center(operator_sites, len(operator_sites) - 1, 0, linalg)
        for generator, angle in rotations:
            center = kernels.operator_conjugation(
                operator_sites,
                center,
                generator.upper(),
                float(angle),
                max_bond=max_bond_dimension,
                cutoff=self.truncation_cutoff,
                linalg=linalg,
            )
        return self.operator_from_sites(operator_sites, operator)

    # ------------------------------------------------------------------
    # Noisy simulation: density matrices and observables as operators in
    # mixed canonical form (CanonicalMPO), shared through the site view.
    # ------------------------------------------------------------------

    def density_operator(self, state_circuit: Any) -> CanonicalMPO:
        """
        The density matrix ``|psi><psi|`` of a state, as an operator in mixed
        canonical form, the starting point of a noisy forward pass.

        Each site is the state's site times its complex conjugate, with the
        two bonds fused, so a mixed canonical state gives a mixed canonical
        operator around the same center.

        Args:
            state_circuit: the engine's state object (left untouched).

        Returns:
            A new :class:`~._core.sites.CanonicalMPO`.

        Raises:
            NotImplementedError: if the engine has no site view.
        """
        if not self.has_site_view:
            raise self._unsupported(
                "density matrices of states (density_operator)",
                supported_by="QuimbEngine (numpy) and CuTensorNetEngine do",
                hint=" Use MonteCarloNoiseSampling for noisy expectation values.",
            )
        mps_sites, center = self.site_arrays(state_circuit)
        return CanonicalMPO(
            kernels.pure_state_density_sites(mps_sites, self.linalg), center
        )

    def pauli_sum_operator(
        self, paulis, coefficients, max_bond_dimension: int | None
    ) -> CanonicalMPO:
        """
        ``sum_t c_t P_t`` as an operator in mixed canonical form, compressed
        to ``max_bond_dimension``: the observable a backward pass starts from.

        Args:
            paulis: Pauli strings ``P_t``, all of the same length; the
                identity string is allowed.
            coefficients: the matching coefficients ``c_t``.
            max_bond_dimension: bond cap of the compression, or ``None``.

        Returns:
            A new :class:`~._core.sites.CanonicalMPO`.
        """
        operator_sites, center = kernels.pauli_sum_operator(
            paulis,
            coefficients,
            max_bond_dimension,
            self.truncation_cutoff,
            self.linalg,
        )
        return CanonicalMPO(operator_sites, center)

    def apply_pauli_superoperator(
        self, operator: CanonicalMPO, terms, max_bond_dimension: int | None
    ) -> float:
        """
        Replace the operator ``O`` by ``sum_k w_k L_k O R_k``, in place, for
        Pauli strings ``L_k`` and ``R_k``, then compress it.

        This one map covers every step of a noisy pass: a noise channel in
        either picture, and a Pauli rotation, whose conjugation
        ``R^dag O R`` is a sum of four such terms. Only the sites some
        ``L_k`` or ``R_k`` acts on change.

        Args:
            operator: the :class:`~._core.sites.CanonicalMPO` to update.
            terms: ``(weight, L, R)`` triples, ``L`` and ``R`` Pauli strings.
            max_bond_dimension: bond cap of the compression, or ``None``.

        Returns:
            The fraction of the squared norm the compression kept, ``1.0``
            when nothing was truncated.
        """
        kept_squared_norm_fractions = []
        operator.center = kernels.operator_channel(
            operator.sites,
            operator.center,
            terms,
            max_bond_dimension,
            self.truncation_cutoff,
            self.linalg,
            kept_squared_norm_fractions,
        )
        return float(np.prod(kept_squared_norm_fractions))

    def operator_trace_product(
        self, operator_a: CanonicalMPO, operator_b: CanonicalMPO
    ) -> complex:
        """
        ``Tr(A B)``: the expectation value of an observable ``B`` on a density
        matrix ``A``.

        Args:
            operator_a: the first operator.
            operator_b: the second operator, on as many qubits.

        Returns:
            The trace, a complex number.
        """
        return kernels.operator_trace_product(
            operator_a.sites, operator_b.sites, self.linalg
        )

    def operator_pauli_pair_traces(
        self, operator_a: CanonicalMPO, operator_b: CanonicalMPO, pauli_pairs
    ) -> list[complex]:
        """
        ``Tr(X A Y B)`` for each pair ``(X, Y)`` of Pauli strings: the
        derivatives of a noisy value, with ``A`` the density matrix and ``B``
        the observable met at one step of the passes.

        Args:
            operator_a: the first operator.
            operator_b: the second operator, on as many qubits.
            pauli_pairs: ``(X, Y)`` pairs of Pauli strings.

        Returns:
            One trace per pair, in order.
        """
        return kernels.pauli_pair_traces(
            operator_a.sites, operator_b.sites, pauli_pairs, self.linalg
        )

    def copy_operator(self, operator: CanonicalMPO) -> CanonicalMPO:
        """
        An independent copy of an operator: updating either one in place
        leaves the other untouched. It shares the site arrays, which the
        kernels never write into, so it costs one list.

        Args:
            operator: the operator to copy.

        Returns:
            A new :class:`~._core.sites.CanonicalMPO`.
        """
        return operator.copy()

    def operator_bond_dimension(self, operator: CanonicalMPO) -> int:
        """
        The largest bond dimension of an operator.

        Args:
            operator: the operator.

        Returns:
            The largest bond, ``1`` for a product operator.
        """
        return operator.max_bond()

    # ------------------------------------------------------------------
    # Optional features.
    # ------------------------------------------------------------------

    def apply_pauli_sum(
        self, state_circuit: Any, paulis, coefficients, max_bond_dimension
    ):
        """
        A new state ``sum_t c_t P_t |state>``, compressed to
        ``max_bond_dimension``. The adjoint method of the analytic gradient
        needs it.

        Args:
            state_circuit: the engine's state object (left untouched).
            paulis: iterable of Pauli strings ``P_t``.
            coefficients: iterable of the matching coefficients ``c_t``.
            max_bond_dimension: bond cap of the result, or ``None``.

        Returns:
            A new state object.

        Raises:
            NotImplementedError: if the engine does not support it.
        """
        raise self._unsupported(
            "Pauli sums applied to a state (apply_pauli_sum)",
            "QuimbEngine does",
            " The flips gradient (method='flips') does not need it.",
        )

    def pauli_sum_mpo(self, terms: dict):
        """
        One MPO for ``sum_P c_P P``, for :meth:`minimize_energy`.

        Args:
            terms: ``{pauli_string: c_P}`` map.

        Returns:
            The engine's operator object.

        Raises:
            NotImplementedError: if the engine does not support it.
        """
        raise self._unsupported("Pauli-sum MPOs (pauli_sum_mpo)", "QuimbEngine does")

    def minimize_energy(
        self,
        operator: Any,
        initial_state: Any,
        bond_dims: list,
        cutoff: float,
        tol: float,
        max_sweeps: int,
        verbosity: int,
    ) -> dict:
        """
        Minimize ``<psi|operator|psi>`` over MPS (DMRG).

        Args:
            operator: the Hamiltonian, e.g. from :meth:`pauli_sum_mpo`.
            initial_state: starting MPS, which must be left untouched.
            bond_dims: bond dimension of each sweep, growing along the list.
            cutoff: singular-value cutoff of the sweeps.
            tol: energy tolerance that declares convergence.
            max_sweeps: maximum number of sweeps.
            verbosity: verbosity level of the solver.

        Returns:
            A dict with the optimized ``state``, its ``energy``, whether it
            ``converged`` and the per-sweep ``energy_history``.

        Raises:
            NotImplementedError: if the engine does not support it.
        """
        raise self._unsupported("DMRG (minimize_energy)", "QuimbEngine does")

    def circuit_truncation_fidelity(
        self, nqubits: int, circuit: Any, max_bond_dimension: int | None
    ) -> float:
        """
        Fidelity estimate of simulating the whole qibo ``circuit`` gate by gate
        as a plain MPS capped at ``max_bond_dimension``.

        Args:
            nqubits: circuit width.
            circuit: the qibo circuit.
            max_bond_dimension: bond cap of the plain MPS, or ``None``.

        Returns:
            The estimated fidelity with the exact state.

        Raises:
            NotImplementedError: if the engine does not support it.
        """
        raise self._unsupported("plain-MPS circuit simulation", "QuimbEngine does")


#: Stand-in for an angle with no concrete value (a traced autodiff variable):
#: a generic angle gives a gate its largest Schmidt rank, so bounds stay bounds.
_GENERIC_ANGLE = 0.7853981633974483 + 0.1234


def _concrete_angle(angle) -> float:
    """``angle`` as a float, or :data:`_GENERIC_ANGLE` if it has no value yet."""
    try:
        return float(angle)
    except Exception:  # noqa: BLE001 - jax/torch tracers raise their own types
        return _GENERIC_ANGLE
