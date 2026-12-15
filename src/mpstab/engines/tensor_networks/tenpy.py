"""
Tensor-network engine whose DMRG is TeNPy's.

States and operators are numpy site arrays (:class:`SiteMPS`,
:class:`SiteMPO`), so every MPS algorithm (windowed Pauli rotations,
expectation values, operator conjugation, transition amplitudes) is the shared
one of :class:`~mpstab.engines.TensorNetworkEngine`, as on
:class:`~mpstab.engines.QuimbEngine`'s numpy backend. TeNPy contributes the
two DMRG hooks:

- :meth:`TenpyEngine.pauli_sum_mpo` builds the MPO of a Pauli sum with TeNPy's
  MPO graph, whose bond dimension grows with the number of terms crossing a
  bond rather than with the number of terms;
- :meth:`TenpyEngine.minimize_energy` runs TeNPy's two-site DMRG with a mixer
  (subspace expansion), which lets the optimization leave product starting
  states and the local minima plain two-site DMRG stops in, e.g. on
  Hamiltonians with terms of weight three or more, or with conserved sectors.

Needs TeNPy: ``pip install "mpstab[tenpy]"``.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from mpstab.engines.tensor_networks._core.sites import (
    SiteMPO,
    SiteMPS,
    pauli_mpo_sites,
    product_state_sites,
)
from mpstab.engines.tensor_networks.abstract import TensorNetworkEngine

_INSTALL_HINT = 'TenpyEngine needs TeNPy: pip install "mpstab[tenpy]"'

#: Largest deviation from canonical form (TeNPy's ``norm_test``) accepted in
#: the state DMRG returns before it is canonicalized again.
_CANONICAL_TOLERANCE = 1e-12

#: TeNPy's logging level for each DMRG verbosity.
_TENPY_LOG_LEVELS = {0: logging.ERROR, 1: logging.INFO, 2: logging.DEBUG}


def _tenpy():
    """
    The TeNPy modules the engine uses, imported on first use.

    Returns:
        A dict with ``dmrg``, ``Chain``, ``CouplingModel``, ``MPOModel``,
        ``MPO``, ``MPS`` and ``SpinHalfSite``.

    Raises:
        ImportError: if TeNPy is not installed.
    """
    try:
        from tenpy.algorithms import dmrg
        from tenpy.models.lattice import Chain
        from tenpy.models.model import CouplingModel, MPOModel
        from tenpy.networks.mpo import MPO
        from tenpy.networks.mps import MPS
        from tenpy.networks.site import SpinHalfSite
    except ImportError as error:
        raise ImportError(_INSTALL_HINT) from error
    return {
        "dmrg": dmrg,
        "Chain": Chain,
        "CouplingModel": CouplingModel,
        "MPOModel": MPOModel,
        "MPO": MPO,
        "MPS": MPS,
        "SpinHalfSite": SpinHalfSite,
    }


def _identity_channels(w_tensors: list) -> tuple[list, list]:
    """
    The identity channels of an MPO's bonds, which TeNPy uses to start and
    skip contractions.

    The left identity channel of bond ``i`` is the one that carries the
    identity on every site to its left, and nothing else; the right one the
    identity on every site to its right. A bond may have neither, e.g. an MPO
    of a single Pauli string.

    Args:
        w_tensors: the MPO's ``(p, p*, wL, wR)`` arrays, bond dimension 1 at the
            two ends.

    Returns:
        The ``IdL`` and ``IdR`` lists of TeNPy's ``MPO``, one entry per bond
        (``L + 1``), ``None`` where a bond has no such channel.
    """
    identity = np.eye(2)
    n_sites = len(w_tensors)

    def carries_identity_only(w_tensor, incoming, outgoing, along_left):
        # The block (incoming -> outgoing) is the identity, and no other
        # channel feeds ``outgoing`` (left) or leaves ``incoming`` (right).
        if not np.allclose(w_tensor[:, :, incoming, outgoing], identity):
            return False
        others = (
            np.delete(w_tensor[:, :, :, outgoing], incoming, axis=2)
            if along_left
            else np.delete(w_tensor[:, :, incoming, :], outgoing, axis=2)
        )
        return not np.any(others)

    identity_left = [0] + [None] * n_sites
    for site, w_tensor in enumerate(w_tensors):
        incoming = identity_left[site]
        if incoming is None:
            break
        for outgoing in range(w_tensor.shape[3]):
            if carries_identity_only(w_tensor, incoming, outgoing, along_left=True):
                identity_left[site + 1] = outgoing
                break
    identity_right = [None] * n_sites + [0]
    for site in reversed(range(n_sites)):
        outgoing = identity_right[site + 1]
        if outgoing is None:
            break
        w_tensor = w_tensors[site]
        for incoming in range(w_tensor.shape[2]):
            if carries_identity_only(w_tensor, incoming, outgoing, along_left=False):
                identity_right[site] = incoming
                break
    return identity_left, identity_right


class TenpyEngine(TensorNetworkEngine):
    """
    MPS evolution on numpy site arrays, with TeNPy's MPO construction and DMRG.

    Everything but DMRG runs on the shared algorithms, so evolving a circuit or
    measuring an observable gives the same results as
    :class:`~mpstab.engines.QuimbEngine` up to roundoff. Initial states must be
    product states (one-qubit gates only), which is all
    :class:`~mpstab.evolutors.hsmpo.HSMPO` builds.

    Attributes:
        svd_cutoff: see :attr:`TensorNetworkEngine.svd_cutoff`.
        mixer: whether DMRG runs with TeNPy's mixer.
    """

    def __init__(self, svd_cutoff: float | None = None, mixer: bool = True):
        """
        Args:
            svd_cutoff: singular-value cutoff (``"rsum2"`` mode, relative) when
                compressing after a rotation. ``None`` keeps the library
                default (``1e-10``), and ``0.0`` truncates only through
                ``max_bond_dimension``.
            mixer: run DMRG with TeNPy's mixer (subspace expansion). Without
                it, DMRG started from a product state stays near it on
                Hamiltonians whose terms act on three or more qubits.

        Raises:
            ImportError: if TeNPy is not installed.
        """
        _tenpy()
        self.svd_cutoff = svd_cutoff
        self.mixer = mixer

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(svd_cutoff={self.svd_cutoff!r}, "
            f"mixer={self.mixer!r})"
        )

    # -- representation --------------------------------------------------

    def build_circuit_mps(
        self,
        n: int,
        initial_state_circuit: Any,
        max_bond_dimension: int | None = None,
    ) -> SiteMPS:
        """
        The product state a qibo circuit of one-qubit gates prepares, as a
        bond-1 :class:`SiteMPS` (every site is normalized, so any center is
        canonical).

        Args:
            n: number of qubits.
            initial_state_circuit: the qibo circuit of one-qubit gates.
            max_bond_dimension: unused, a product state has bond 1.

        Returns:
            A :class:`SiteMPS` with center 0.

        Raises:
            ValueError: if the circuit entangles any pair of qubits.
        """
        return SiteMPS(product_state_sites(n, initial_state_circuit), center=0)

    def pauli_mpo(self, pauli_string: str | object) -> SiteMPO:
        """
        The bond-1 :class:`SiteMPO` of a Pauli string, which remembers the
        string so :meth:`pauli_string_of` can recognise it.

        Args:
            pauli_string: one letter among ``I``, ``X``, ``Y``, ``Z`` per qubit.

        Returns:
            A :class:`SiteMPO`.
        """
        pauli = "".join(pauli_string).upper()
        return SiteMPO(pauli_mpo_sites(pauli), pauli)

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
            sites: one ``(left, phys, right)`` array per site.
            center: their orthogonality center.

        Returns:
            A :class:`SiteMPS` holding ``sites`` (not copied).
        """
        return SiteMPS(sites, center)

    def operator_sites(self, operator: SiteMPO) -> list:
        """
        The operator's ``(left, 4, right)`` site arrays.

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
            sites: one ``(left, 4, right)`` array per site.
            like: unused, a :class:`SiteMPO` carries no metadata to copy.

        Returns:
            A :class:`SiteMPO` with no Pauli string attached.
        """
        return SiteMPO(sites)

    def operator_site_arrays(self, operator: SiteMPO) -> list:
        """
        The MPO's sites as ``(left, right, out, in)`` arrays.

        Args:
            operator: a :class:`SiteMPO`.

        Returns:
            One complex numpy array per site.
        """
        return [
            np.asarray(site.reshape(site.shape[0], 2, 2, site.shape[2])).transpose(
                0, 3, 1, 2
            )
            for site in operator.sites
        ]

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

    # -- DMRG ---------------------------------------------------------------

    def pauli_sum_mpo(self, terms: dict) -> SiteMPO:
        """
        The MPO of ``sum_P c_P P`` from TeNPy's MPO graph.

        Terms that share the identity on a bond share its MPO channels, so the
        bond dimension is set by the terms crossing each bond: for local terms
        it stays bounded as the chain grows.

        Args:
            terms: ``{pauli_string: c_P}`` map.

        Returns:
            A :class:`SiteMPO` with bond dimension 1 at the two ends.

        Raises:
            ValueError: if ``terms`` is empty.
        """
        if not terms:
            raise ValueError("Cannot build the MPO of an empty Pauli sum.")
        tenpy = _tenpy()
        n_sites = len(next(iter(terms)))
        lattice = tenpy["Chain"](n_sites, self._site(), bc="open", bc_MPS="finite")
        model = tenpy["CouplingModel"](lattice)
        for pauli, coefficient in terms.items():
            operators = [
                (f"Sigma{letter.lower()}", [qubit, 0])
                for qubit, letter in enumerate(pauli.upper())
                if letter != "I"
            ] or [("Id", [0, 0])]
            model.add_local_term(coefficient, operators)
        mpo = model.calc_H_MPO()

        sites = []
        for qubit in range(n_sites):
            # TeNPy's W tensors are (wL, wR, p, p*), p the output index.
            w_tensor = mpo.get_W(qubit).transpose(["wL", "wR", "p", "p*"]).to_ndarray()
            if qubit == 0:
                start = mpo.get_IdL(0)
                w_tensor = w_tensor[start : start + 1]
            if qubit == n_sites - 1:
                stop = mpo.get_IdR(n_sites - 1)
                w_tensor = w_tensor[:, stop : stop + 1]
            left_bond, right_bond = w_tensor.shape[:2]
            sites.append(
                w_tensor.transpose(0, 2, 3, 1)
                .reshape(left_bond, 4, right_bond)
                .astype(complex)
            )
        return SiteMPO(sites)

    def minimize_energy(
        self,
        operator: SiteMPO,
        initial_state: SiteMPS,
        bond_dims: list,
        cutoff: float,
        tol: float,
        max_sweeps: int,
        verbosity: int,
    ) -> dict:
        """
        Two-site DMRG by TeNPy, with its mixer if :attr:`mixer` is set.

        Args:
            operator: the Hamiltonian as a :class:`SiteMPO`, e.g. from
                :meth:`pauli_sum_mpo`, with bond dimension 1 at the two ends.
            initial_state: starting MPS (left untouched).
            bond_dims: bond dimension of each sweep, growing along the list;
                the last one holds for the remaining sweeps.
            cutoff: singular values below it are discarded (TeNPy's
                ``svd_min``).
            tol: convergence when the energy changes by less than this from
                one sweep to the next, relative to ``max(|E|, 1)``.
            max_sweeps: maximum number of sweeps.
            verbosity: 0 (silent), 1 (one line per sweep) or 2 (TeNPy's
                debug output).

        Returns:
            A dict with the optimized ``state`` (a :class:`SiteMPS` with center
            0), its ``energy``, whether it ``converged`` and the per-sweep
            ``energy_history``.
        """
        tenpy = _tenpy()
        n_sites = len(initial_state)
        sites = [self._site()] * n_sites

        # mpstab sites are (left, phys, right) and (left, 2 * out + in, right);
        # TeNPy takes (p, vL, vR) and (p, p*, wL, wR).
        b_tensors = [
            np.asarray(site).transpose(1, 0, 2) for site in initial_state.sites
        ]
        w_tensors = [
            np.asarray(site)
            .reshape(site.shape[0], 2, 2, site.shape[2])
            .transpose(1, 2, 0, 3)
            for site in operator.sites
        ]
        # Real arithmetic when nothing is complex: TeNPy runs it several times
        # faster.
        if all(np.isrealobj(t) or not np.any(t.imag) for t in b_tensors + w_tensors):
            b_tensors = [np.real(t) for t in b_tensors]
            w_tensors = [np.real(t) for t in w_tensors]
        mps = tenpy["MPS"].from_Bflat(
            sites, b_tensors, bc="finite", form=None, unit_cell_width=n_sites
        )
        mps.canonical_form()
        identity_left, identity_right = _identity_channels(w_tensors)
        mpo = tenpy["MPO"].from_Wflat(
            sites,
            w_tensors,
            bc="finite",
            IdL=identity_left,
            IdR=identity_right,
            unit_cell_width=n_sites,
        )
        lattice = tenpy["Chain"](n_sites, sites[0], bc="open", bc_MPS="finite")
        model = tenpy["MPOModel"](lattice, mpo)

        options = {
            "mixer": self.mixer,
            "chi_list": dict(enumerate(bond_dims)),
            "trunc_params": {"chi_max": bond_dims[-1], "svd_min": cutoff},
            "max_E_err": tol,
            # Converge on the energy alone, as the other engines do.
            "max_S_err": np.inf,
            "min_sweeps": min(len(bond_dims), max_sweeps),
            "max_sweeps": max_sweeps,
            # A small bond dimension truncates on purpose: no error for it.
            "max_trunc_err": 1.0,
        }
        logger = logging.getLogger("tenpy")
        previous_level = logger.level
        logger.setLevel(_TENPY_LOG_LEVELS.get(verbosity, logging.DEBUG))
        try:
            engine = tenpy["dmrg"].TwoSiteDMRGEngine(mps, model, options)
            energy, mps = engine.run()
        finally:
            logger.setLevel(previous_level)
        # The shared kernels read the state in canonical form around site 0;
        # TeNPy restores it at the end of a run only once the mixer is off.
        if np.linalg.norm(mps.norm_test()) > _CANONICAL_TOLERANCE:
            mps.canonical_form()

        state_sites = [mps.get_B(0, "Th")] + [
            mps.get_B(site, "B") for site in range(1, n_sites)
        ]
        state = SiteMPS(
            [
                site.transpose(["vL", "p", "vR"]).to_ndarray().astype(complex)
                for site in state_sites
            ],
            center=0,
        )
        return {
            "state": state,
            "energy": float(np.real(energy)),
            "converged": bool(engine.is_converged()),
            "energy_history": [
                float(np.real(sweep_energy)) for sweep_energy in engine.sweep_stats["E"]
            ],
        }

    @staticmethod
    def _site():
        """
        A qubit as TeNPy sees it: ``SpinHalfSite`` without charges, whose
        ``Sigmax``, ``Sigmay`` and ``Sigmaz`` are the Pauli matrices and whose
        first basis state is ``|0>``.
        """
        return _tenpy()["SpinHalfSite"](conserve="None")
