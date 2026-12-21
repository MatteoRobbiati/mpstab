"""The hybrid stabilizer-MPO surrogate of a quantum circuit."""

import time
from dataclasses import MISSING, dataclass, fields, replace
from typing import List, Tuple, Union

import numpy as np
from qibo import Circuit, gates
from tqdm.auto import tqdm

from mpstab.engines import (
    QuimbEngine,
    StabilizersEngine,
    StimEngine,
    TensorNetworkEngine,
)
from mpstab.evolutors.gradient import analytic_gradient
from mpstab.evolutors.optimization import (
    DMRG_CUTOFF,
    DMRG_MAX_SWEEPS,
    DMRG_TOLERANCE,
    minimize_expectation_dmrg,
)
from mpstab.evolutors.sampling import announce_shot_noise, sampled_expectation
from mpstab.gates import gate_angle, gate_generator
from mpstab.hamiltonians import Observable, Observables, observable_list, pauli_terms
from mpstab.models.ansatze import Ansatz, CircuitAnsatz
from mpstab.models.noise.compile import compile_noise
from mpstab.models.noise.mc_noise_estimator import (
    MonteCarloNoiseSampling,
    monte_carlo_expectation,
)
from mpstab.models.noise.noise_mpo import (
    NoiseMPO,
    noise_gradient,
    noise_mpo_expectations,
)
from mpstab.pauli import pauli_light_cone
from mpstab.randomness import random_generator


@dataclass
class HSMPO:
    """
    Hybrid stabilizer-MPO surrogate of a quantum circuit.

    The circuit is split into a Clifford part, handled by a stabilizers engine,
    and the magic gates it cannot absorb, applied to an MPS as dressed Pauli
    rotations by a tensor-network engine. Both engines are pluggable, at
    construction or later through :meth:`set_engines`.

    Args:
        ansatz: the circuit to surrogate, as an :class:`~mpstab.models.ansatze.Ansatz`
            or a plain qibo ``Circuit``.
        max_bond_dimension: MPS truncation cap, or ``None`` for no cap.
        initial_state: single-qubit-gates-only circuit preparing the initial
            state. Defaults to ``|0...0>``.
        progress: show a progress bar while the MPS is evolved through the
            dressed rotations. It only appears once the evolution has taken
            longer than about a second, so quick builds stay silent.
        stab_engine: stabilizers engine, ``StimEngine`` if ``None``.
        tn_engine: tensor-network engine, ``QuimbEngine`` if ``None``.
        clifford_frame: which Clifford gates the tableau absorbs.
            ``"full"`` (default) absorbs them all, so the MPS holds only the
            magic, as rotations dressed by every Clifford gate before them.
            ``"local"`` absorbs only the one-qubit Clifford gates and applies
            CZ, CNOT, CY and SWAP to the MPS as two-site rotations, so the MPS
            stays as entangled as the plain circuit's state, up to one-qubit
            gates. The full frame wins when the entanglement comes from the
            Clifford gates, the local one when absorbing them spreads the
            dressed rotations over many sites. ``"auto"`` chooses at every
            :meth:`expectation` and :meth:`expectation_from_partition`, on the
            rotations in the observable's light cone: it evolves them in both
            frames at a small bond dimension (:data:`_FRAME_TRIAL_BOND`, or
            ``max_bond_dimension`` if lower) and keeps the frame with the
            higher truncation fidelity, or the lower bond dimension when both
            are exact. A trial that stays exact is the result itself. The
            choice is in :attr:`last_frame`; the other methods use the full
            frame.
    """

    ansatz: Union[Ansatz, Circuit]
    max_bond_dimension: int = None
    initial_state: Circuit = None
    progress: bool = True
    stab_engine: StabilizersEngine = None
    tn_engine: TensorNetworkEngine = None
    clifford_frame: str = "full"

    def __post_init__(self):
        self._setup()
        self._partition()
        self._stale_mps = True  # the full-circuit MPS is built on first use

    def _setup(self):
        """Normalise the inputs and install the engines; no MPS is built."""
        if isinstance(self.ansatz, Circuit):
            self.ansatz = CircuitAnsatz(qibo_circuit=self.ansatz)
        if self.initial_state is None:
            self.initial_state = Circuit(self.ansatz.nqubits)
        self.stab_engine = _engine(self.stab_engine, StabilizersEngine, StimEngine)
        self.tn_engine = _engine(self.tn_engine, TensorNetworkEngine, QuimbEngine)
        if self.clifford_frame not in ("full", "local", "auto"):
            raise ValueError(
                f"Unknown clifford_frame {self.clifford_frame!r}, expected "
                "'full', 'local' or 'auto'."
            )
        self.frame = "local" if self.clifford_frame == "local" else "full"
        self.last_frame = None
        for gate in self.initial_state.queue:
            if len(gate.qubits) > 1:
                raise ValueError(
                    "The initial-state circuit must be made of one-qubit gates "
                    f"only, but it has {gate.name} on qubits {gate.qubits}."
                )

    @classmethod
    def rotations_only(
        cls,
        ansatz: Union[Ansatz, Circuit],
        stab_engine: StabilizersEngine = None,
        tn_engine: TensorNetworkEngine = None,
        clifford_frame: str = "full",
    ):
        """
        Build an instance without evolving the MPS, for the dressed-rotation and
        resynthesis paths that never need it.

        Sets up only the ansatz, initial state, engines, ``magic_gates`` and
        ``clifford_circuit``, so construction stays cheap and never touches the
        (generally exponentially large) exact state. Anything needing
        ``original_circuit_mps``, such as :meth:`expectation` without the light
        cone, raises ``AttributeError``; call :meth:`set_engines` to upgrade to a
        full instance.

        Args:
            ansatz: the circuit to surrogate.
            stab_engine: stabilizers engine, ``StimEngine`` if ``None``.
            tn_engine: tensor-network engine, ``QuimbEngine`` if ``None``.
            clifford_frame: ``"full"``, ``"local"`` or ``"auto"``, see
                :class:`HSMPO`.
        """
        self = cls.__new__(cls)
        for f in fields(cls):
            setattr(self, f.name, None if f.default is MISSING else f.default)
        self.ansatz, self.stab_engine, self.tn_engine = ansatz, stab_engine, tn_engine
        self.clifford_frame = clifford_frame
        self._setup()
        self._partition()
        return self

    @property
    def nqubits(self):
        return self.ansatz.circuit.nqubits

    @property
    def nparams(self):
        return self.ansatz.nparams

    def set_engines(
        self,
        stab_engine: StabilizersEngine | None = None,
        tn_engine: TensorNetworkEngine | None = None,
    ):
        """
        Install the stabilizers and tensor-network engines, then rebuild the
        cached MPS with them.

        Args:
            stab_engine: stabilizers engine, ``StimEngine`` if ``None``.
            tn_engine: tensor-network engine, ``QuimbEngine`` if ``None``.
        """
        self.stab_engine = _engine(stab_engine, StabilizersEngine, StimEngine)
        self.tn_engine = _engine(tn_engine, TensorNetworkEngine, QuimbEngine)
        self.__dict__.pop("original_circuit_mps", None)
        self._stale_mps, self._state_replaced = True, False
        self._partition()

    def initial_mps(self):
        """
        A fresh MPS in the product state ``initial_state`` prepares, capped at
        ``max_bond_dimension``. It belongs to the caller: evolving it leaves this
        instance untouched.

        The initial state is checked to be a product state on construction
        (:meth:`_setup`).
        """
        return self.tn_engine.build_circuit_mps(
            n=self.nqubits,
            initial_state_circuit=self.initial_state,
            max_bond_dimension=self.max_bond_dimension,
        )

    def _partition(self):
        """
        Cache the circuit's magic gates and Clifford part, nothing replaced, and
        drop the dressed rotations derived from the previous ones.
        """
        (self.magic_gates, self.clifford_circuit), _ = self._split()
        self._dressed = None
        self._local = None

    def _split(self, replacement_probability=0.0, replacement_method="closest"):
        """
        :meth:`~mpstab.models.ansatze.Ansatz.partitionate_circuit` in the
        Clifford frame :attr:`frame`.
        """
        (magic_gates, clifford_circuit), full_circuit = (
            self.ansatz.partitionate_circuit(
                replacement_probability=replacement_probability,
                replacement_method=replacement_method,
            )
        )
        if self.frame == "local":
            magic_gates, clifford_circuit = _localize_cliffords(
                magic_gates, clifford_circuit
            )
        return (magic_gates, clifford_circuit), full_circuit

    def _frames(self, magic_gates, clifford_circuit, dressed=None) -> dict:
        """
        ``{frame: (magic_gates, clifford_circuit, dressed rotations or None)}``
        for every frame ``clifford_frame`` lets :meth:`_light_cone_expectation`
        choose from, given the partition in :attr:`frame`.
        """
        frames = {self.frame: (magic_gates, clifford_circuit, dressed)}
        if self.clifford_frame == "auto":
            local = _localize_cliffords(magic_gates, clifford_circuit)
            if len(local[0]) != len(magic_gates):
                frames["local"] = (*local, None)
        return frames

    def _cached_frames(self) -> dict:
        """:meth:`_frames` of the cached partition, with its dressed rotations."""
        frames = {
            self.frame: (
                self.magic_gates,
                self.clifford_circuit,
                self._dressed_rotations(),
            )
        }
        if self.clifford_frame == "auto":
            if self._local is None:
                magic, clifford = _localize_cliffords(
                    self.magic_gates, self.clifford_circuit
                )
                self._local = (
                    (magic, clifford, tuple(self._dress(magic, clifford)))
                    if len(magic) != len(self.magic_gates)
                    else ()
                )
            if self._local:
                frames["local"] = self._local
        return frames

    def _light_cone_expectation(self, observable, frames: dict, light_cone=True):
        """
        ``(expval, mps, frame)`` of ``observable``, evolving only the dressed
        rotations in its light cone, in the best of ``frames`` (:meth:`_frames`).

        With two frames, a frame whose bond dimension
        :meth:`~mpstab.engines.TensorNetworkEngine.bond_bound` keeps
        within ``max_bond_dimension`` is exact, so it wins with no trial: the
        one with the lower bound if both are. Otherwise both are evolved at the
        trial bond dimension, the second stopped once its fidelity falls below
        the first's. The higher fidelity wins, then the lower bond dimension,
        then the full frame. If the winner's trial never reached the trial cap,
        or the trial cap is ``max_bond_dimension`` itself, its MPS is the
        result.
        """
        constant, terms = pauli_terms(observable, self.nqubits)
        prepared = {}
        for frame, (magic_gates, clifford_circuit, dressed) in frames.items():
            backpropagated = self.stab_engine.backpropagate_many(
                terms, clifford_circuit
            )
            rotations = (
                list(dressed)
                if dressed is not None
                else self._dress(magic_gates, clifford_circuit)
            )
            if light_cone:
                kept = pauli_light_cone(
                    [generator for generator, _ in rotations],
                    [pauli for pauli, _ in backpropagated],
                    self.nqubits,
                )
                rotations = [rotations[k] for k in kept]
            prepared[frame] = (backpropagated, rotations)

        if len(prepared) == 1:
            exact_frames, bounds = list(prepared), {}
        else:
            bounds = {
                frame: self.tn_engine.bond_bound(rotations)
                for frame, (_, rotations) in prepared.items()
            }
            cap = self.max_bond_dimension or np.inf
            exact_frames = [f for f in prepared if 2 ** bounds[f][0] <= cap]
        if exact_frames:
            frame = min(
                exact_frames, key=lambda f: (bounds.get(f, (0, 0)), f != "full")
            )
            backpropagated, rotations = prepared[frame]
            mps = self.initial_mps()
            self._apply_rotations(mps, rotations)
        else:
            bond = _FRAME_TRIAL_BOND
            if self.max_bond_dimension is not None:
                bond = min(bond, self.max_bond_dimension)
            trials = self._race({f: r for f, (_, r) in prepared.items()}, bond)
            full, local = trials["full"], trials["local"]
            if abs(full[0] - local[0]) > _FRAME_TOLERANCE:
                frame = "full" if full[0] > local[0] else "local"
            else:
                frame = "local" if local[1] < full[1] else "full"
            fidelity, chi, mps = trials[frame]
            backpropagated, rotations = prepared[frame]
            # A trial that discarded no more weight than the SVD cutoff would is
            # the result a larger cap gives.
            exact = fidelity > 1 - _EXACT_TOLERANCE
            if not (exact or bond == self.max_bond_dimension):
                mps = self.initial_mps()
                self._apply_rotations(mps, rotations)

        self.last_frame = frame
        expval = constant + self._evaluate_terms(terms, backpropagated, mps)
        return expval, mps, frame

    def _race(self, rotations: dict, bond: int) -> dict:
        """
        ``{frame: (fidelity, bond dimension, mps)}`` of the MPS of each frame's
        ``rotations``, capped at ``bond``.

        The frames share the time: the one that has run the least so far
        advances next, by a ``1/_RACE_STEPS`` of its rotations. Once one has
        finished, another is stopped as soon as its fidelity, which can only
        go down, falls more than ``_FRAME_TOLERANCE`` below the finished one's:
        it is then ``(fidelity, inf, None)``. A race costs at most about twice
        the frame that finishes first.
        """
        runs = {}
        for frame, chain in rotations.items():
            mps = self.tn_engine.build_circuit_mps(
                n=self.nqubits,
                initial_state_circuit=self.initial_state,
                max_bond_dimension=bond,
            )
            runs[frame] = {"chain": list(chain), "position": 0, "mps": mps, "time": 0.0}
        results = {}
        while len(results) < len(runs):
            frame = min(
                (f for f in runs if f not in results), key=lambda f: runs[f]["time"]
            )
            run = runs[frame]
            chain, mps = run["chain"], run["mps"]
            step = max(1, -(-len(chain) // _RACE_STEPS))
            start = time.perf_counter()
            self.tn_engine.pauli_rots(
                mps, chain[run["position"] : run["position"] + step], bond
            )
            fidelity = float(np.real(self.tn_engine.squared_norm(mps)))
            run["time"] += time.perf_counter() - start
            run["position"] += step
            best = max((r[0] for r in results.values()), default=None)
            if run["position"] >= len(chain):
                results[frame] = (fidelity, self.tn_engine.bond_dimension(mps), mps)
            elif best is not None and fidelity < best - _FRAME_TOLERANCE:
                results[frame] = (fidelity, np.inf, None)
        return results

    def _dressed_rotations(self) -> Tuple[Tuple[str, float], ...]:
        """
        Every magic gate's dressed ``(generator, signed_angle)``, in circuit order.

        Each gate's rotation is conjugated by the Clifford sub-circuit preceding
        it (:meth:`_dress`). Computed once per partition of the circuit, i.e.
        once per :meth:`set_parameters`.

        """
        if self._dressed is None:
            self._dressed = tuple(self._dress(self.magic_gates, self.clifford_circuit))
        return self._dressed

    def _dress(self, magic_gates, clifford_circuit) -> List[Tuple[str, float]]:
        """
        Dressed ``(generator, signed_angle)`` of each ``(breakpoint, gate)`` in
        ``magic_gates``, conjugated by the first ``breakpoint`` gates of
        ``clifford_circuit``.
        """
        return [
            (generator, sign * gate_angle(gate))
            for (generator, sign), (_, gate) in zip(
                self._dress_generators(magic_gates, clifford_circuit), magic_gates
            )
        ]

    def _dress_generators(self, magic_gates, clifford_circuit) -> List[Tuple[str, int]]:
        """
        Dressed ``(generator, sign)`` of each ``(breakpoint, gate)`` in
        ``magic_gates``: the gate's generator conjugated by the first
        ``breakpoint`` gates of ``clifford_circuit`` is ``sign * generator``.

        The stabilizers engine does the dressing
        (:meth:`~mpstab.engines.StabilizersEngine.backpropagate_at`); in the
        local frame its Clifford part has one-qubit gates only, which every
        engine dresses qubit by qubit.
        """
        return self.stab_engine.backpropagate_at(
            [gate_generator(gate, self.nqubits) for _, gate in magic_gates],
            [breakpoint_index for breakpoint_index, _ in magic_gates],
            clifford_circuit,
        )

    def expectation(
        self,
        observable: Observables,
        return_fidelity: bool = False,
        light_cone: bool = True,
        nshots: int | None = None,
        seed: int | None = None,
    ):
        """
        Expectation value of ``observable`` on the simulator's state: the full
        circuit, with no magic-gate replacement, or the state
        :meth:`minimize_expectation` left once it has run.

        By default the value is exact, with no shot noise. With ``nshots`` it
        is estimated as a quantum computer would: the observable's Pauli terms
        are grouped into qubit-wise-commuting measurement settings, and each
        setting is measured ``nshots`` times on bitstrings sampled exactly
        from the state (:mod:`mpstab.evolutors.sampling`). The ``mpstab``
        logger says which of the two a call returns, once each time that
        changes.

        Args:
            observable: what to measure, in one of three forms
                (:mod:`mpstab.hamiltonians`):

                - a Pauli string, such as ``"ZZII"``, for ``<ZZII>``;
                - a ``{pauli_string: coefficient}`` dict or a qibo
                  ``SymbolicHamiltonian``, for the weighted sum of its terms:
                  ``{"ZZII": 0.5, "IXXI": -1.0}`` gives
                  ``0.5 <ZZII> - <IXXI>``;
                - a list of observables, each in one of the two forms above,
                  such as ``["ZZII", "IXXI", {"ZZII": 0.5, "IXXI": -1.0}]``,
                  for one value per entry.
            return_fidelity: also return the MPS's squared norm, which truncation
                pushes below 1.
            light_cone: on the circuit's state, evolve a fresh MPS through only
                the dressed rotations that can affect the observable
                (:func:`~mpstab.pauli.pauli_light_cone`), in the Clifford frame
                ``clifford_frame`` picks. This is exact, and with a bond cap
                also spares the other rotations' truncation error. Without it,
                or once :meth:`minimize_expectation` has replaced the state,
                the cached MPS is measured. With ``nshots`` the whole state is
                sampled and this has no effect.
            nshots: shots per measurement setting, or ``None`` (default) for
                the exact value. Each Pauli term then carries a statistical
                error of at most ``1/sqrt(nshots)``.
            seed: seed of the random generator that draws the shots, for
                reproducible estimates. ``None`` draws from mpstab's shared
                generator, which :func:`mpstab.set_seed` controls.

        Returns:
            The expectation value, or ``(value, fidelity)`` with
            ``return_fidelity``. For a list, an array with one value per
            entry, in order, or ``(values, fidelities)``, two such arrays.
            With ``nshots`` the fidelity is that of the sampled states, the
            lowest over the measurement settings.

        Raises:
            ValueError: for an empty list, or a list with an entry that is
                not one observable; for ``nshots`` that is not a positive
                integer.

        Example::

            from mpstab import HSMPO
            from mpstab.models.ansatze import KickedIsing

            hsmpo = HSMPO(KickedIsing(nqubits=4, n_steps=2, theta_h=0.7))

            # A Pauli string: one value.
            value = hsmpo.expectation(observable="ZZII")

            # A dict: one value, 0.5 <ZZII> - <IXXI>.
            value = hsmpo.expectation(observable={"ZZII": 0.5, "IXXI": -1.0})

            # A list: one value per entry, in order.
            values = hsmpo.expectation(
                observable=["ZZII", "IXXI", {"ZZII": 0.5, "IXXI": -1.0}]
            )
            print(values)  # [<ZZII>, <IXXI>, 0.5 <ZZII> - <IXXI>]

            # The same dict from 1000 shots per measurement setting, with
            # shot noise, as a quantum computer would estimate it.
            value = hsmpo.expectation(
                observable={"ZZII": 0.5, "IXXI": -1.0}, nshots=1000, seed=7
            )
        """
        if nshots is not None and (
            isinstance(nshots, bool)
            or not isinstance(nshots, (int, np.integer))
            or nshots < 1
        ):
            raise ValueError(
                f"nshots={nshots!r}: pass a positive integer, the number of "
                "shots per measurement setting, or None for the exact value."
            )
        announce_shot_noise(nshots)
        observables, several = observable_list(observable)
        if nshots is None:
            results = [
                self._one_expectation(one_observable, return_fidelity, light_cone)
                for one_observable in observables
            ]
        else:
            rng = random_generator(seed)
            results = [
                sampled_expectation(self, one_observable, int(nshots), rng)
                for one_observable in observables
            ]
        values = _one_or_array([value for value, _ in results], several)
        if return_fidelity:
            fidelities = [fidelity for _, fidelity in results]
            return values, _one_or_array(fidelities, several)
        return values

    def _one_expectation(self, observable, return_fidelity: bool, light_cone: bool):
        """
        :meth:`expectation` of one observable, as ``(value, fidelity)``, with
        the fidelity ``None`` unless ``return_fidelity``.
        """
        if light_cone and not self.__dict__.get("_state_replaced"):
            value, mps, _ = self._light_cone_expectation(
                observable, self._cached_frames()
            )
        else:
            constant, terms = pauli_terms(observable, self.nqubits)
            backpropagated = self.stab_engine.backpropagate_many(
                terms, self.clifford_circuit
            )
            mps = self.original_circuit_mps
            value = constant + self._evaluate_terms(terms, backpropagated, mps)
        fidelity = self.tn_engine.squared_norm(mps) if return_fidelity else None
        return value, fidelity

    def gradient(
        self,
        observable: Observables,
        parameters: List[int] | None = None,
        light_cone: bool = True,
        method: str = "adjoint",
        costate_bond: int | None = None,
        groups: int = 1,
        n_workers: int | None = None,
        return_value: bool = False,
    ):
        """
        Gradient of :meth:`expectation` with respect to the circuit parameters,
        analytically, instead of the two shifted circuits per parameter of the
        parameter-shift rule: its cost does not grow with the number of
        parameters. See
        :func:`~mpstab.evolutors.gradient.analytic_gradient`, which also
        reports the rotations applied and the truncation fidelities.

        Args:
            observable: what to differentiate, in one of three forms
                (:mod:`mpstab.hamiltonians`): a Pauli string such as
                ``"ZZII"``; a ``{pauli_string: coefficient}`` dict or a qibo
                ``SymbolicHamiltonian``, for its weighted sum; or a list of
                them, such as ``["ZZII", {"ZZII": 0.5, "IXXI": -1.0}]``, for one
                gradient per entry.
            parameters: indices into :meth:`get_parameters` to differentiate,
                all of them by default.
            light_cone: drop the rotations that cannot affect the observable
                first, which is exact.
            method: ``"adjoint"`` (default), one forward pass and one
                backward pass of a costate of twice the bond dimension; or
                ``"flips"``, one shifted tail per parameter, with no costate to
                truncate.
            costate_bond: bond cap of the adjoint costate, twice
                ``max_bond_dimension`` by default; ``max_bond_dimension``
                itself is about twice as fast, for twice the error.
            groups: differentiate the observable's terms in this many blocks of
                neighbouring terms, each on its own, narrower light cone. Faster
                and more accurate once the union of the cones saturates
                ``max_bond_dimension``; one block (default) uses the union.
            n_workers: processes the blocks run on in parallel,
                ``min(groups, os.cpu_count())`` by default. The pool starts on
                the first call (about a second per process) and is reused.
            return_value: also return the expectation value, which the
                gradient's forward pass computes anyway: what a training step
                needs. It is exact like :meth:`expectation`, but evaluated on
                the light-cone chain at the parameters of the last partition
                (:meth:`set_parameters`), not on the cached MPS.

        Returns:
            One derivative per requested parameter, or ``(value, gradient)``
            with ``return_value``. For a list, an array of shape
            ``(number of observables, number of parameters)``, one row per
            entry, and the values as an array.

        Raises:
            ValueError: if a requested parameter's gate sits at a Clifford
                angle, so that it was absorbed into the tableau and has no
                rotation to differentiate; for an empty list, or a list with
                an entry that is not one observable.

        Example::

            from mpstab import HSMPO
            from mpstab.models.ansatze import HardwareEfficient

            hsmpo = HSMPO(HardwareEfficient(nqubits=4, nlayers=2))

            # A Pauli string: one derivative per parameter.
            gradient = hsmpo.gradient(observable="ZZII")

            # A dict: the gradient of 0.5 <ZZII> - <IXXI>.
            gradient = hsmpo.gradient(observable={"ZZII": 0.5, "IXXI": -1.0})

            # A list: one row per entry.
            values, gradients = hsmpo.gradient(
                observable=["ZZII", {"ZZII": 0.5, "IXXI": -1.0}], return_value=True
            )
            print(values.shape, gradients.shape)  # (2,) (2, hsmpo.nparams)
        """
        observables, several = observable_list(observable)
        results = [
            analytic_gradient(
                self,
                one_observable,
                parameters,
                light_cone,
                method,
                costate_bond,
                groups,
                n_workers,
            )
            for one_observable in observables
        ]
        gradients = _one_or_array([result.values for result in results], several)
        if return_value:
            values = _one_or_array([result.value for result in results], several)
            return values, gradients
        return gradients

    def noisy_expectation(
        self,
        observable: Observables,
        noise,
        method: NoiseMPO | MonteCarloNoiseSampling = NoiseMPO(),
        return_error: bool = False,
    ):
        """
        Expectation value of ``observable`` on the circuit with ``noise``, the
        noisy counterpart of :meth:`expectation`.

        Two methods, each with its own options:

        - :class:`~mpstab.models.noise.NoiseMPO`, the default, applies every
          gate and every noise channel exactly to matrix product operators.
          It is deterministic; its only error is their truncation to
          :attr:`max_bond_dimension`. Its ``split`` sets where the
          observable, carried backward, meets the density matrix, carried
          forward: ``0`` carries the observable alone and is the safe
          default, ``0.5`` can need a smaller bond on deep circuits (see
          :class:`~mpstab.models.noise.NoiseMPO`).
        - :class:`~mpstab.models.noise.MonteCarloNoiseSampling` averages over
          realizations of the noise: each set of Pauli faults only flips the
          signs of some dressed-rotation angles, so the noisy value is an
          average of noiseless HSMPO values, those with zero and one fault
          summed exactly and those with more sampled. Its error is mostly
          statistical. A general channel, such as amplitude damping, adds
          transition amplitudes between two sign patterns, one for the ket
          and one for the bra.

        Both keep only the rotations and errors in the observable's light
        cone, which is exact, and fold readout errors into the observable's
        terms.

        Args:
            observable: what to measure, in one of three forms
                (:mod:`mpstab.hamiltonians`):

                - a Pauli string, such as ``"ZZII"``, for ``<ZZII>``;
                - a ``{pauli_string: coefficient}`` dict or a qibo
                  ``SymbolicHamiltonian``, for the weighted sum of its terms:
                  ``{"ZZII": 0.5, "IXXI": -1.0}`` gives
                  ``0.5 <ZZII> - <IXXI>``;
                - a list of observables, each in one of the two forms above,
                  such as ``["ZZII", "IXXI", {"ZZII": 0.5, "IXXI": -1.0}]``,
                  for one value per entry. With
                  :class:`~mpstab.models.noise.NoiseMPO` they share the
                  compilation of the noise and, for ``split > 0``, the density
                  matrix
                  (:func:`~mpstab.models.noise.noise_mpo.noise_mpo_expectations`):
                  for many observables of one circuit, ``split=1``, one
                  density matrix for all of them, is the cheap choice, if its
                  ``truncation_error`` is small enough.
                  :class:`~mpstab.models.noise.MonteCarloNoiseSampling` takes
                  them one by one.
            noise: a :class:`~mpstab.models.noise.NoiseModel`.
            method: :class:`~mpstab.models.noise.NoiseMPO` or
                :class:`~mpstab.models.noise.MonteCarloNoiseSampling`, with
                the options of that method.
            return_error: also return the estimated error of the value: the
                truncation error of the MPOs and, with
                :class:`~mpstab.models.noise.MonteCarloNoiseSampling`, the
                statistical standard error, in quadrature.

        Returns:
            The noisy expectation value, or ``(value, error)`` with
            ``return_error``. For a list, an array with one value per entry,
            in order, or ``(values, errors)``, two such arrays. The full
            report of each method, with the statistical and truncation errors
            apart, comes from
            :func:`~mpstab.models.noise.noise_mpo.noise_mpo_expectations` and
            :func:`~mpstab.models.noise.mc_noise_estimator.monte_carlo_expectation`.

        Raises:
            ValueError: for an empty list, or a list with an entry that is
                not one observable.
            TypeError: if ``method`` is neither
                :class:`~mpstab.models.noise.NoiseMPO` nor
                :class:`~mpstab.models.noise.MonteCarloNoiseSampling`.

        Example::

            from qibo import gates
            from mpstab import (
                HSMPO,
                DepolarizingError,
                MonteCarloNoiseSampling,
                NoiseModel,
                NoiseMPO,
            )
            from mpstab.models.ansatze import KickedIsing

            hsmpo = HSMPO(KickedIsing(nqubits=4, n_steps=2, theta_h=0.7))
            noise_model = NoiseModel().add(DepolarizingError(1e-3), gates.CNOT)

            # A Pauli string: one value.
            value = hsmpo.noisy_expectation(observable="ZIIZ", noise=noise_model)

            # A dict: one value, 0.5 <ZIIZ> - <IXXI>, here by Monte Carlo
            # sampling, with its error.
            value, error = hsmpo.noisy_expectation(
                observable={"ZIIZ": 0.5, "IXXI": -1.0},
                noise=noise_model,
                method=MonteCarloNoiseSampling(n_samples=2000, seed=1),
                return_error=True,
            )

            # A list: one value and one error per entry, here from one
            # density matrix for all of them.
            values, errors = hsmpo.noisy_expectation(
                observable=["ZIII", "ZZII", {"ZIIZ": 0.5, "IXXI": -1.0}],
                noise=noise_model,
                method=NoiseMPO(split=1.0),
                return_error=True,
            )
            print(values)  # [<ZIII>, <ZZII>, 0.5 <ZIIZ> - <IXXI>]
        """
        if self.frame != "full":
            raise ValueError(
                "noisy_expectation places the noise on the circuit's gates, so it "
                "needs clifford_frame='full'."
            )
        if not isinstance(method, (NoiseMPO, MonteCarloNoiseSampling)):
            raise TypeError(
                f"method={method!r}: use NoiseMPO(...) or MonteCarloNoiseSampling(...)."
            )
        observables, several = observable_list(observable)
        readout_observables = [
            noise.readout_observable(one_observable, self.nqubits)
            for one_observable in observables
        ]
        compiled = compile_noise(self, noise.events(self.ansatz.circuit))
        if isinstance(method, NoiseMPO):
            results = noise_mpo_expectations(
                compiled,
                [terms for _, terms in readout_observables],
                split=method.split,
                error_estimate=method.error_estimate,
            )
        else:
            results = [
                monte_carlo_expectation(
                    compiled,
                    terms,
                    n_samples=method.n_samples,
                    seed=method.seed,
                    target_stderr=method.target_stderr,
                    n_workers=method.n_workers,
                )
                for _, terms in readout_observables
            ]
        values = [
            result.mean + constant
            for result, (constant, _) in zip(results, readout_observables)
        ]
        values = _one_or_array(values, several)
        if return_error:
            errors = [result.total_error for result in results]
            return values, _one_or_array(errors, several)
        return values

    def noisy_gradient(
        self,
        observable: Observables,
        noise,
        return_term_values: bool = False,
        return_value: bool = False,
    ):
        """
        Gradient of :meth:`noisy_expectation` with respect to every gate angle
        and every noise parameter, and the change of the noisy value when any
        single error of ``noise`` is removed: the noisy counterpart of
        :meth:`gradient`.

        One forward pass of the noisy density matrix and one backward pass of
        the observable, both as MPOs capped at :attr:`max_bond_dimension`
        (:func:`~mpstab.models.noise.noise_mpo.noise_gradient`).

        Args:
            observable: what to differentiate, in one of three forms
                (:mod:`mpstab.hamiltonians`):

                - a Pauli string, such as ``"ZZII"``, for the gradient of
                  ``<ZZII>``;
                - a ``{pauli_string: coefficient}`` dict or a qibo
                  ``SymbolicHamiltonian``, for the gradient of the weighted sum
                  of its terms;
                - a list of observables, each in one of the two forms above,
                  such as ``["ZZII", {"ZZII": 0.5, "IXXI": -1.0}]``, for one
                  gradient per entry. They share the forward pass and each has
                  its own backward pass, which is cheaper than one call per
                  observable.
            noise: a :class:`~mpstab.models.noise.NoiseModel`.
            return_term_values: also give the noisy value of each Pauli term
                of the observable, readout errors included
                (:attr:`~mpstab.models.noise.noise_mpo.NoiseGradient.term_values`).
            return_value: also return the noisy expectation value, which the
                two passes compute anyway.

        Returns:
            A :class:`~mpstab.models.noise.noise_mpo.NoiseGradient`, or
            ``(value, gradient)`` with ``return_value``. For a list, a list
            with one gradient per entry, in order, or
            ``(values, gradients)``, with the values as an array. The
            ``gate_derivatives`` of a gradient are keyed by the index of the
            gate in ``ansatz.circuit.queue``, its ``event_derivatives`` and
            ``removal_changes`` by the index of the event in
            ``noise.events(ansatz.circuit)``.

        Raises:
            ValueError: for an empty list, or a list with an entry that is
                not one observable.

        Example::

            from qibo import gates
            from mpstab import HSMPO, DepolarizingError, NoiseModel
            from mpstab.models.ansatze import KickedIsing

            ansatz = KickedIsing(nqubits=4, n_steps=2, theta_h=0.7)
            noise_model = NoiseModel().add(DepolarizingError(1e-3), gates.CNOT)
            hsmpo = HSMPO(ansatz)

            # A Pauli string: one gradient.
            value, gradient = hsmpo.noisy_gradient(
                observable="ZIIZ", noise=noise_model, return_value=True
            )
            # The single error that changes the value most when removed.
            events = noise_model.events(ansatz.circuit)
            changes = gradient.removal_changes
            worst = max(changes, key=lambda event: abs(changes[event]))
            print(value, events[worst], changes[worst])

            # A dict: one gradient, of 0.5 <ZIIZ> - <IXXI>.
            gradient = hsmpo.noisy_gradient(
                observable={"ZIIZ": 0.5, "IXXI": -1.0}, noise=noise_model
            )

            # A list: one gradient per entry, in order.
            gradients = hsmpo.noisy_gradient(
                observable=["ZIII", "ZZII", {"ZIIZ": 0.5, "IXXI": -1.0}],
                noise=noise_model,
            )
            print([gradient.mean for gradient in gradients])
        """
        if self.frame != "full":
            raise ValueError(
                "noisy_gradient places the noise on the circuit's gates, so it "
                "needs clifford_frame='full'."
            )
        observables, several = observable_list(observable)
        readout_observables = [
            noise.readout_observable(one_observable, self.nqubits)
            for one_observable in observables
        ]
        compiled = compile_noise(self, noise.events(self.ansatz.circuit))
        raw_gradients = noise_gradient(
            compiled,
            [terms for _, terms in readout_observables],
            return_term_values=return_term_values,
        )
        gradients = []
        for one_observable, (constant, _), gradient in zip(
            observables, readout_observables, raw_gradients
        ):
            term_values = gradient.term_values
            if return_term_values:
                # Readout maps each Pauli term of the observable to a sum of
                # subterms, whose noisy values the passes gave.
                term_values = {}
                for pauli in pauli_terms(one_observable, self.nqubits)[1]:
                    offset, subterms = noise.readout_observable(
                        {pauli: 1.0}, self.nqubits
                    )
                    term_values[pauli] = offset + sum(
                        coefficient * gradient.term_values[subterm]
                        for subterm, coefficient in subterms.items()
                    )
            gradients.append(
                replace(
                    gradient, mean=gradient.mean + constant, term_values=term_values
                )
            )
        values = _one_or_array([gradient.mean for gradient in gradients], several)
        if not several:
            gradients = gradients[0]
        if return_value:
            return values, gradients
        return gradients

    def _evaluate_terms(self, terms: dict, backpropagated: list, state_mps) -> float:
        """
        ``sum_P c_P <P>`` for ``terms = {P: c_P}``, given each term
        backpropagated as ``(pauli, sign)``, in one sweep of ``state_mps``.
        """
        if not terms:
            return 0.0
        values = self.tn_engine.pauli_expvals(
            state_mps, [pauli for pauli, _ in backpropagated]
        )
        return sum(
            coefficient * np.real(value) * sign
            for coefficient, (_, sign), value in zip(
                terms.values(), backpropagated, values
            )
        )

    def expectation_from_partition(
        self,
        observable: Observable,
        replacement_probability: float,
        replacement_method: str = "closest",
        return_partitions: bool = False,
        light_cone: bool = True,
    ):
        """
        Expectation value on a lower-magic circuit sampled from the ansatz.

        Args:
            observable: a Pauli string or any other format
                :func:`~mpstab.hamiltonians.pauli_terms` accepts.
            replacement_probability: chance of replacing each magic gate with a
                Clifford one.
            replacement_method: ``"closest"`` or ``"random"`` Clifford angle.
            return_partitions: also return the magic gates, the Clifford-only
                circuit, the sampled full circuit and the evolved MPS.
            light_cone: skip the dressed rotations that cannot affect the
                observable (:func:`~mpstab.pauli.pauli_light_cone`). This is exact,
                and with a bond-dimension cap it also spares those rotations'
                truncation error.

        Returns:
            ``(expval, partitions)``, with ``partitions`` ``None`` unless
            ``return_partitions``. The magic gates and Clifford part in it are
            in the Clifford frame used, named under ``"frame"``.
        """
        (magic_gates, clifford_circuit), full_circuit = self._split(
            replacement_probability, replacement_method
        )
        frames = self._frames(magic_gates, clifford_circuit)
        expval, mps, frame = self._light_cone_expectation(
            observable, frames, light_cone
        )

        partitions = (
            {
                "magic_gates": frames[frame][0],
                "only_cliffords": frames[frame][1],
                "full_circuit": full_circuit,
                "mps": mps,
                "frame": frame,
            }
            if return_partitions
            else None
        )
        return expval, partitions

    def _apply_rotations(self, state_mps, rotations, description="evolving MPS"):
        """
        Apply ``(generator, angle)`` rotations to ``state_mps``, in order.

        With :attr:`progress`, a progress bar shows the rotations applied and
        the current bond dimension, once the evolution has taken longer than
        :data:`_PROGRESS_DELAY` seconds.
        """
        for chunk in _progress_chunks(
            rotations,
            lambda: self.tn_engine.bond_dimension(state_mps),
            description,
            enabled=self.progress,
        ):
            self.tn_engine.pauli_rots(state_mps, chunk, self.max_bond_dimension)

    @staticmethod
    def _clifford_subcircuit(clifford_circuit: Circuit, k: int = 0) -> Circuit:
        """The first ``k`` gates of ``clifford_circuit``; all of them if ``k`` is ``None``."""
        queue = clifford_circuit.queue[:k] if k is not None else clifford_circuit.queue
        subcircuit = Circuit(clifford_circuit.nqubits)
        for gate in queue:
            subcircuit.add(gate)
        return subcircuit

    @property
    def n_magic_gates(self) -> int:
        """Number of non-Clifford ("magic") gates in the original AnsatzCircuit as split up by partitionate_circuit."""
        return len(self.magic_gates)

    @property
    def n_clifford_gates(self) -> int:
        """Number of Clifford gates in the precomputed Clifford-only Qibo Circuit."""
        return len(self.clifford_circuit.queue)

    @property
    def n_gates(self) -> int:
        """Total number of (non-measurement) gates in the original AnsatzCircuit."""
        return self.n_magic_gates + self.n_clifford_gates

    @property
    def truncation_fidelity_pure_tn(self) -> float:
        """
        Truncation fidelity of running the whole circuit as a plain MPS, with no
        stabilizer help: the baseline the hybrid representation improves on.
        """
        return self.tn_engine.circuit_truncation_fidelity(
            self.nqubits,
            self.initial_state + self.ansatz.circuit,
            self.max_bond_dimension,
        )

    def truncation_fidelity(
        self,
        replacement_probability: float = 0.0,
        replacement_method: str = "closest",
    ) -> float:
        r"""
        Truncation fidelity of the hybrid MPS,
        :math:`|\langle\Psi_t|\Psi_t\rangle|^2`, which equals the fidelity against
        the untruncated state because :math:`\Psi` is normalised.
        """
        (magic_gates, clifford_circuit), _ = self._split(
            replacement_probability, replacement_method
        )
        mps = self.initial_mps()
        self._apply_rotations(mps, self._dress(magic_gates, clifford_circuit))
        return self.tn_engine.squared_norm(mps)

    def get_parameters(self) -> np.ndarray:
        """The circuit's current parameters."""
        return self.ansatz.circuit.get_parameters()

    def set_parameters(self, parameters: np.ndarray):
        """
        Set the circuit's parameters and re-partition the circuit. The cached
        MPS is rebuilt on its next use, so a training loop that only calls
        :meth:`gradient` never pays for it.
        """
        self.ansatz.circuit.set_parameters(parameters)
        self._partition()
        self.__dict__.pop("original_circuit_mps", None)
        self._stale_mps, self._state_replaced = True, False

    def _replace_state(self, mps):
        """
        Make ``mps``, no longer the circuit's state, the cached MPS that
        :meth:`expectation` measures, until :meth:`set_parameters` or
        :meth:`set_engines` brings the circuit's state back.
        """
        self.original_circuit_mps = mps
        self._stale_mps, self._state_replaced = False, True

    def __getattr__(self, name):
        # Only reached for missing attributes: rebuild the MPS that
        # set_parameters dropped, on first use.
        if name == "original_circuit_mps" and self.__dict__.get("_stale_mps"):
            mps = self.initial_mps()
            self._apply_rotations(mps, self._dressed_rotations(), "building MPS")
            self.original_circuit_mps, self._stale_mps = mps, False
            return mps
        raise AttributeError(
            f"{type(self).__name__!r} object has no attribute {name!r}"
        )

    def minimize_expectation(
        self,
        observable: Observable,
        method: str = "dmrg",
        bond_dims: Union[int, list] = None,
        cutoff: float = DMRG_CUTOFF,
        tol: float = DMRG_TOLERANCE,
        max_sweeps: int = DMRG_MAX_SWEEPS,
        verbosity: int = 1,
    ):
        """
        Minimize an observable over MPS tensors with DMRG, starting from the
        cached MPS. The optimized state replaces it, and :meth:`expectation`
        measures it from then on.

        Args:
            observable: the Hamiltonian to minimize, one observable: a Pauli
                string, a ``{pauli_string: coefficient}`` dict or a qibo
                ``SymbolicHamiltonian``. A list is several observables, which
                DMRG cannot minimize together.
            method: only ``"dmrg"`` is implemented.
            bond_dims: max bond dimension per sweep, or one value for all.
            cutoff: SVD truncation cutoff.
            tol: energy convergence tolerance.
            max_sweeps: maximum number of sweeps.
            verbosity: DMRG verbosity, 0 to 2.

        Returns:
            A dict with ``ground_state``, ``energy``, ``converged``,
            ``num_sweeps`` and ``energy_history``.

        Raises:
            NotImplementedError: with a tensor-network engine that does not
                implement :meth:`~mpstab.engines.TensorNetworkEngine.minimize_energy`.
        """
        if method.lower() != "dmrg":
            raise ValueError(f"Unknown method {method!r}, expected 'dmrg'.")

        return minimize_expectation_dmrg(
            self,
            observable=observable,
            bond_dims=bond_dims,
            cutoff=cutoff,
            tol=tol,
            max_sweeps=max_sweeps,
            verbosity=verbosity,
        )


#: Bond-dimension cap of the trial runs ``clifford_frame="auto"`` compares.
_FRAME_TRIAL_BOND = 16

#: Fidelity difference below which two Clifford frames count as equally exact.
_FRAME_TOLERANCE = 1e-9

#: Discarded weight below which a capped trial counts as the exact result.
_EXACT_TOLERANCE = 1e-12

#: Rounds a race of trial runs takes, each advancing every frame by this
#: fraction of its rotations.
_RACE_STEPS = 64


def _one_or_array(results: list, several: bool):
    """
    The results of a list of observables as an array, or the only result of
    one observable.
    """
    return np.array(results) if several else results[0]


def _localize_cliffords(magic_gates, clifford_circuit):
    """
    Move the two-qubit Clifford gates of a partition out of the tableau.

    CZ, CNOT, CY and SWAP become one-qubit Clifford gates, which stay in the
    Clifford part, and ``RZZ(-pi/2)`` rotations, which join the magic gates:
    ``CZ = (S x S) RZZ(-pi/2)`` up to a global phase, and CNOT, CY and SWAP are
    CZ conjugated by one-qubit Clifford gates. The circuit is unchanged up to a
    global phase, and every dressed rotation keeps its support, so the MPS
    evolves like the plain circuit's state. Other multi-qubit Clifford gates
    stay in the tableau.

    Args:
        magic_gates: ``(breakpoint, gate)`` pairs in circuit order, breakpoints
            non-decreasing, as :meth:`~mpstab.models.ansatze.Ansatz.partitionate_circuit`
            returns them.
        clifford_circuit: the Clifford part.

    Returns:
        ``(magic_gates, clifford_circuit)`` of the same circuit. The new
        rotations are not trainable, so the circuit parameters are unchanged.

    Raises:
        ValueError: if the breakpoints decrease.
    """
    queue = clifford_circuit.queue
    new_clifford = Circuit(clifford_circuit.nqubits)
    new_magic = []
    made = {}  # (kind, qubits) -> gate: identical fixed gates are built once
    k = 0
    for index in range(len(queue) + 1):
        while k < len(magic_gates) and magic_gates[k][0] == index:
            new_magic.append((len(new_clifford.queue), magic_gates[k][1]))
            k += 1
        if index == len(queue):
            break
        for gate in _local_form(queue[index], made):
            if gate.name == "rzz":
                new_magic.append((len(new_clifford.queue), gate))
            else:
                new_clifford.add(gate)
    if k != len(magic_gates):
        raise ValueError("The magic gates' breakpoints must be non-decreasing.")
    return new_magic, new_clifford


def _local_form(gate, made: dict) -> list:
    """``gate`` as one-qubit Clifford gates and ``RZZ(-pi/2)`` rotations, up to a
    global phase, if it is a CZ, CNOT, CY or SWAP; ``[gate]`` otherwise. The
    new gates hold no parameter to train, so one object per kind and qubits,
    kept in ``made``, serves every occurrence."""
    if gate.name not in ("cz", "cx", "cy", "swap"):
        return [gate]
    return _local_gates(gate.name, *gate.qubits, made)


def _local_gates(name: str, a: int, b: int, made: dict) -> list:
    def one(kind, *qubits):
        key = (kind, qubits)
        if key not in made:
            made[key] = (
                gates.RZZ(*qubits, -np.pi / 2, trainable=False)
                if kind == "rzz"
                else getattr(gates, kind)(*qubits)
            )
        return made[key]

    if name == "cz":
        return [one("S", a), one("S", b), one("rzz", a, b)]
    if name == "cx":
        return [one("H", b), *_local_gates("cz", a, b, made), one("H", b)]
    if name == "cy":
        return [one("SDG", b), *_local_gates("cx", a, b, made), one("S", b)]
    return [  # swap
        *_local_gates("cx", a, b, made),
        *_local_gates("cx", b, a, made),
        *_local_gates("cx", a, b, made),
    ]


def _engine(engine, base: type, default: type):
    """``engine``, or a ``default()`` one if ``None``; it must be a ``base``."""
    if engine is None:
        return default()
    if not isinstance(engine, base):
        raise ValueError(f"{engine} is not a {base.__name__}.")
    return engine


#: Seconds an evolution must run before its progress bar appears.
_PROGRESS_DELAY = 1.0


def _progress_chunks(
    rotations,
    bond,
    description: str,
    enabled: bool = True,
    delay: float = _PROGRESS_DELAY,
):
    """
    Split ``rotations`` into consecutive chunks for an engine to apply at once,
    drawing a progress bar once they have run for ``delay`` seconds
    (:data:`_PROGRESS_DELAY` by default), with the bond dimension ``bond()``
    returns when it is not ``None``. Without the bar, everything is one chunk.
    """
    rotations = list(rotations)
    if not enabled or not rotations:
        if rotations:
            yield rotations
        return
    every = max(1, len(rotations) // 200)  # refresh chi ~200 times at most
    with tqdm(
        total=len(rotations),
        desc=description,
        unit="rot",
        delay=delay,
        ascii=" ━",
        colour="green",
        bar_format="{desc} {bar} {n_fmt}/{total_fmt} rotations "
        "{rate_fmt} eta {remaining}{postfix}",
        leave=True,
    ) as bar:
        for start in range(0, len(rotations), every):
            chunk = rotations[start : start + every]
            yield chunk
            chi = bond()
            if chi is not None:
                bar.set_postfix_str(f"chi={chi}", refresh=False)
            bar.update(len(chunk))
