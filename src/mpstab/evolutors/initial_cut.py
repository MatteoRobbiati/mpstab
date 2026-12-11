"""
The initial-cut check of :meth:`~mpstab.evolutors.hqsmpo.HQSMPO.recipe`:
would preparing the state after the first ``k0`` light-cone rotations, instead
of running them, make the recipe's cut cheaper? Estimates only: nothing runs
on a device, and the verdict does not change.

For each ``k0`` the state ``|psi_{k0}>`` of the rotations ``[0:k0)`` of the
head's light cone is evolved as an MPS in the Clifford frame, and each bond
keeps the fewest Schmidt values that leave at most
``discarded_weight / (n - 1)`` out. The device then needs ``|psi_{k0}>``
followed by the head rotations ``[k0:k)``, in one of these modes:

- ``"product"``, if every bond keeps one value: the state is prepared by
  one-qubit rotations and the synthesis knows it, as for ``initial_state``;
- ``"exact_load"``: the MPS is loaded exactly, at the Iten et al. lower bound
  of :func:`iso_cnots` per bond, and the rest synthesised for an unknown
  input;
- ``"sampled"`` (experimental): ``|psi_{k0}><psi_{k0}|`` written as a
  quasi-probability over product states, with a variance factor
  ``prod_b (2 (sum_i s_i)**2 - 1)**2`` over the Schmidt values ``s_i`` of each
  bond (:func:`quasi_probability_factor`), exact for disjoint pairs and a
  heuristic otherwise; the rest is synthesised for an unknown input.

The truncation biases the value by at most ``2 sqrt(w)`` for a discarded
weight ``w``. Each mode is priced with the gate count, as
``CutScore.gate_count_log_shots`` is, against the head of the cut without an
initial cut.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np

from mpstab.qpu.synthesis import resolve_synthesis
from mpstab.qpu.synthesis.utils import count_two_qubit_gates

#: The bond dimension at which the MPS of ``|psi_{k0}>`` is capped; a bond at
#: the cap makes ``"exact_load"`` a lower bound.
STATE_CAP = 256


@dataclass(frozen=True)
class InitialCutMode:
    """
    One way to start the head at ``k0``, priced.

    Attributes:
        name: ``"product"``, ``"exact_load"`` or ``"sampled"``.
        n_two_qubit_gates: two-qubit gates the device runs: the load, then
            the head rotations ``[k0:k)``.
        variance: single-shot variance of the tail, times the
            quasi-probability factor for ``"sampled"``.
        bias: ``2 sqrt(w)`` for the discarded weight ``w``.
        log_shots: ``ln N_shots`` with the gate-count damping.
        shot_ratio: ``N_shots`` over that of the cut without an initial cut;
            below 1 the mode pays.
    """

    name: str
    n_two_qubit_gates: int
    variance: float
    bias: float
    log_shots: float
    shot_ratio: float


@dataclass(frozen=True)
class InitialCutRow:
    """
    The check at one initial cut ``k0``.

    Attributes:
        cut: the recipe's cut ``k`` it was checked at.
        initial_cut: ``k0``, an index into the dressed rotations.
        bond_dimensions: Schmidt values kept per bond of ``|psi_{k0}>``.
        discarded_weight: the weight they leave out, summed over the bonds.
        head_gates: two-qubit gates of the recipe's head, no initial cut.
        rest_gates_zero: of the head rotations ``[k0:k)`` synthesised from
            ``|0...0>``.
        rest_gates_unknown: of the same, synthesised for an unknown input
            (``state_aware=False``).
        modes: the priced :class:`InitialCutMode` entries.
    """

    cut: int
    initial_cut: int
    bond_dimensions: tuple
    discarded_weight: float
    head_gates: int
    rest_gates_zero: int
    rest_gates_unknown: int
    modes: tuple

    @property
    def lost_zero_gates(self) -> int:
        """Two-qubit gates the rest costs for not knowing its input is ``|0>``."""
        return self.rest_gates_unknown - self.rest_gates_zero

    @property
    def pays(self) -> bool:
        """Whether a mode needs fewer shots than the cut without it."""
        return any(mode.shot_ratio < 1 for mode in self.modes)


def iso_cnots(bond_dimension: int) -> int:
    """
    The Iten et al. lower bound on the CNOTs of an isometry from ``m`` to
    ``m + 1`` qubits, ``ceil((4**(m+1) - 4**m - 3m - 3) / 4)``, with
    ``m = ceil(log2 bond_dimension)``: the cost of loading one bond of an
    MPS. 0 for a bond of dimension 1.
    """
    if bond_dimension <= 1:
        return 0
    m = math.ceil(math.log2(bond_dimension))
    return math.ceil((4 ** (m + 1) - 4**m - 3 * m - 3) / 4)


def schmidt_spectra(sites) -> list:
    """
    The normalised Schmidt values of an MPS across each bond, from its
    ``(left, phys, right)`` site arrays: entry ``b`` is the cut between
    qubits ``b`` and ``b + 1``.
    """
    sites = [np.asarray(site) for site in sites]
    for i in range(len(sites) - 1):
        left, phys, right = sites[i].shape
        q, r = np.linalg.qr(sites[i].reshape(left * phys, right))
        sites[i] = q.reshape(left, phys, -1)
        sites[i + 1] = np.tensordot(r, sites[i + 1], axes=(1, 0))
    spectra = [None] * (len(sites) - 1)
    for i in range(len(sites) - 1, 0, -1):
        left, phys, right = sites[i].shape
        u, s, vh = np.linalg.svd(
            sites[i].reshape(left, phys * right), full_matrices=False
        )
        spectra[i - 1] = s / np.linalg.norm(s)
        sites[i] = vh.reshape(-1, phys, right)
        sites[i - 1] = np.tensordot(sites[i - 1], u * s, axes=(2, 0))
    return spectra


def kept_values(spectrum, max_discarded: float) -> int:
    """The fewest leading Schmidt values that leave out at most ``max_discarded``."""
    weights = np.asarray(spectrum) ** 2
    tails = np.concatenate([np.cumsum(weights[::-1])[::-1], [0.0]])
    return int(np.argmax(tails <= max_discarded)) or 1


def quasi_probability_factor(spectra) -> float:
    """
    ``prod_b (2 (sum_i s_i)**2 - 1)**2``: the variance factor of sampling a
    pure state as a quasi-probability over product states, bond by bond
    (``2 (sum_i s_i)**2 - 1`` is the robustness of entanglement of a pure
    state with Schmidt values ``s_i``).
    """
    return float(np.prod([(2 * np.sum(s) ** 2 - 1) ** 2 for s in spectra]))


def commutation_layer_ends(generators, count: int) -> tuple:
    """
    The initial cuts at the first ``count`` commutation layers of
    ``generators``: a string's layer is one after the latest layer of an
    earlier string it anticommutes with, and the cut of layer ``L`` is one
    past the last string of a layer up to ``L``, as an exclusive position.
    """
    layers = []
    for position, generator in enumerate(generators):
        layers.append(
            1
            + max(
                (
                    layers[earlier]
                    for earlier in range(position)
                    if _anticommute(generator, generators[earlier])
                ),
                default=0,
            )
        )
    ends = set()
    for layer in range(1, count + 1):
        positions = [p for p, value in enumerate(layers) if value <= layer]
        if positions:
            ends.add(max(positions) + 1)
    return tuple(sorted(ends))


def initial_cut_rows(
    model,
    score,
    light_cone,
    pricing,
    epsilon: float,
    initial_cuts=None,
    discarded_weight: float = 1e-3,
    experimental: bool = False,
) -> tuple:
    """
    The :class:`InitialCutRow` of each ``k0`` in ``initial_cuts`` at the cut
    of ``score``, a :class:`~mpstab.evolutors.recipe.CutScore`.

    Args:
        model: the :class:`~mpstab.evolutors.hqsmpo.HQSMPO`.
        score: the recipe's priced cut.
        light_cone: the indices of the dressed rotations in the light cone.
        pricing: the recipe's pricing; its gamma and mitigation are used.
        epsilon: the target accuracy.
        initial_cuts: the ``k0`` to check; ``None`` takes the first three
            commutation layers of the light-cone rotations
            (:func:`commutation_layer_ends`).
        discarded_weight: the weight the MPS of ``|psi_{k0}>`` may leave out.
        experimental: also price ``"sampled"``.
    """
    dressed = model._dressed_rotations()
    cone = [index for index in light_cone if index < score.cut]
    if initial_cuts is None:
        ends = commutation_layer_ends([dressed[index][0] for index in cone], 3)
        initial_cuts = [cone[end - 1] + 1 for end in ends if end < len(cone)]
    syntheses = model.head_synthesis
    if not isinstance(syntheses, (list, tuple)):
        syntheses = [syntheses]
    syntheses = [resolve_synthesis(synthesis) for synthesis in syntheses]
    budget = epsilon - score.tail_bias - score.string_bias
    baseline = _log_shots(score.tail_variance, score.n_two_qubit_gates, pricing, budget)
    rows = []
    for k0 in initial_cuts:
        if not 0 < k0 <= score.cut:
            continue
        before = [dressed[index] for index in cone if index < k0]
        rest = [dressed[index] for index in cone if index >= k0]
        state = model.tn_engine.build_circuit_mps(
            n=model.nqubits,
            initial_state_circuit=model.initial_state,
            max_bond_dimension=STATE_CAP,
        )
        model.tn_engine.pauli_rots(state, before, STATE_CAP)
        spectra = schmidt_spectra(model.tn_engine.site_arrays(state)[0])
        per_bond = discarded_weight / max(model.nqubits - 1, 1)
        kept = [kept_values(spectrum, per_bond) for spectrum in spectra]
        discarded = float(
            sum(np.sum(np.asarray(s[k:]) ** 2) for s, k in zip(spectra, kept))
        )
        bias = 2 * math.sqrt(discarded)
        zero = _two_qubit_gates(syntheses, rest, model.nqubits, state_aware=True)
        unknown = _two_qubit_gates(syntheses, rest, model.nqubits, state_aware=False)
        modes = []

        def mode(name, gates, variance):
            log_shots = _log_shots(variance, gates, pricing, budget - bias)
            modes.append(
                InitialCutMode(
                    name=name,
                    n_two_qubit_gates=int(gates),
                    variance=float(variance),
                    bias=bias,
                    log_shots=log_shots,
                    shot_ratio=float(np.exp(min(log_shots - baseline, 700.0))),
                )
            )

        if max(kept) == 1:
            prepare, _ = model.product_state_after(before)
            known = _two_qubit_gates(
                syntheses, list(prepare) + rest, model.nqubits, state_aware=True
            )
            mode("product", known, score.tail_variance)
        mode(
            "exact_load",
            sum(iso_cnots(k) for k in kept) + unknown,
            score.tail_variance,
        )
        if experimental:
            factor = quasi_probability_factor(
                [s[:k] / np.linalg.norm(s[:k]) for s, k in zip(spectra, kept)]
            )
            mode("sampled", unknown, score.tail_variance * factor)
        rows.append(
            InitialCutRow(
                cut=score.cut,
                initial_cut=int(k0),
                bond_dimensions=tuple(kept),
                discarded_weight=discarded,
                head_gates=score.n_two_qubit_gates,
                rest_gates_zero=zero,
                rest_gates_unknown=unknown,
                modes=tuple(modes),
            )
        )
    return tuple(rows)


def _log_shots(variance, n_two_qubit_gates, pricing, budget) -> float:
    """``ln(Var m(exp(-gamma N_2q)) / budget**2)``; ``inf`` without a budget."""
    if budget <= 0:
        return float("inf")
    return float(
        np.log(variance)
        + pricing.mitigation.log_factor(-pricing.gamma * n_two_qubit_gates)
        - 2 * np.log(budget)
    )


def _two_qubit_gates(syntheses, rotations, nqubits, state_aware) -> int:
    """The fewest two-qubit gates any of ``syntheses`` puts ``rotations`` in."""
    if not rotations:
        return 0
    best = None
    for synthesis in syntheses:
        if hasattr(synthesis, "state_aware"):
            synthesis = dataclasses.replace(synthesis, state_aware=state_aware)
        head, _ = synthesis.synthesize(
            [pauli for pauli, _ in rotations],
            [angle for _, angle in rotations],
            nqubits,
        )
        gates = count_two_qubit_gates(head)
        best = gates if best is None else min(best, gates)
    return best


def _anticommute(first: str, second: str) -> bool:
    clashes = sum(1 for a, b in zip(first, second) if a != "I" and b != "I" and a != b)
    return clashes % 2 == 1
