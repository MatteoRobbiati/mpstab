r"""
Exact contraction of an HSMPO's light cone, with cotengra.

An :class:`~mpstab.evolutors.hsmpo.HSMPO` writes the expectation of a Pauli
string ``P`` on its circuit as

.. math::

    \langle P \rangle = s \, \langle \psi_0 | R_1^\dagger \cdots R_K^\dagger
    \, P' \, R_K \cdots R_1 | \psi_0 \rangle,
    \qquad R_k = \cos(\theta_k/2) - i \sin(\theta_k/2) G_k,

where the stabilizers engine has absorbed the Clifford gates: ``P'`` is ``P``
backpropagated through them, with sign ``s``, the ``R_k`` are the dressed
rotations of the magic gates, and ``|psi_0>`` is the product initial state.
Only the rotations in the light cone of ``P'``
(:func:`~mpstab.pauli.pauli_light_cone`) can change the value, so the others
are left out.

Instead of applying the rotations one by one to a truncated MPS, this module
writes the whole sandwich as one tensor network and contracts it exactly:

- each rotation is a sum of two Pauli strings, ``cos(theta/2) I - i
  sin(theta/2) G``, so it becomes one index of dimension two shared by a weight
  vector ``(cos, -i sin)`` and one ``2 x 2 x 2`` tensor ``(I, G_q)`` on every
  qubit ``q`` its generator acts on, a *hyperedge*. The ket side and the bra
  side each have their own hyperedge per rotation;
- the Clifford gates are not in the network at all: the frame has already
  absorbed them, which is what makes the network smaller than the plain
  circuit's (on a 6x10 honeycomb kicked Ising circuit, six cycles, contraction
  width 27 instead of 33, 64 times less memory);
- qubits that neither ``P'`` nor any kept rotation touches give
  ``<psi_0|psi_0> = 1`` on their own and are left out.

cotengra (:func:`plan_contraction`) searches the contraction order and slices
the network so that no intermediate tensor exceeds
:data:`EXACT_CONTRACTION_MEMORY_BUDGET_BYTES`. The cost of the contraction is
then set by the light cone's cross-section, not by an MPS bond dimension: it
pays off for local observables at moderate depth, on any qubit geometry, and
stops being affordable once the cone grows wide and deep.

The contraction runs on numpy in double precision, whatever the backend of the
HSMPO's tensor-network engine.
"""

import functools
import importlib.util
import time
from collections.abc import Sequence

import cotengra
import numpy as np
from quimb.tensor import Tensor, TensorNetwork

from mpstab.pauli import PAULI_MATRICES

#: Largest intermediate tensor an exact contraction may hold, in bytes: the
#: network is sliced until every intermediate fits. 2 GiB is ``2**27``
#: complex128 entries; a pairwise contraction holds its two inputs and its
#: output at once, so peak memory can reach a few times this. Read at each
#: call: raise it on a machine with more memory, for fewer slices.
EXACT_CONTRACTION_MEMORY_BUDGET_BYTES = 2**31

#: Floating-point operations (cotengra's ``total_flops``, all slices together)
#: up to which ``method="auto"`` contracts exactly, read at each call. ``1e11``
#: is about a minute on one laptop core.
EXACT_CONTRACTION_FLOP_BUDGET = 1e11

#: Flops up to which the greedy order is contracted as it is: below them the
#: hyper-optimizer search, which takes seconds, would cost more than it saves.
_SEARCH_FROM_FLOPS = 1e9

#: Floating-point operations per second the order search assumes a
#: contraction runs at: it stops once it has spent as long as contracting along
#: the best order found so far would take.
_SEARCH_RATE = 1e9

#: Most contraction orders tried per search.
_SEARCH_REPEATS = 128

#: The order-finding methods cotengra tries; kahypar finds better orders and
#: joins them when it is installed.
_SEARCH_METHODS = ("greedy", "labels") + (
    ("kahypar",) if importlib.util.find_spec("kahypar") is not None else ()
)


def _slice_target() -> int:
    """Entries an intermediate tensor may hold under the memory budget."""
    return EXACT_CONTRACTION_MEMORY_BUDGET_BYTES // np.dtype(np.complex128).itemsize


class _ProportionalSearch(cotengra.HyperOptimizer):
    """
    A cotengra hyper-optimizer that tries one order at a time and stops once
    it has spent as long as contracting along the best order found would take
    (at ``_SEARCH_RATE``), after ``max_seconds``, or after ``_SEARCH_REPEATS``
    orders, whichever comes first. Small networks get a few orders, large
    ones up to the limits.
    """

    def __init__(self, max_seconds: float = np.inf, **kwargs):
        super().__init__(max_repeats=1, **kwargs)
        self.max_seconds = max_seconds

    def search(self, inputs, output, size_dict):
        start = time.perf_counter()
        while True:
            tree = super().search(inputs, output, size_dict)
            elapsed = time.perf_counter() - start
            if (
                elapsed > min(tree.total_flops() / _SEARCH_RATE, self.max_seconds)
                or len(self.scores) >= _SEARCH_REPEATS
            ):
                return tree


class _ReusableProportionalSearch(cotengra.ReusableHyperOptimizer):
    """
    :class:`_ProportionalSearch` that remembers each network structure's
    order. Set :attr:`max_seconds` before each search.
    """

    max_seconds = np.inf

    def _get_suboptimizer(self):
        return _ProportionalSearch(self.max_seconds, **self._suboptimizer_kwargs)


@functools.cache
def _search(slice_target: int) -> _ReusableProportionalSearch:
    """
    The order search for intermediates of at most ``slice_target`` entries,
    shared by every HSMPO: it remembers the order of each network structure it
    has seen, so new angles on the same circuit reuse it.
    """
    return _ReusableProportionalSearch(
        methods=list(_SEARCH_METHODS),
        minimize="flops",
        slicing_reconf_opts={"target_size": slice_target},
        parallel=False,
        progbar=False,
    )


def light_cone_network(
    rotations: Sequence[tuple[str, float]],
    pauli: str,
    initial_vectors: Sequence[np.ndarray],
) -> TensorNetwork:
    """
    The tensor network of ``<psi_0| R_1^dag ... R_K^dag P R_K ... R_1 |psi_0>``,
    simplified and ready to contract to a scalar.

    Args:
        rotations: the dressed ``(generator, angle)`` rotations
            ``R = exp(-i angle/2 generator)``, in the order they are applied.
            Pass only those in the light cone of ``pauli``: any other would
            only make the network larger.
        pauli: the Pauli string measured, after the Clifford backpropagation.
        initial_vectors: the one-qubit state of each qubit in the product
            initial state, normalized.

    Returns:
        A quimb ``TensorNetwork`` with no open index. Each rotation is a
        hyperedge of dimension two on each side (see the module docstring),
        and quimb's exact simplifications have already been applied.
    """
    qubits = sorted(
        {q for q, letter in enumerate(pauli) if letter != "I"}
        | {
            q
            for generator, _ in rotations
            for q, letter in enumerate(generator)
            if letter != "I"
        }
    )
    tensors, wire, count = [], {}, [0]

    def advance(qubit):
        count[0] += 1
        wire[qubit] = f"q{qubit}_{count[0]}"
        return wire[qubit]

    for q in qubits:
        tensors.append(Tensor(np.asarray(initial_vectors[q], complex), (advance(q),)))

    def rotation(generator, angle, hyperedge, dagger):
        sign = 1 if dagger else -1
        weights = np.array([np.cos(angle / 2), sign * 1j * np.sin(angle / 2)])
        tensors.append(Tensor(weights, (hyperedge,)))
        for q, letter in enumerate(generator):
            if letter != "I":
                previous = wire[q]
                branches = np.stack([PAULI_MATRICES["I"], PAULI_MATRICES[letter]])
                tensors.append(Tensor(branches, (hyperedge, advance(q), previous)))

    for k, (generator, angle) in enumerate(rotations):
        rotation(generator, float(angle), f"ket{k}", dagger=False)
    for q, letter in enumerate(pauli):
        if letter != "I":
            previous = wire[q]
            tensors.append(Tensor(PAULI_MATRICES[letter], (advance(q), previous)))
    for k in reversed(range(len(rotations))):
        generator, angle = rotations[k]
        rotation(generator, float(angle), f"bra{k}", dagger=True)
    for q in qubits:
        tensors.append(
            Tensor(np.conj(np.asarray(initial_vectors[q], complex)), (wire[q],))
        )

    if not tensors:  # the identity: <psi_0|psi_0> = 1
        tensors.append(Tensor(np.array(1.0, dtype=complex)))
    network = TensorNetwork(tensors)
    # Exact simplifications: antidiagonal gauging, diagonal and column
    # reduction, and rank reduction. Split simplification ("S") is left out: it
    # costs more than the rest together on small networks and narrows none of
    # the ones tried.
    network.full_simplify_("ADCR", output_inds=())
    return network


def plan_contraction(network: TensorNetwork, flop_budget: float | None = None):
    """
    A contraction order for ``network``, sliced so that no intermediate tensor
    exceeds :data:`EXACT_CONTRACTION_MEMORY_BUDGET_BYTES`.

    The greedy order comes first, in milliseconds. If it costs at most
    ``_SEARCH_FROM_FLOPS`` it is the answer. Otherwise cotengra's
    hyper-optimizer searches for a cheaper order, often orders of magnitude
    cheaper, and the cheaper of the two is returned. The search stops once it
    has spent as long as contracting along its best order would take, or after
    ``_SEARCH_REPEATS`` orders, and remembers its result for networks of the
    same structure.

    Args:
        network: a network from :func:`light_cone_network`.
        flop_budget: if given, also stop the search after as long as a
            contraction of ``flop_budget`` flops would take: the caller will
            not contract anything more expensive, so searching longer cannot
            pay off.

    Returns:
        A cotengra ``ContractionTree``; ``tree.total_flops()`` is its cost over
        all slices and ``tree.contraction_width()`` the ``log2`` size of its
        largest intermediate.
    """
    target = _slice_target()
    greedy = network.contraction_tree(optimize="greedy", output_inds=())
    if greedy.max_size() > target:
        greedy = greedy.slice(target_size=target)
    if greedy.total_flops() <= _SEARCH_FROM_FLOPS:
        return greedy
    search = _search(target)
    search.max_seconds = np.inf if flop_budget is None else flop_budget / _SEARCH_RATE
    searched = network.contraction_tree(optimize=search, output_inds=())
    return min(greedy, searched, key=lambda tree: tree.total_flops())


def contract(network: TensorNetwork, tree) -> complex:
    """Contract ``network`` to a scalar along ``tree``, one slice at a time."""
    return complex(network.contract(all, optimize=tree, output_inds=()))


def product_state_vectors(nqubits: int, gate_matrices) -> list:
    """
    The one-qubit vectors of a product state prepared from ``|0...0>``.

    Args:
        nqubits: number of qubits.
        gate_matrices: ``(qubit, 2 x 2 matrix)`` of each one-qubit gate, in
            the order applied.
    """
    vectors = [np.array([1.0, 0.0], dtype=complex) for _ in range(nqubits)]
    for qubit, matrix in gate_matrices:
        vectors[qubit] = matrix @ vectors[qubit]
    return vectors
