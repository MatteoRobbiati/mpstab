Hardware Resynthesis with rustiq
=================================

``HQSMPO`` can resynthesize its dressed Pauli rotations into a circuit
made of hardware-native gates, using the low-level `rustiq
<https://github.com/smartiel/rustiq>`_ Pauli-network synthesis API. This is
the circuit you would actually run on a real device; it is never used for the
classical expectation value, which always applies the exact rotations (to the
state MPS, or -- for this feature -- to a statevector for verification).

Install the optional dependency (not on PyPI: it is built from source and needs a Rust toolchain)::

    pip install git+https://github.com/smartiel/rustiq.git

Why "foldable"?
---------------

``rustiq.pauli_network_synthesis`` with ``fix_clifford=False`` returns a
Clifford skeleton into which the rotations are placed: the circuit implements
the target **up to a trailing Clifford**, the inverse of the skeleton's own
Clifford. That **pure-Clifford** residual is reabsorbed *exactly* into an
observable with a Clifford simulator (``stim``, via ``StimEngine``) -- no
dense matrices, no tensor-network truncation:

.. code-block:: python

    target = residual . head             # residual applied last
    <target|O|target> = <head 0| residual^dagger . O . residual | head 0>

so only ``head`` -- the hardware-native circuit -- needs to actually run.
``RustiqSynthesis(nshuffles=k)`` lets rustiq try ``k`` qubit orderings.

Basic usage
-----------

.. code-block:: python

    from mpstab import HQSMPO
    from mpstab.models.ansatze import HardwareEfficient

    ansatz = HardwareEfficient(nqubits=6, nlayers=2)
    hs = HQSMPO(ansatz, head_synthesis="rustiq")

    # Resynthesize ALL dressed rotations into a hardware-native circuit, and
    # measure it with a finite shot budget -- there is no exact route.
    result = hs.expectation_at_cut("Z" * 6, cut_index=len(hs.magic_gates), n_shots=20000)

    # The actual hardware-native circuit that gets run:
    resynth = hs.resynthesize_head(cut_index=len(hs.magic_gates))
    head_circuit = resynth.circuit

Partial cuts: gate-count profiling
-----------------------------------

Resynthesizing only a prefix of the dressed rotations (``cut_index <
len(magic_gates)``) is useful for gate-count profiling -- e.g. to see how
resynthesis cost grows as more of the circuit is included:

.. code-block:: python

    for cut in range(0, len(hs.magic_gates) + 1, 5):
        resynth = hs.resynthesize_head(cut)
        print(resynth.n_gates, resynth.n_two_qubit_gates)

A partial cut leaves a pure-Clifford residual (``resynth.residual_circuit``, a
qibo circuit; ``hs.stab_engine.is_identity(resynth.residual_circuit)`` tells
whether it is trivial): the
``"pauli"`` route of :meth:`~mpstab.evolutors.hqsmpo.HQSMPO.expectation_at_cut`
folds it into the sampled Pauli terms automatically before grouping (see the
module docstring of :mod:`mpstab.evolutors.hqsmpo`); the ``"shadows"``
route takes a ``tail_handling`` option
(``ClassicalShadows(tail_handling="fold")``, or ``tail_handling="fold"`` next to
``method="shadows"``):
``"append_to_head_circuit"`` (default) runs the residual as extra gates, while
``"fold"`` conjugates the Clifford-backpropagated observable and every tail
generator through it, so the
device runs the head alone. ``"fold"`` is exact and keeps the tail an MPO, but
the residual spreads Pauli weight, which can raise the shadow variance by
orders of magnitude -- compare ``shadow_variance_from_mpo`` of the two tail
operators against the residual's two-qubit gate count before choosing. Rotations left out of the resynthesis entirely are
still non-Clifford and get folded approximately into the tail MPO -- see
:doc:`../fidelity_and_approximation` and ``HQSMPO.tail_truncation``.
