Head Synthesis by Clifford Extraction
=====================================

``HQSMPO`` splits a circuit into a *head*, run on the device, and a
*tail*, folded classically into the observable. The head is a list of dressed
Pauli rotations, and has to become a circuit. This page explains the
``"extraction"`` synthesis, which needs no extra dependency and can be told
the connectivity of the device.

The problem
-----------

A dressed rotation is ``exp(-i theta P / 2)`` with ``P`` a Pauli string, for
instance ``Z Z X I``. A device only rotates single qubits, so the string has
to be brought onto one qubit first.

The textbook circuit does it in three steps:

1. single-qubit gates turn every letter of ``P`` into ``Z``;
2. a chain of CNOTs collects the parity of the support on one qubit: each CNOT
   removes one site, so a string of weight ``w`` needs ``w - 1`` of them;
3. an ``RZ(theta)`` on that qubit, then steps 2 and 1 **undone**.

The undoing costs another ``w - 1`` CNOTs, for every rotation.

The idea: do not undo
---------------------

The gates of steps 1 and 2 are Clifford gates. A Clifford gate can be moved
past a Pauli rotation: the rotation stays a Pauli rotation, only its string
changes. So instead of undoing them, we leave them where they are and
**update the strings of the rotations still to come**.

.. code-block:: text

    textbook      V1  RZ  V1^-1   V2  RZ  V2^-1   V3  RZ  V3^-1
    extraction    V1  RZ          V2' RZ          V3' RZ           (V1 V2' V3')^-1

    V  = the Clifford that brings a string onto one qubit
    V' = the same, for the string as changed by the Cliffords before it

What is left at the end is one accumulated Clifford: the *residual*. It is
never run. A Clifford turns a Pauli observable into another Pauli observable,
so the residual is absorbed classically into what is measured, exactly as the
Clifford part of the original circuit is.

This is the idea of QuCLEAR (Liu et al., `arXiv:2408.13316
<https://arxiv.org/abs/2408.13316>`_): Clifford *extraction* (push them to the
end) and *absorption* (handle them classically).

Which CNOTs
-----------

Bringing a string of weight ``w`` onto one qubit takes ``w - 1`` two-qubit
gates, but there are many ways to choose them, and each choice changes the
coming strings differently. A good choice makes them lighter, a bad one
heavier. This choice is the whole difference between a short head and a long
one.

The gates are *controlled Paulis* ``C(A, B) = (I + A_a)/2 + (I - A_a)/2 B_b``,
nine per pair of qubits (the CNOT is ``C(Z, X)``, the CZ ``C(Z, Z)``): up to
single-qubit gates every one is a CNOT, but each changes the coming strings
differently. The rule is greedy and looks at all the rotations at once:

- the **front** is every rotation that commutes with all the earlier ones
  still to place, so any of them could be placed now. A rotation of weight one
  is placed as soon as it is in the front;
- otherwise the gate taken is the one that lowers the total weight of the front
  most, the rotations after the front weighing in, discounted. One gate often
  lowers several strings at once: a layer of commuting rotations is brought
  down together, as the original circuit would, rather than one string at a
  time;
- when no gate lowers the front, the lightest rotation of the front is brought
  down to one qubit on its own;
- with a device connectivity, a gate is charged the SWAPs that would route it,
  and the best few are ranked again by how far the strings they leave spread
  on the chip.

Rotations about the same axis that can meet by commuting past the ones in
between are merged first; rotations by multiples of :math:`\pi/2` are
Cliffords, and go to the residual at no cost. No setting of the rule is best
on every circuit: five fixed settings, chosen on kicked and Trotterized Ising,
Floquet Kitaev and fermionic circuits, run every time, randomised ones run on
top (``restarts``), and the cheapest head is kept.

The input state is free too
---------------------------

The head always starts from :math:`|0\dots0\rangle`, and only the state it
prepares matters, not the unitary. The synthesis keeps the stabilizer group of
the state as it goes:

- while a qubit is still in a single-qubit stabilizer state (at first, every
  qubit is in :math:`|0\rangle`), a controlled Pauli conditioned on it acts on
  the state as the identity, or as a Pauli. It is not run: it only goes to the
  residual. A string ``X X`` on two fresh qubits, for instance, is brought onto
  one qubit by a CNOT that costs nothing;
- a rotation is multiplied by the stabilizers it commutes with, if that makes
  it lighter: a ``Z`` on a fresh qubit simply drops out of the string, and a
  string made of such ``Z`` only is a global phase.

A path of ``X X`` rotations on fresh qubits thus needs no two-qubit gate at
all, and the first layer of most circuits is almost free.

Finally every head, whatever the synthesiser, is cleaned up exactly
(:func:`~mpstab.qpu.synthesis.optimize.optimize_head`): gates that meet their
inverse cancel, a CNOT, diagonal Cliffords on its target and the same CNOT
become one CZ (or nothing), gates acting trivially on :math:`|0\rangle` are
dropped, and Clifford gates that commute with every gate kept after them move
to the residual, so a layer of commuting bonds outside the light cone of the
rotations is not run.

A prefix of the original circuit
--------------------------------

On a deep circuit whose Clifford part scrambles the strings, the dressed
rotations are dense, and a greedy synthesis of all of them does worse than the
original circuit. The original circuit up to its ``j``-th magic gate is itself
a valid head for the first ``j`` rotations, and leaves the rest dressed only by
the Clifford gates after that point, so light. ``HQSMPO`` (with
``original_prefix=True``, the default) tries a few such prefixes followed by an
extraction of the rest, starting from the stabilizers of the state the prefix
prepares, and keeps whichever head is shortest
(:func:`~mpstab.qpu.synthesis.hybrid.original_then_extraction`). The head is
then never longer than the original circuit cut at the same place.

Spending more time
------------------

The greedy rule takes a fraction of a second. When the head is run on a device
many times, minutes of classical search are cheap, and
``"search"`` (:class:`~mpstab.qpu.synthesis.search.SearchSynthesis`) spends
them:

- **beam search**: instead of the single best gate, each step keeps the
  ``beam_width`` most promising partial heads, each trying its few best gates,
  ranked by CNOTs spent plus the weight still to remove;
- **suffix resynthesis**: any head, cut after any gate, leaves a suffix whose
  Clifford gates can be pushed into the residual, turning it into Pauli
  rotations in the frame of the cut. Those are synthesised again from the
  stabilizers of the state the prefix prepares, and the new head is kept if
  shorter (:func:`~mpstab.qpu.synthesis.search.resynthesize_suffix`). Repeated
  on random cuts and settings, ``iterations`` times, this is a
  large-neighbourhood search that never makes a head worse and, for a given
  ``seed``, always finds the same head; the original circuit is one of its
  starting points. With ``trials`` above one, independent searches run from
  the same start and the shortest head is kept; the head reports the two-qubit
  gates of every trial (``trials``, ``spread``);
- **two-qubit blocks**: every run of gates acting on one pair of qubits is a
  two-qubit unitary, which never needs more than three CNOTs. Its invariants
  say how many it does need, and a block that has more is written again with
  that many (:func:`~mpstab.qpu.synthesis.blocks.consolidate_blocks`).

Every head is also cleaned up of its single-qubit Cliffords: they move forward
through the rotations, changing only their axes, merge, and are written as the
shortest word before the two-qubit gates that stop them, or join the residual.

An iteration costs more on larger heads: about 0.2 s on a hundred-gate head
and 6 s on a seven-hundred-gate one, on a laptop. The search depends on the
strings, not on the angles: ``HQSMPO`` caches the head by structure and
evaluates it at the current angles, so it runs once per circuit, not once per
set of parameters.

.. code-block:: python

    from mpstab.qpu import SearchSynthesis

    hs = HQSMPO(ansatz, head_synthesis=SearchSynthesis(iterations=100, trials=3))

The head knows it starts from ``|0...0>``, or from ``initial_state``, which it
prepares itself. When the state it starts from is not known, for instance a
state loaded by another circuit, ``state_aware=False`` makes head and residual
the unitary of the rotations, valid on any input, at the price of the gates
that knowledge saved.

Usage
-----

.. code-block:: python

    from mpstab import HQSMPO
    from mpstab.models.ansatze import ParametricKickedIsing
    from mpstab.qpu import ExtractionSynthesis, PauliSampling

    hs = HQSMPO(
        ansatz=ParametricKickedIsing(nqubits=6, n_steps=3, delta_h=0.2),
        # connectivity: None (all-to-all) | "line" | [(q0, q1), ...]
        head_synthesis=ExtractionSynthesis(connectivity="line"),
    )
    cut_index = len(hs.magic_gates) // 2

    head = hs.resynthesize_head(cut_index)
    print(head.method, head.n_two_qubit_gates)   # the circuit is head.circuit

    # every hardware route uses that head and folds its residual
    result = hs.expectation_at_cut("ZZIIII", cut_index, method=PauliSampling(), n_shots=20000, seed=0)
    exact = hs.expectation_at_cut("ZZIIII", cut_index, method="simulation").value
    assert abs(result.value - exact) <= 5 * result.total_error + 1e-6

The light cone of the observable
--------------------------------

A second saving does not depend on the synthesis. Going backwards from the
observable, a rotation matters only if its string anticommutes with the
observable, or with a later rotation that matters. Every other rotation
cancels against its own inverse in ``<psi| U^dag O U |psi>``: it can be removed
from the head, and need not be folded in the tail. This is exact, and costs
only commutations of Pauli strings.

.. code-block:: python

    hs.light_cone = True                      # used by every hardware route
    kept = hs.relevant_rotations("IIZIII")    # indices of the rotations that matter
    head = hs.resynthesize_head(cut_index, observable="IIZIII")
    assert len(kept) < len(hs.magic_gates)

It pays for local observables and shallow circuits. For a sum of terms the
head keeps the union of their light cones, so an observable covering the
whole chain (a sum of ``Z Z`` over every bond) removes nothing.

What to expect
--------------

Two-qubit gates of the head, all-to-all connectivity, for heads of 25%, 50%,
75% and 100% of the rotations, against the two-qubit gates of the **whole**
original circuit:

.. code-block:: text

                                original   rustiq            HQSMPO (extraction + prefix)
                                 (whole)   25%  50%  75% 100%   25%  50%  75% 100%
    hardware efficient, 12q, 4L      48      0   17   38   65     0   12   24   36
    brickwork HEA, 10q, 3L           30     11   53   70   93     5   13   20   30
    parametric kicked Ising, 10q     72     14   46   85  124     9   27   45   63
    kicked Ising, 10q, 4 steps       72      0   18   32   49     0    9   18   27
    Hamming-weight preserving, 8q   128     16   54   93  134    12   24   48   61
    Floquet, 8q, 3L                  84     19   53   74  102     7   18   20   30
    Heisenberg Trotter, 10q          162     15   40   69  104     4   20   38   58
    QAOA MaxCut, 10q, p=2            60     13   27   46   59     9   21   35   48
    random Clifford+RZ, 16q          320    126  299  466  609    53  153  221  294
    all eleven (two not shown)     1100    230  665 1087 1500   104  334  530  742

Over all of them the head costs 0.09, 0.30, 0.48 and 0.67 times the whole
original circuit, against 0.21, 0.60, 0.99 and 1.36 for rustiq. On a line of
qubits, counting the SWAPs that route each CNOT, the extraction head costs about
40% less than a greedy extraction that ignores the input state and the front.

- The gain is largest where a layer of rotations commutes (brickwork,
  Floquet): one gate lowers many strings at once.
- The input state makes the first layers nearly free, so short heads cost
  little.
- On a deep random circuit the prefix of the original circuit does the heavy
  lifting, and the extraction of the rest still beats it.

A shorter head can leave a heavier residual: folded into the observable, it
can raise the number of measurement settings of the ``"pauli"`` route or the
variance of the ``"shadows"`` route with ``tail_handling="fold"``.
