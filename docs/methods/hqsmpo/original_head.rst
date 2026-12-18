The Original Head
=================

The synthesisers of the previous pages rebuild the head from its dressed Pauli
rotations alone: they forget the gates the circuit was written with. That is
their strength when the dressed strings hide a simpler structure, and their
weakness when the circuit was already compiled well. The **original head**
keeps those gates: the device runs the original circuit up to the cut, as it
was written, and nothing is resynthesised.

Select it with ``HQSMPO(..., head="original")``, or build one head with
:meth:`~mpstab.evolutors.hqsmpo.HQSMPO.original_head`.

The circuit up to the cut
-------------------------

mpstab reads a circuit as Clifford gates interleaved with magic gates
:math:`M_1, M_2, \dots`, the non-Clifford ones. The ``k``-th dressed rotation
:math:`R'_k` is :math:`M_k` moved past the Clifford gates before it. Cutting
at ``cut_index`` :math:`k` keeps the circuit up to and including
:math:`M_k`. With :math:`C_{\rm prefix}` the Clifford gates of that prefix,
the device prepares

.. math::

   C_{\rm prefix}\, R'_k \cdots R'_1 \,|0\rangle ,

the head of the split *followed by* a Clifford. This is the same situation as
for a synthesised head, which ends with its residual: :math:`C_{\rm prefix}`
is folded classically into the observable, by the tableau, so the tail and
the measurement methods use the original head unchanged. Its residual is the
inverse of the prefix's Clifford gates.

The device runs only the gates of the original circuit, on the qubit pairs
the circuit was written for: a circuit compiled for a chip stays compiled for
it.

Absorbing the trailing Cliffords
--------------------------------

Some Clifford gates of the prefix have no magic gate left after them on their
qubits. They commute to the end of the head, so the device does not need to
run them: they join the residual, and are folded into the observable with it.
Going backwards through the prefix, a Clifford gate stays on the device only
if it touches a qubit that a later kept gate acts on. This is exact, and on by
default (``absorb=True``).

The light cone of the observable applies as for the synthesised heads: with
``light_cone=True``, or ``original_head(cut_index, observable=...)``, the
magic gates the observable cannot see are dropped from the head (see
:meth:`~mpstab.evolutors.hqsmpo.HQSMPO.relevant_rotations`).

Usage
-----

.. code-block:: python

    from mpstab import HQSMPO
    from mpstab.models.ansatze import HardwareEfficient

    hs = HQSMPO(HardwareEfficient(nqubits=6, nlayers=3), head="original")
    cut_index = len(hs.magic_gates) // 2

    head = hs.original_head(cut_index)
    print(head.method, head.n_two_qubit_gates)   # the circuit is head.circuit

    # every hardware route uses that head and folds its residual
    result = hs.expectation_at_cut("ZZIIII", cut_index, method="pauli",
                                   n_shots=20000, seed=0)
    exact = hs.expectation_at_cut("ZZIIII", cut_index, method="simulation").value
    assert abs(result.value - exact) <= 5 * result.total_error + 1e-6

Original or synthesised?
------------------------

Two-qubit gates of the head, all-to-all connectivity, at three cuts
(original head / extraction):

.. code-block:: text

                                            25%        50%        100%
    Qrisp's DB-QITE circuit, step 2       63 / 77   119 / 162  244 / 335
    kicked Ising, 6 qubits, 3 steps        0 / 0      6 / 4     20 / 14
    hardware efficient, 6 qubits, 3 layers 0 / 0      6 / 5     12 / 20

- **A circuit compiled elsewhere** (here by Qrisp, for the double-bracket
  QITE of a mixed-field Ising chain): the original head is shorter at every
  cut. Qrisp spends about 0.65 CZ per non-Clifford rotation, while
  extraction, which only sees the dressed strings, spends at least one. The
  strings of this circuit generate the whole Lie algebra of the register and
  every rotation lies in the light cone of the energy, so there is nothing
  for a resynthesis to exploit.
- **A circuit with Clifford structure** (the kicked Ising chain): extraction
  finds a shorter head, see :doc:`clifford_extraction_synthesis`.
- **A shallow ansatz** (hardware efficient): the two are close at a partial
  cut, and the original circuit is shorter in full.

As for the synthesisers, no choice is best on every circuit: build both heads
at the cut you need and keep the shorter.

The :doc:`../../tutorials/dbqite_on_hardware` tutorial cuts Qrisp's circuit
with the original head and runs it on a simulated noisy device, against the
full circuit with the same shots.
