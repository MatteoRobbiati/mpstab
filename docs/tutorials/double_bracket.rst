Double-Bracket Algorithms
=========================

Double-bracket quantum algorithms prepare useful states, such as ground
states, thermal states or filtered states, with nothing but Hamiltonian
evolutions and operations about the current state. This page explains how they
work and how mpstab simulates them; the three tutorials below put the ideas to
work.

.. toctree::
   :maxdepth: 1

   dbqite_at_scale
   dbqite_on_hardware
   thermal_states

From imaginary time to a double bracket
---------------------------------------

Imaginary-time evolution, :math:`|\psi(\tau)\rangle \propto e^{-\tau H}|\psi_0\rangle`,
cools a state towards the ground state of :math:`H`: every excited component is
damped by :math:`e^{-\tau (E_n - E_0)}`. Written for the normalized state, it is

.. math::

   \frac{d}{d\tau}|\psi\rangle = -(H - E)|\psi\rangle,
   \qquad E = \langle\psi|H|\psi\rangle .

The right-hand side can be written with a commutator. With
:math:`\psi = |\psi\rangle\langle\psi|` the projector on the current state,
:math:`[\psi, H]|\psi\rangle = E|\psi\rangle - H|\psi\rangle`, so

.. math::

   \frac{d}{d\tau}|\psi\rangle = [\psi, H]\,|\psi\rangle .

The generator :math:`[\psi, H]` is anti-Hermitian, so a finite step
:math:`e^{s[\psi, H]}` is a **unitary**: imaginary time, which is not unitary,
becomes a sequence of unitaries, each built from the current state. This is a
*double-bracket flow*, named after Brockett's flows :math:`\dot H = [[D, H], H]`
that diagonalize matrices.

Steps a quantum computer can run
--------------------------------

A device cannot apply :math:`e^{s[\psi, H]}` directly, but it can approximate it
with a **group commutator** of two evolutions it knows how to run,

.. math::

   e^{s[\psi, H]} \approx e^{i\sqrt{s} H}\, e^{i\sqrt{s}\psi}\,
   e^{-i\sqrt{s} H}\, e^{-i\sqrt{s}\psi},

with an error of order :math:`s^{3/2}`. Applied to :math:`|\psi\rangle`, the
last factor is only a phase, so one step of double-bracket imaginary-time
evolution (DB-QITE) is

.. math::

   |\psi_{k+1}\rangle = e^{i\sqrt{s_k} H}\, e^{i\sqrt{s_k}\psi_k}\,
   e^{-i\sqrt{s_k} H}\, |\psi_k\rangle .

:math:`e^{i\sqrt{s}H}` is ordinary Hamiltonian simulation. The other factor,
:math:`e^{ia\psi_k}`, is a phase about the current state, and that is where
the cost hides.

Why the circuits grow exponentially
-----------------------------------

If a circuit :math:`U_k` prepares :math:`|\psi_k\rangle = U_k|0\rangle`, the
phase about it is :math:`e^{ia\psi_k} = U_k\, e^{ia|0\rangle\langle 0|}\,
U_k^\dagger`: undo the preparation, phase the all-zero state, prepare again.
The circuit of step :math:`k+1` therefore contains :math:`U_k` three times,

.. math::

   U_{k+1} = e^{i\sqrt{s}H}\, U_k\, e^{ia|0\rangle\langle 0|}\, U_k^\dagger\,
   e^{-i\sqrt{s}H}\, U_k ,

and its depth grows as :math:`3^k`. A circuit simulator, which simulates
:math:`U_k` gate by gate, inherits that growth.

How mpstab simulates them
-------------------------

mpstab simulates the algorithm, not its circuit. A phase about a state is a
rank-one update of the identity,

.. math::

   e^{ia\psi} = 1 + (e^{ia} - 1)\,|\psi\rangle\langle\psi| ,

so applying it to any vector :math:`|v\rangle` takes one overlap and one sum:
:math:`|v\rangle + (e^{ia}-1)\langle\psi|v\rangle\,|\psi\rangle`. With the state
stored as a matrix product state (MPS), a step of any double-bracket algorithm
becomes a few Hamiltonian evolutions, done by time-evolving block decimation
on the MPS, plus a few overlaps and compressed sums of MPSs. For DB-QITE,

.. math::

   |\psi_{k+1}\rangle = |\psi_k\rangle + (e^{it} - 1)\,
   \langle\psi_k|e^{-itH}|\psi_k\rangle\; e^{itH}|\psi_k\rangle,
   \qquad t = \sqrt{s_k} .

The cost of a step no longer depends on :math:`k`. The identity holds for any
unitary in place of :math:`e^{itH}`, so mpstab can emulate the ideal algorithm
or the circuit a device runs, with its Trotter steps and group commutators,
and its errors.

The algorithms
--------------

.. list-table::
   :header-rows: 1
   :widths: 18 32 50

   * - Algorithm
     - What it prepares
     - In mpstab
   * - DB-QITE
     - ground states, by imaginary time
     - :class:`~mpstab.models.double_bracket_algorithms.DBQITE`: one step per
       group commutator, with the step :math:`s_k` from a grid
       (``grid_step``) or optimal (``greedy_step``)
   * - DB-MEX
     - several low-lying eigenstates at once
     - :class:`~mpstab.models.double_bracket_algorithms.DBMEX`: the phase about
       a weighted ensemble of orthonormal states, a rank-:math:`r` update
   * - DB-QSP
     - :math:`p(H)|\psi_0\rangle` for a polynomial :math:`p`
     - :class:`~mpstab.models.double_bracket_algorithms.DBQSP`: one step per
       root :math:`z` of :math:`p`, which multiplies the state by
       :math:`H - z`
   * - DB-TFD
     - thermal states :math:`e^{-\beta H}/Z`, through the thermofield double
     - :func:`~mpstab.models.double_bracket_algorithms.thermofield_double`
       with either: DB-QITE steps (vanilla), or DB-QSP and a polynomial of
       :math:`e^{-\beta x/2}` (poly)

The tutorials
-------------

Read them in this order:

1. :doc:`dbqite_at_scale`: DB-QITE on 50 qubits, from reproducing the
   published numbers to a frustrated magnet, and how the cost compares with
   statevector simulation and with Qrisp.
2. :doc:`dbqite_on_hardware`: the DB-QITE circuits themselves, as Qrisp
   compiles them, run on a simulated noisy device, whole or cut with
   :class:`~mpstab.evolutors.hqsmpo.HQSMPO`.
3. :doc:`thermal_states`: DB-QSP and thermal states of chains of up to 64
   qubits, with energies and free energies against the exact answer.

Where the ideas come from
-------------------------

The algorithms are those of the papers: DB-QITE of Gluza et al.
(`arXiv:2412.04554 <https://arxiv.org/abs/2412.04554>`_), DB-MEX
(`arXiv:2611.22774 <https://arxiv.org/abs/2611.22774>`_), DB-QSP of Suzuki et
al. (`arXiv:2504.01077 <https://arxiv.org/abs/2504.01077>`_), and both DB-TFD
variants of Wright et al. (`arXiv:2606.05947
<https://arxiv.org/abs/2606.05947>`_), who build the polynomial from Chebyshev
approximations where mpstab uses sliced Taylor polynomials. mpstab contributes
the simulation: the rank-one emulation on MPS, at a cost linear in the number
of steps, of both the ideal algorithms and their circuits, and the shortcuts
it allows, such as reading the energy after a DB-QITE step for every
:math:`s` from a single evolution, and the partition function from the norms
of the DB-QSP steps.
