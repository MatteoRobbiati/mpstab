Double-Bracket Algorithms
=========================

Double-bracket quantum algorithms build their circuits recursively from
Hamiltonian evolutions and reflections about the current state, so the depth
of the circuit grows exponentially with the number of steps. mpstab emulates
the algorithm instead of the circuit.

Every emulator applies the phases about the current state as rank-one updates
(:class:`~mpstab.models.double_bracket_algorithms.base.DoubleBracketEmulator`),
so the cost of a step does not grow with the step number.

DB-QITE
-------

:class:`~mpstab.models.double_bracket_algorithms.DBQITE` runs double-bracket
imaginary-time evolution (DB-QITE). The reflection about the current state is a
rank-one update, so one step is one Hamiltonian evolution, one overlap and one
compressed sum of two matrix product states, and the cost does not grow with
the step number. The identity holds for any unitary in place of the evolution,
so a Trotter circuit, as run on a device, is emulated exactly too.

- :meth:`~mpstab.models.double_bracket_algorithms.DBQITE.greedy_step` takes the
  energy-optimal step, read off a single evolution;
- :meth:`~mpstab.models.double_bracket_algorithms.DBQITE.grid_step` takes the
  lowest-energy step among given values, each built and measured;
- :class:`~mpstab.models.double_bracket_algorithms.BlockTEBD` applies the
  evolutions as blocks of the Hamiltonian, Trotterized at second or fourth
  order;
- :class:`~mpstab.models.double_bracket_algorithms.ArrayMPS` holds the state,
  with factorizations on a pluggable
  :class:`~mpstab.engines.tensor_networks._core.linalg.Linalg` backend, on a
  GPU too (:doc:`../user_guide/running_on_gpu`).

Example
-------

.. code-block:: python

    from mpstab.models.double_bracket_algorithms import DBQITE

    n = 8
    H = {"I" * j + "ZZ" + "I" * (n - j - 2): -1.0 for j in range(n - 1)}
    H.update({"I" * j + "X" + "I" * (n - j - 1): -1.0 for j in range(n)})
    sim = DBQITE(H, n, initial_state=[0] * n, max_bond_dimension=32)
    sim.run(steps=5)
    print(sim.energy() < sim.history[0]["energy"])
    # True

DB-QSP
------

:class:`~mpstab.models.double_bracket_algorithms.DBQSP` runs double-bracket
quantum signal processing (`arXiv:2504.01077
<https://arxiv.org/abs/2504.01077>`_): it prepares ``p(H)|psi_0>``, normalized,
for a polynomial given by its roots, one root per step and with no
post-selection. ``repetitions=None`` applies the exact factor ``H - z`` of each
step; ``repetitions=N`` emulates the circuit, ``N`` group commutators per step,
and with it the error the circuit makes. :attr:`~mpstab.models.double_bracket_algorithms.DBQSP.log_norm`
keeps ``log ||p(H)|psi_0>||``.

.. code-block:: python

    from mpstab.models.double_bracket_algorithms import DBQSP

    sim = DBQSP(H, n, initial_state=[0] * n, max_bond_dimension=32)
    sim.run(roots=[2.0, 2.0, 2.0])
    print(sim.energy() < sim.history[0]["energy"])
    # True

Excited states
--------------

:class:`~mpstab.models.double_bracket_algorithms.DBMEX` runs the
double-bracket algorithm for multiple excited states (DB-MEX, `arXiv:2611.22774
<https://arxiv.org/abs/2611.22774>`_). It evolves ``r`` orthonormal states,
with weights, along the flow of their weighted ensemble ``Omega = sum_q w_q
|phi_q><phi_q|``, all with the same unitary, so they stay orthonormal. The
phase about the ensemble is a rank-``r`` update,
:meth:`~mpstab.models.double_bracket_algorithms.base.DoubleBracketEmulator.phases`,
so a step costs ``2 r`` evolutions whatever the step number. With distinct
weights each state flows to its own eigenstate; with equal weights the states
flow to the span of the ``r`` lowest eigenstates, and
:meth:`~mpstab.models.double_bracket_algorithms.DBMEX.subspace_energies`
diagonalizes ``H`` in it.

.. code-block:: python

    from mpstab.models.double_bracket_algorithms import DBMEX

    states = [[0] * n, [1] + [0] * (n - 1)]
    sim = DBMEX(H, n, states, weights=[1.0, 0.5], max_bond_dimension=32)
    sim.run(steps=10, s=0.02)
    print(sim.energies())  # one energy per state, lowest first

Thermal states
--------------

:func:`~mpstab.models.double_bracket_algorithms.thermofield_double` doubles the
qubits into the thermofield double (`arXiv:2606.05947
<https://arxiv.org/abs/2606.05947>`_), whose ancillas purify the Gibbs state:
imaginary-time evolution from ``|TFD(0)>``, a product of Bell pairs, for
``beta / 2`` leaves ``e^{-beta H} / Z`` on the system. Either emulator gets
there:

.. code-block:: python

    from mpstab.models.double_bracket_algorithms import (
        DBQITE, DBQSP, imaginary_time_roots, thermofield_double,
    )

    beta = 1.0
    terms, tfd = thermofield_double(H, n)  # 2 n qubits, system and ancilla interleaved

    # DB-TFD: DB-QITE steps of fixed duration beta / (2 k)
    vanilla = DBQITE(terms, 2 * n, tfd, max_bond_dimension=32)
    vanilla.run(20, s=beta / 40)

    # poly DB-TFD: DB-QSP with a polynomial of exp(-beta x / 2)
    poly = DBQSP(terms, 2 * n, tfd, max_bond_dimension=32)
    poly.run(imaginary_time_roots(beta / 2, degree=12))
    print(poly.energy())  # the Gibbs energy <H>_beta

Tutorials
---------

:doc:`../tutorials/double_bracket` explains how the algorithms work and how
mpstab simulates them, and introduces the tutorials:

- :doc:`../tutorials/dbqite_at_scale`: runs on 50 qubits, and a comparison
  with statevector simulation and Qrisp.
- :doc:`../tutorials/dbqite_on_hardware`: the DB-QITE circuits themselves on a
  noisy device. :class:`~mpstab.evolutors.hqsmpo.HQSMPO` cuts them, runs the
  head on the device and folds the tail into the observable; see
  :doc:`../methods/hqsmpo/index` and :doc:`../methods/hqsmpo/original_head`.
- :doc:`../tutorials/thermal_states`: Gibbs states of chains of up to 64
  qubits through the thermofield double, with DB-QITE and DB-QSP, energies
  and free energies against the exact answer.

API reference
-------------

.. automodule:: mpstab.models.double_bracket_algorithms.base
   :members:

.. automodule:: mpstab.models.double_bracket_algorithms.dbqite
   :members:

.. automodule:: mpstab.models.double_bracket_algorithms.dbmex
   :members:

.. automodule:: mpstab.models.double_bracket_algorithms.dbqsp
   :members:

.. automodule:: mpstab.models.double_bracket_algorithms.thermal
   :members:

.. automodule:: mpstab.models.double_bracket_algorithms.evolution
   :members:

.. automodule:: mpstab.models.double_bracket_algorithms.mps
   :members:
