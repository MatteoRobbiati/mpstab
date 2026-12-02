Double-Bracket Algorithms
=========================

Double-bracket quantum algorithms build their circuits recursively from
Hamiltonian evolutions and reflections about the current state, so the depth
of the circuit grows exponentially with the number of steps. mpstab emulates
the algorithm instead of the circuit.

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

Tutorials
---------

- :doc:`../tutorials/dbqite_at_scale`: runs on 50 qubits, and a comparison
  with statevector simulation and Qrisp.
- :doc:`../tutorials/dbqite_on_hardware`: the DB-QITE circuits themselves on a
  noisy device. :class:`~mpstab.evolutors.hqsmpo.HQSMPO` cuts them, runs the
  head on the device and folds the tail into the observable; see
  :doc:`../methods/hqsmpo/index` and :doc:`../methods/hqsmpo/original_head`.

API reference
-------------

.. automodule:: mpstab.models.double_bracket_algorithms.dbqite
   :members:

.. automodule:: mpstab.models.double_bracket_algorithms.evolution
   :members:

.. automodule:: mpstab.models.double_bracket_algorithms.mps
   :members:
