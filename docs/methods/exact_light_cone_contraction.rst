Exact Light-Cone Contraction
============================

:meth:`HSMPO.expectation <mpstab.evolutors.hsmpo.HSMPO.expectation>` can
evaluate the non-Clifford part of a circuit in two ways: by evolving an MPS
through the dressed rotations, truncated to ``max_bond_dimension``, or by
contracting the observable's light cone exactly as a single tensor network,
with `cotengra <https://cotengra.readthedocs.io/>`_. This page explains the
second, and how ``method`` chooses between them.

What is contracted
------------------

The stabilizers engine absorbs the Clifford gates, so the expectation value of
a Pauli string :math:`P` reads

.. math::

   \langle P \rangle = s\, \langle \psi_0 |\, R_1^\dagger \cdots R_K^\dagger\,
   P'\, R_K \cdots R_1 \,| \psi_0 \rangle,
   \qquad R_k = \cos\frac{\theta_k}{2} - i \sin\frac{\theta_k}{2}\, G_k,

where :math:`P'` is :math:`P` backpropagated through the Clifford gates, with
sign :math:`s`, the :math:`R_k` are the dressed rotations of the magic gates
(:math:`G_k` a Pauli string), and :math:`|\psi_0\rangle` is the product initial
state. Only the rotations in the light cone of :math:`P'`
(:func:`~mpstab.pauli.pauli_light_cone`) can change the value; the others are
left out.

``method="mps_evolution"`` applies :math:`R_1, \dots, R_K` to an MPS one at a
time, truncating it to ``max_bond_dimension``. ``method="exact_contraction"``
writes the whole sandwich as one tensor network instead
(:func:`~mpstab.evolutors.contraction.light_cone_network`):

- each rotation is a sum of two Pauli strings, so it becomes a single index of
  dimension two, a *hyperedge*, shared by a weight vector
  :math:`(\cos\frac{\theta}{2}, -i\sin\frac{\theta}{2})` and one
  :math:`2\times2\times2` tensor :math:`(I, G_q)` on every qubit :math:`q` the
  generator acts on. A rotation on :math:`w` qubits costs :math:`w + 1` small
  tensors, whatever :math:`w`; the bra side has its own hyperedge per rotation;
- the Clifford gates are not in the network at all;
- qubits that neither :math:`P'` nor any kept rotation touches give
  :math:`\langle\psi_0|\psi_0\rangle = 1` on their own and are left out.

cotengra then finds a contraction order
(:func:`~mpstab.evolutors.contraction.plan_contraction`) and the network is
contracted to a number (:func:`~mpstab.evolutors.contraction.contract`). Nothing
is truncated, so the result is exact up to floating-point rounding, and
``return_fidelity=True`` returns ``1.0``.

An observable with several terms is contracted term by term, each on its own
light cone, which is narrower than the union of all of them that an MPS has to
evolve.

Why the Clifford frame helps
----------------------------

The same light cone could be contracted from the plain circuit, gates and all.
In the Clifford frame the network has no Clifford gates and one hyperedge per
magic gate, so it is smaller and, more importantly, narrower. For
:math:`\langle Z \rangle` on the central qubit of a kicked Ising circuit on a
60-qubit honeycomb lattice (:math:`\theta_h = 3\pi/8`, six cycles), the largest
intermediate tensor cotengra needs has :math:`2^{27}` entries in the frame
instead of :math:`2^{33}` for the plain circuit: 64 times less memory.

Choosing the method
-------------------

``expectation`` and ``expectation_from_partition`` take ``method``:

- ``"mps_evolution"``: the truncated MPS evolution. Fast at any depth, exact
  only while the bond dimension stays within the cap; ``return_fidelity`` tells
  how much the truncation lost.
- ``"exact_contraction"``: the exact contraction, however long it takes. The
  network is sliced so that no intermediate tensor exceeds
  :data:`~mpstab.evolutors.contraction.EXACT_CONTRACTION_MEMORY_BUDGET_BYTES`
  (2 GiB); the time it takes grows with the light cone's cross-section, not
  with a bond dimension.
- ``"auto"`` (default): ``"mps_evolution"`` whenever the MPS provably stays
  within ``max_bond_dimension`` (by
  :meth:`~mpstab.engines.TensorNetworkEngine.bond_bound`), and always when
  there is no cap: it is then exact and cheap. Otherwise ``"exact_contraction"``
  if all the terms together cost at most
  :data:`~mpstab.evolutors.contraction.EXACT_CONTRACTION_FLOP_BUDGET`
  floating-point operations (``1e11``, about a minute on one laptop core), else
  the truncated ``"mps_evolution"``.

The method used is stored in ``last_method`` and the Clifford frame in
``last_frame``. With ``clifford_frame="auto"`` both frames are planned and the
one whose contraction costs fewer flops is contracted.

Here a ten-qubit kicked Ising chain at its Clifford point, with six layers of
small kicks, needs a larger bond dimension than the cap of 4 allows::

    import numpy as np
    from qibo import Circuit, gates
    from mpstab import HSMPO
    from mpstab.pauli import pauli_matrix

    n, layers = 10, 6
    circuit = Circuit(n)
    for _ in range(layers):
        for q in range(n - 1):
            circuit.add([gates.CNOT(q, q + 1), gates.S(q + 1), gates.CNOT(q, q + 1)])
        for q in range(n):
            circuit.add([gates.H(q), gates.S(q), gates.H(q), gates.RX(q, theta=np.pi / 4)])
    pauli = "IIIIIZIIII"

    state = circuit().state()
    exact = np.real(np.conj(state) @ pauli_matrix(pauli) @ state)

    simulator = HSMPO(circuit, max_bond_dimension=4, clifford_frame="auto")
    for method in ("mps_evolution", "exact_contraction", "auto"):
        value, fidelity = simulator.expectation(pauli, return_fidelity=True, method=method)
        print(f"{method:18s} -> {simulator.last_method:18s} "
              f"error {abs(value - exact):.1e}, fidelity {fidelity:.4f}")

The truncated MPS is off by 0.04, at fidelity 0.96; the contraction, which
``"auto"`` picks here, is exact in a fraction of a second.

When it pays off
----------------

The contraction costs what the light cone's cross-section costs, whatever the
entanglement inside it, and on any qubit geometry. It pays off when:

- the observable is local, or a sum of few local terms, and the circuit has
  moderate depth, so the light cone stays narrow;
- the qubits form a two-dimensional lattice, where an MPS needs a bond
  dimension exponential in the lattice width. For the honeycomb kicked Ising
  above, five cycles contract in about a second and six cycles in one to three
  minutes, both exact, where an MPS capped at :math:`\chi = 64` gives
  :math:`\langle Z \rangle = 0.078` against the exact :math:`0.0119`.

It does not pay off when:

- the light cone is both wide and deep: the cost grows exponentially with its
  cross-section. Seven cycles of the same honeycomb circuit cost about
  :math:`10^{14}` flops, which needs a cluster node, not a laptop;
- the observable has many terms and the MPS is already nearly exact: each term
  is a separate contraction, with a fixed overhead of tens of milliseconds. The
  240-term Heisenberg Hamiltonian of the README, on a 40-qubit two-layer ansatz
  at :math:`\chi = 64`, takes about 9 seconds exactly against 0.4 seconds for
  the MPS at fidelity 0.996. Pass ``method="mps_evolution"`` when that accuracy
  is enough.

Budgets
-------

The planner first takes cotengra's greedy order, which costs milliseconds to
find. If that order is expensive (above ``1e9`` flops), cotengra's
hyper-optimizer searches for a better one, often cheaper by orders of
magnitude. The search stops once it has spent as long as contracting along its
best order would take, and it remembers the order of each network structure, so
new angles on the same circuit reuse it. Under ``"auto"`` the search also stops
after as long as the flop budget would take to contract.

Both budgets are module constants of :mod:`mpstab.evolutors.contraction`, read
at each call; on a machine with more memory, or for a longer wait under
``"auto"``, raise them:

.. code-block:: python

    from mpstab.evolutors import contraction

    contraction.EXACT_CONTRACTION_MEMORY_BUDGET_BYTES = 2**34  # 16 GiB, fewer slices
    contraction.EXACT_CONTRACTION_FLOP_BUDGET = 1e12           # about ten minutes

A pairwise contraction holds its two inputs and its output at once, so peak
memory can reach a few times the memory budget. If the optional ``kahypar``
package is installed, cotengra also searches with it and usually finds better
orders for large networks.

Limits
------

- The contraction runs on numpy in double precision, whatever the backend of
  the tensor-network engine.
- It contracts the circuit's state from ``initial_state``: with
  ``light_cone=False``, or after
  :meth:`~mpstab.evolutors.hsmpo.HSMPO.minimize_expectation` has replaced the
  state, ``"exact_contraction"`` raises ``ValueError`` and ``"auto"`` measures
  the cached MPS.
- After an exact contraction there is no MPS: ``expectation_from_partition``
  returns ``None`` under its ``"mps"`` key.
