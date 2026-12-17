Many Observables in One Call
============================

A training loop, a study of correlations or a fit of a device noise model
looks at many observables of the same circuit. The expectation and gradient methods of
:class:`~mpstab.HSMPO` (:meth:`~mpstab.HSMPO.expectation`,
:meth:`~mpstab.HSMPO.gradient`, :meth:`~mpstab.HSMPO.noisy_expectation` and
:meth:`~mpstab.HSMPO.noisy_gradient`) take them all at once, and share the work
they have in common.

This page walks through
``examples/scripts/noise/many_observables.py``, which runs as it is:

.. code-block:: bash

   uv run python examples/scripts/noise/many_observables.py

The Circuit and the Observables
-------------------------------

A kicked Ising chain of 8 qubits, and the observables a fit of device noise
looks at: every single-qubit Z and X, and every nearest-neighbour ZZ and XX,
30 Pauli strings in all.

.. literalinclude:: ../../examples/scripts/noise/many_observables.py
   :language: python
   :start-after: # [circuit]
   :end-before: # [circuit-end]

One Observable or a List
------------------------

``observable=`` takes one of three forms, the same in every method:

- a Pauli string, such as ``"ZZII"``: one observable, one result;
- a ``{pauli_string: coefficient}`` dict, or a qibo ``SymbolicHamiltonian``:
  one observable, the weighted sum of its terms, one result;
- a list of observables, each a Pauli string, a dict or a
  ``SymbolicHamiltonian``: one result per entry, in the same order, as a NumPy
  array.

A dict is a sum, a list is several observables. A list inside a list is not an
observable, and is refused with a message that says so.

.. literalinclude:: ../../examples/scripts/noise/many_observables.py
   :language: python
   :start-after: # [rule]
   :end-before: # [rule-end]

Every result follows the shape of the input. With ``return_fidelity``,
``return_error`` or ``return_value``, each output becomes an array too:
``values, errors = hsmpo.noisy_expectation(observable=[...], ...,
return_error=True)``. :meth:`~mpstab.HSMPO.gradient` returns one row of
derivatives per observable, and :meth:`~mpstab.HSMPO.noisy_gradient` a list of
:class:`~mpstab.models.noise.noise_mpo.NoiseGradient`, one per observable.

Without Noise
-------------

.. literalinclude:: ../../examples/scripts/noise/many_observables.py
   :language: python
   :start-after: # [noiseless]
   :end-before: # [noiseless-end]

With Noise: Values
------------------

A noise model, as in the :ref:`quick start <quickstart-noise>`: depolarizing
errors and a residual ZZ coupling on every CNOT, and readout errors.

.. literalinclude:: ../../examples/scripts/noise/many_observables.py
   :language: python
   :start-after: # [noise]
   :end-before: # [noise-end]

With :class:`~mpstab.models.noise.NoiseMPO`, the ``split`` chooses how the
observables share the work:

- ``split=0``, the default, carries each observable backward through its own
  light cone. Each value is as accurate as when it is asked for alone, and the
  cost grows with the number of observables.
- ``split=1`` carries one density matrix forward through the whole circuit,
  for all the observables, and then takes one trace per observable. The cost
  hardly grows with the number of observables. The density matrix holds the
  whole state, not one light cone, so it needs a larger
  ``max_bond_dimension`` for the same accuracy, the more so the deeper the
  circuit.

The truncation error tells which one to trust at a given bond. Here it comes
from ``error_estimate="doubled_bond"``, the change of each value when the bond
cap is doubled, which follows the true error closely (see
:class:`~mpstab.models.noise.NoiseMPO`). The script tries two bonds:

.. literalinclude:: ../../examples/scripts/noise/many_observables.py
   :language: python
   :start-after: # [noisy-values]
   :end-before: # [noisy-values-end]

On this circuit, at bond 8 the largest error is about ``1e-3`` with
``split=0`` and about ``5e-3`` with ``split=1``; at bond 16 it is zero with
``split=0`` and below ``1e-5`` with ``split=1``. For a fit, keep the cheapest
choice whose errors stay well below the shot noise of the data.

With Noise: Gradients
---------------------

:meth:`~mpstab.HSMPO.noisy_gradient` gives, for each observable, the
derivative with respect to every gate angle and every noise parameter. With a
list, the observables share one forward pass of the density matrix and each
has its own backward pass, which is cheaper than one call per observable.

A fit of the noise model needs the derivative of every observable with
respect to each parameter of the model: one column of its Jacobian per
parameter. The ZZ coupling is one parameter shared by every CNOT, so its
column sums the derivatives of all the coherent rotations it places:

.. literalinclude:: ../../examples/scripts/noise/many_observables.py
   :language: python
   :start-after: # [noisy-gradients]
   :end-before: # [noisy-gradients-end]
