Quick Start Guide
=================


Your First MPSTAB Program
~~~~~~~~~~~~~~~~~~~~~~~~~

Here's the minimal code to simulate a quantum circuit with MPSTAB::

    from mpstab import HSMPO
    from qibo import Circuit, gates

    # Create a simple quantum circuit
    circuit = Circuit(5)
    for q in range(5):
        circuit.add(gates.H(q))
        circuit.add(gates.RY(q, theta=0.5))
    circuit.add(gates.CNOT(0, 1))

    # Create HSMPO simulator
    simulator = HSMPO(ansatz=circuit)

    # Compute expectation value of observable
    result = simulator.expectation("ZIIIZ")
    print(f"<ZIIIZ> = {result}")


Simulate with Bond Dimension Limit
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Limit MPO bond dimension for faster computation::

    from mpstab import HSMPO
    from qibo import Circuit, gates

    # Create a simple quantum circuit
    circuit = Circuit(5)
    for q in range(5):
        circuit.add(gates.H(q))
        circuit.add(gates.RY(q, theta=0.5))
    circuit.add(gates.CNOT(0, 1))

    simulator = HSMPO(ansatz=circuit, max_bond_dimension=4)
    result, fidelity = simulator.expectation("ZIIIZ", return_fidelity=True)

    # Check fidelity
    print(f"Fidelity: {fidelity}")

Use an Ansatz
~~~~~~~~~~~~~~

Pre-built quantum circuit patterns::

    from mpstab import HSMPO
    from mpstab.models.ansatze import HardwareEfficient

    # Use a pre-built quantum circuit pattern
    ansatz = HardwareEfficient(nqubits=5, nlayers=3)
    simulator = HSMPO(ansatz=ansatz)
    result = simulator.expectation("ZZZZZ")

One Observable or Many
~~~~~~~~~~~~~~~~~~~~~~

Every expectation and gradient method of ``HSMPO`` takes ``observable=`` in
one of three forms: a dict is a sum, a list is several observables::

    from mpstab import HSMPO
    from mpstab.models.ansatze import HardwareEfficient

    simulator = HSMPO(ansatz=HardwareEfficient(nqubits=4, nlayers=2))

    # A Pauli string: one value, <ZZII>.
    value = simulator.expectation(observable="ZZII")

    # A dict: one value, the weighted sum 0.5 <ZZII> - <IXXI>.
    value = simulator.expectation(observable={"ZZII": 0.5, "IXXI": -1.0})

    # A list of observables: one value per entry, in order.
    values = simulator.expectation(
        observable=["ZZII", "IXXI", {"ZZII": 0.5, "IXXI": -1.0}]
    )

Expectation Values from Shots
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

By default ``expectation`` is exact. With ``nshots=``, it is estimated the way
a device measures it: the Pauli terms are grouped into settings measured
together, and each setting is sampled ``nshots`` times, exactly, from the
simulated state. ``seed=`` fixes the shots, and ``mpstab.set_seed`` fixes every
random number mpstab and its dependencies draw. The ``mpstab`` logger says
which of the two you get::

    import mpstab
    from mpstab import HSMPO
    from mpstab.models.ansatze import HardwareEfficient

    mpstab.set_seed(seed=42)
    simulator = HSMPO(ansatz=HardwareEfficient(nqubits=4, nlayers=2))

    # 🎯 exact, no shot noise
    exact = simulator.expectation(observable={"ZZII": 0.5, "IXXI": -1.0})

    # 🎲 from 1000 shots per setting, with shot noise
    estimate = simulator.expectation(
        observable={"ZZII": 0.5, "IXXI": -1.0}, nshots=1000, seed=7
    )

Measure Complex Observables
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Beyond simple Pauli strings, you can measure complex observables using Qibo's symbolic Hamiltonians::

    from mpstab import HSMPO
    from qibo import Circuit, gates, hamiltonians
    from qibo.symbols import X, Y, Z

    # Create a simple quantum circuit
    circuit = Circuit(5)
    for q in range(5):
        circuit.add(gates.H(q))
        circuit.add(gates.RY(q, theta=0.5))
    circuit.add(gates.CNOT(0, 1))

    # Define a multi-term observable
    # Example: 0.5 * X(0)*Z(1) + 0.3 * Y(1)*Y(2)
    observable = 0.5 * X(0) * Z(1) + 0.3 * Y(1) * Y(2)

    # Create a symbolic Hamiltonian
    ham = hamiltonians.SymbolicHamiltonian(form=observable)

    # Use HSMPO to compute the expectation value
    simulator = HSMPO(ansatz=circuit)
    result = simulator.expectation(observable=ham)
    print(f"<H> = {result}")

    # Alternative: build observables from individual Pauli operators
    # Construct from qubit-by-qubit: X ⊗ Y ⊗ Z on qubits 0, 1, 2
    pauli_string = X(0) * Y(1) * Z(2)
    ham = hamiltonians.SymbolicHamiltonian(form=pauli_string)

    # Multi-term Hamiltonian with coefficients
    H = 2.0 * Z(0) * Z(1) + 1.5 * X(1) * X(2) + 0.5 * Z(2)
    ham = hamiltonians.SymbolicHamiltonian(form=H)

    exp_val = simulator.expectation(ham)

    # Simple Pauli strings still work
    # Quick measurement of a single Pauli string
    result = simulator.expectation("XYZIX")

.. _quickstart-noise:

Noisy Circuits
~~~~~~~~~~~~~~

A ``NoiseModel`` says which errors follow which gates, in qibo's style: an
error added with a gate type follows every gate of that type, an error added
without one follows every gate. ``noisy_expectation`` and ``noisy_gradient``
are the noisy counterparts of ``expectation`` and ``gradient``, and take
``observable=`` in the same three forms::

    from qibo import gates
    from mpstab import (
        HSMPO,
        CoherentError,
        DepolarizingError,
        NoiseModel,
        ReadoutError,
    )
    from mpstab.models.ansatze import KickedIsing

    simulator = HSMPO(ansatz=KickedIsing(nqubits=4, n_steps=2, theta_h=0.7))

    noise = NoiseModel()
    noise.add(DepolarizingError(0.01), gates.CNOT)    # after every CNOT
    noise.add(CoherentError("ZZ", 0.02), gates.CNOT)  # a residual ZZ coupling
    noise.add(ReadoutError(0.01, 0.03))               # errors at readout

    # The noisy value, with an estimate of its truncation error.
    value, error = simulator.noisy_expectation(
        observable="ZIIZ", noise=noise, return_error=True
    )

    # One value per entry of a list, as without noise.
    values = simulator.noisy_expectation(observable=["ZIIZ", "XIIX"], noise=noise)

    # Derivatives with respect to every gate angle and every noise parameter.
    gradient = simulator.noisy_gradient(observable="ZIIZ", noise=noise)

The error types, the two simulation methods and their options are in
:doc:`api/noise`, and the :doc:`tutorials/noise` tutorial walks through them.


Key Concepts
------------

**Bond Dimension**
    Controls MPO accuracy vs efficiency trade-off

**Fidelity Lower Bound**
    Indicates approximation error due to truncation

**Clifford Circuits**
    Simulated exactly and efficiently, even for large systems

**Observable**
    A Pauli string (e.g., "ZXIY"), a ``{pauli_string: coefficient}`` dict or a
    qibo ``SymbolicHamiltonian`` for a weighted sum, or a list of them for one
    result each

Next Steps
----------

- Read the :doc:`tutorials/introduction` example for more detailed explanations
- Explore :doc:`user_guide/working_with_engines` for backend options
- Learn about :doc:`user_guide/using_ansatze` for circuit design
- Measure many observables of one circuit at once, with and without noise, in
  :doc:`user_guide/many_observables`
- Check the :doc:`api/evolutors` for complete documentation
