MPSTAB as a Qibo Backend Provider
==================================

``mpstab`` can be used as a custom backend provider for `Qibo <https://qibo.science/>`_, an open-source (and full-stack!) quantum computing framework.
This allows you to use MPSTAB's efficient hybrid stabilizer-MPO simulation as a backend for any Qibo circuits and Hamiltonians.

.. note::
    The ``mpstab`` backend computes expectation values, exact or from shots,
    and samples the measurements of a circuit. A circuit without measurements
    returns its state vector, which only numpy's dense simulator can hold.

What is a Backend Provider?
~~~~~~~~~~~~~~~~~~~~~~~~~~~

In Qibo, a backend is responsible for executing quantum circuits and computing observables (Hamiltonians). By registering ``mpstab`` as a backend, you can seamlessly integrate hybrid stabilizer-MPO simulation into Qibo workflows without modifying your Qibo code. You simply specify ``"mpstab"`` as the backend when constructing circuits or Hamiltonians.


Computing Hamiltonian Expectation Values
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A powerful use case is computing expectation values of Hamiltonians using MPSTAB. Here's an example with a Transfer Field Ising Model::

    from qibo import Circuit, gates, construct_backend
    from qibo.hamiltonians import TFIM

    # Create the MPSTAB backend
    mpstab_backend = construct_backend("mpstab")

    # Create a test circuit
    circuit = Circuit(8)
    circuit.add(gates.H(q) for q in range(8))
    for q in range(8):
        circuit.add(gates.RY(q, theta=0.3))
    circuit.add(gates.CNOT(0, 1))

    # Create a Hamiltonian with MPSTAB backend
    hamiltonian = TFIM(nqubits=8, h=0.5, backend=mpstab_backend, dense=False)

    # Compute expectation value
    expectation = hamiltonian.expectation(circuit)
    print(f"<TFIM> = {expectation}")

Setting mpstab as the Global Backend
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

You can also set ``mpstab`` once, with ``qibo.set_backend``. Every observable built afterwards uses it, so no ``backend`` argument is needed::

    import qibo
    from qibo import Circuit, gates
    from qibo.hamiltonians import SymbolicHamiltonian
    from qibo.symbols import X, Z

    qibo.set_backend("mpstab")

    circuit = Circuit(8)
    circuit.add(gates.H(q) for q in range(8))
    circuit.add(gates.RY(q, theta=0.3) for q in range(8))
    circuit.add(gates.CNOT(0, 1))

    observable = SymbolicHamiltonian(form=Z(0) * Z(1) + 0.5 * X(3), nqubits=8)
    print(observable.expectation(circuit))

Sampling Measurements
~~~~~~~~~~~~~~~~~~~~~

A circuit with measurement gates returns qibo's ``MeasurementOutcomes``, whose
shots are drawn exactly from the hybrid stabilizer-MPO state. Each qubit is
measured in the basis its gate names (``X``, ``Y`` or ``Z``), registers and
bit-flip noise work as in qibo, and the number of measured qubits is limited
by the simulation, not by the size of a state vector::

    from qibo import Circuit, construct_backend, gates

    mpstab_backend = construct_backend("mpstab")
    mpstab_backend.set_seed(7)

    circuit = Circuit(50)
    circuit.add(gates.H(0))
    circuit.add(gates.CNOT(q, q + 1) for q in range(49))
    circuit.add(gates.RY(q, theta=0.3) for q in range(0, 50, 10))
    circuit.add(gates.M(*range(50)))

    result = mpstab_backend.execute_circuit(circuit, nshots=1000)
    print(result.samples()[:3])
    print(result.frequencies().most_common(2))

Expectation Values from Shots
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``nshots=`` estimates a Hamiltonian's expectation value from measurements, as
on a device: qibo groups its terms into settings measured together, and each
setting is sampled ``nshots`` times through the backend::

    from qibo import Circuit, construct_backend, gates
    from qibo.hamiltonians import SymbolicHamiltonian
    from qibo.symbols import X, Z

    mpstab_backend = construct_backend("mpstab")
    mpstab_backend.set_seed(7)

    circuit = Circuit(40)
    circuit.add(gates.H(0))
    circuit.add(gates.CNOT(q, q + 1) for q in range(39))
    circuit.add(gates.RY(q, theta=0.2) for q in range(0, 40, 7))

    form = sum(Z(q) * Z(q + 1) for q in range(39)) + 0.5 * X(0)
    hamiltonian = SymbolicHamiltonian(form=form, nqubits=40, backend=mpstab_backend)
    print(hamiltonian.expectation(circuit))  # exact
    print(hamiltonian.expectation(circuit, nshots=1000))  # with shot noise

``mpstab_backend.set_seed`` fixes the backend's shots; ``mpstab.set_seed``
fixes them too, together with every other random number mpstab and its
dependencies draw.

Benefits of Using MPSTAB as a Backend
--------------------------------------

- **Efficient Clifford Simulation**: Pure Clifford operations are handled with :math:`\mathcal{O}(n^2)` complexity using the Gottesman-Knill theorem. Note that Qibo currently supports a dedicated Clifford backend. If you plan to execute pure Clifford circuits with Qibo, we recommend using the dedicated backend.
- **Non-Clifford Support**: Unlike pure stabilizer backends, MPSTAB can handle arbitrary quantum gates through adaptive bond dimension truncation.
- **Seamless Integration**: Use MPSTAB wherever you would use any other Qibo backend—no code changes needed.

Comparing Results with Other Backends
--------------------------------------

You can easily compare MPSTAB results with other Qibo backends like the numpy (statevector) backend::

    from qibo import construct_backend, Circuit, gates
    from qibo.hamiltonians import TFIM

    # Create backends
    mpstab_backend = construct_backend("mpstab")
    numpy_backend = construct_backend("numpy")

    # Create circuit
    circuit = Circuit(5)
    circuit.add(gates.H(q) for q in range(5))
    circuit.add(gates.RY(q, theta=0.2) for q in range(5))

    # Compute with both backends
    ham = TFIM(nqubits=5, h=0.5, backend=mpstab_backend, dense=False)
    mpstab_result = ham.expectation(circuit)

    ham_numpy = TFIM(nqubits=5, h=0.5, backend=numpy_backend, dense=False)
    numpy_result = ham_numpy.expectation(circuit)

    print(f"MPSTAB result: {mpstab_result}")
    print(f"Numpy result: {numpy_result}")
    print(f"Agreement: {abs(mpstab_result - numpy_result) < 1e-6}")
