Fidelity and Approximation
==========================

Understanding fidelity bounds and approximation errors in MPSTAB.

Concept: Fidelity Lower Bound
-----------------------------

MPSTAB tracks approximation errors through the **fidelity lower bound**, which indicates how much quantum information is preserved when truncating the MPO. The fidelity is computed by calculating the error introduced during gate approximation in the tensor network representation, as described in `Phys. Rev. X 10, 041038 <https://journals.aps.org/prx/pdf/10.1103/PhysRevX.10.041038>`_.

What is Fidelity?
~~~~~~~~~~~~~~~~~

Fidelity is a measure of similarity between two quantum states:

- **F = 1**: States are identical
- **F = 0**: States are orthogonal
- **0 < F < 1**: Partial overlap

Why Truncate?
~~~~~~~~~~~~~

When the MPO bond dimension grows too large:

- **Memory usage** becomes prohibitive
- **Computation time** increases dramatically
- **Storage** of tensors becomes infeasible

By truncating singular values below a threshold, we reduce bond dimension but lose some fidelity.

Accessing Fidelity Information
-------------------------------

Basic Usage
~~~~~~~~~~~

::

    from mpstab import HSMPO
    from qibo import Circuit, gates

    # Create circuit
    circuit = Circuit(5)
    for q in range(5):
        circuit.add(gates.H(q))
        circuit.add(gates.RY(q, theta=0.5))

    # With truncation
    simulator = HSMPO(ansatz=circuit, max_bond_dimension=8)
    result, fidelity = simulator.expectation("ZZZZZ", return_fidelity=True)

    # Check fidelity
    print(f"Fidelity: {fidelity:.6f}")
    print(f"Information loss: {(1 - fidelity)*100:.2f}%")

Fidelity vs Bond Dimension
~~~~~~~~~~~~~~~~~~~~~~~~~~~

::

    from mpstab import HSMPO
    from qibo import Circuit, gates

    # Create a test circuit
    circuit = Circuit(5)
    for q in range(5):
        circuit.add(gates.H(q))
        circuit.add(gates.RY(q, theta=0.3))

    # Study approximation quality
    results = []
    for max_bd in [2, 4, 8, 16, 32, 64, None]:
        simulator = HSMPO(ansatz=circuit, max_bond_dimension=max_bd)
        expval, fidelity = simulator.expectation("ZZZZZ", return_fidelity=True)

        bd_str = f"χ={max_bd}" if max_bd else "Exact"
        print(f"{bd_str:<10} | Expval: {expval:8.4f} | Fidelity: {fidelity:.6f}")

Interpreting Fidelity Values
-----------------------------

=========  =======================  ==========================
Fidelity   Interpretation           Typical Usage
=========  =======================  ==========================
1.0        No information loss      Exact simulation
0.99-1.0   Negligible error         Production calculations
0.95-0.99  Small error              Most applications
0.90-0.95  Moderate error           Preliminary studies
0.80-0.90  Significant error        Quick prototyping
< 0.80     Large error              Use larger χ
=========  =======================  ==========================

Benchmarking: Hybrid vs Pure Tensor Network
---------------------------------------------

MPSTAB provides built-in properties to benchmark the hybrid HSMPO representation against a pure tensor network approach. This helps you understand the advantage of the hybrid method.

Two key properties are available:

**1. Pure Tensor Network Fidelity** (``truncation_fidelity_pure_tn``)
    * Fidelity if the circuit were represented as a pure Matrix Product State (MPS)
    * Shows the baseline accuracy of tensor network truncation alone
    * Useful for comparison

**2. Hybrid HSMPO Fidelity** (``truncation_fidelity()``)
    * Actual fidelity of the hybrid stabilizer-MPO representation
    * Accounts for both Clifford gate treatment and tensor network truncation
    * Expected to be equal or better than pure tensor network

Example usage::

    from mpstab import HSMPO
    from mpstab.models.ansatze import HardwareEfficient

    ansatz = HardwareEfficient(nqubits=16, nlayers=8)
    simulator = HSMPO(ansatz=ansatz, max_bond_dimension=8)

    # Get pure tensor network fidelity (baseline)
    pure_tn_fidelity = simulator.truncation_fidelity_pure_tn
    print(f"Pure TN fidelity: {pure_tn_fidelity:.6f}")

    # Get hybrid HSMPO fidelity
    hybrid_fidelity = simulator.truncation_fidelity()
    print(f"Hybrid fidelity: {hybrid_fidelity:.6f}")

    # Usually at least as good as pure TN; see "Choosing the Clifford frame"
    # for the circuits where it is not
    advantage = hybrid_fidelity - pure_tn_fidelity
    print(f"Hybrid advantage: {advantage:.6f}")

This comparison shows how efficiently MPSTAB leverages Clifford gates to improve simulation fidelity compared to treating all gates uniformly.

Choosing the Clifford Frame
---------------------------

By default every Clifford gate is absorbed into the tableau, and the MPS holds
only the magic, as rotations dressed by all the Clifford gates before them.
When the Clifford gates are what entangles the state, as in a kicked Ising
chain at its Clifford point, those dressed rotations spread over many sites and
the MPS needs a larger bond dimension than the plain circuit's state would.

``clifford_frame`` sets which Clifford gates the tableau absorbs:

- ``"full"`` (default): all of them;
- ``"local"``: only the one-qubit ones. CZ, CNOT, CY and SWAP are applied to
  the MPS as two-site rotations, so the MPS is as entangled as the plain
  circuit's state;
- ``"auto"``: at every expectation value, the frame whose MPS keeps the higher
  truncation fidelity on the rotations in the observable's light cone. A frame
  whose bond dimension provably stays within ``max_bond_dimension`` is exact
  and is taken with no trial; otherwise both frames are evolved at a small bond
  dimension, the losing trial stopped as soon as it
  cannot win. The choice is in ``last_frame``.

All three give the same values without truncation; they differ in how much
bond dimension, and so how much time, a given accuracy costs. The example asks
for ``method="mps_evolution"``, the truncated MPS whose fidelity it compares;
by default an expectation value that would be truncated is contracted exactly
instead, see :doc:`exact_light_cone_contraction`::

    from qibo import Circuit, gates
    from mpstab import HSMPO

    n, layers = 12, 4
    circuit = Circuit(n)
    for _ in range(layers):
        for q in range(n - 1):
            circuit.add([gates.CNOT(q, q + 1), gates.S(q + 1), gates.CNOT(q, q + 1)])
        for q in range(n):
            circuit.add([gates.H(q), gates.S(q), gates.H(q), gates.RX(q, theta=0.2)])
    zbar = {"I" * q + "Z" + "I" * (n - q - 1): 1 / n for q in range(n)}

    for frame in ("full", "local", "auto"):
        simulator = HSMPO(circuit, max_bond_dimension=8, clifford_frame=frame)
        value, fidelity = simulator.expectation(
            zbar, return_fidelity=True, method="mps_evolution"
        )
        print(frame, simulator.last_frame, round(value, 6), round(fidelity, 6))

Noisy expectation values place the noise on the circuit's own gates, so they
need ``clifford_frame="full"``.

Practical Guidelines
--------------------

For Accurate Simulations
~~~~~~~~~~~~~~~~~~~~~~~~

::

    from mpstab import HSMPO
    from qibo import Circuit, gates

    # Create a test circuit
    circuit = Circuit(5)
    circuit.add(gates.H(0))
    circuit.add(gates.RY(0, theta=0.5))

    # Aim for fidelity > 0.99
    simulator = HSMPO(ansatz=circuit, max_bond_dimension=32)
    result, fidelity = simulator.expectation("ZZZZZ", return_fidelity=True)
    if fidelity > 0.99:
        print("Result is reliable")
    else:
        # Increase bond dimension
        simulator = HSMPO(ansatz=circuit, max_bond_dimension=64)
        result, fidelity = simulator.expectation("ZZZZZ", return_fidelity=True)

Adaptive Bond Dimension
~~~~~~~~~~~~~~~~~~~~~~~

Automatically find the minimum bond dimension needed::

    from mpstab import HSMPO
    from qibo import Circuit, gates

    def find_min_bond_dimension(circuit, observable, min_fidelity=0.99):
        """Find minimum bond dimension for desired fidelity."""

        for max_bd in [2, 4, 8, 16, 32, 64, 128, 256]:
            simulator = HSMPO(ansatz=circuit, max_bond_dimension=max_bd)
            result, fidelity = simulator.expectation(observable, return_fidelity=True)

            print(f"χ={max_bd}: fidelity={fidelity:.4f}")

            if fidelity >= min_fidelity:
                return max_bd, result, fidelity

        # If we get here, even χ=256 isn't enough
        return None, None, None

    # Example usage:
    circuit = Circuit(5)
    circuit.add(gates.H(0))
    circuit.add(gates.RY(0, theta=0.5))

    min_bd, result, fidelity = find_min_bond_dimension(circuit, "ZZZZZ")

Sources of Fidelity Loss
------------------------

1. **Bond Dimension Truncation**
   - Most common source
   - Controlled by ``max_bond_dimension`` parameter
   - Larger dimension = better fidelity

2. **Non-Clifford Gate Effects**
   - Circuits with more non-Clifford gates lose fidelity faster
   - MPO must track more quantum information
   - Consider reducing circuit depth

3. **Entanglement Growth**
   - Highly entangled states require larger bond dimensions
   - Area-law entanglement: scales favorably
   - Volume-law entanglement: problematic for large systems

Further Reading
---------------

- :doc:`../api/evolutors` - HSMPO API documentation
- Research papers on tensor network truncation
