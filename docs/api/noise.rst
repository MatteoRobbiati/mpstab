Noise
=====

Stochastic Pauli noise, including correlated multi-qubit terms, coherent
Pauli-rotation errors, and general channels such as amplitude damping and
thermal relaxation on the HSMPO surrogate; after gates, on the spectators of a
gate (crosstalk), on idle qubits, at preparation and at readout.

Describe the noise with a :class:`~mpstab.models.noise.NoiseModel`, adding errors
rule by rule as in qibo, then call :meth:`~mpstab.HSMPO.noisy_expectation`:

- :meth:`~mpstab.models.noise.NoiseModel.add` puts an error after every matching gate,
  or on the initial state and the measured bits for
  :class:`~mpstab.models.noise.StatePreparationError` and
  :class:`~mpstab.models.noise.ReadoutError`;
- :meth:`~mpstab.models.noise.NoiseModel.add_crosstalk` puts it on the qubits coupled
  to a gate but not acted on by it;
- :meth:`~mpstab.models.noise.NoiseModel.add_idle` puts it on the qubits left idle in
  each moment, or on coupled pairs of them;
- :meth:`~mpstab.models.noise.NoiseModel.add_timed` puts it on chosen qubits or
  coupled pairs at the end of every moment, scaled to the moment's duration,
  whether they are driven or not, as relaxation and an always-on ``ZZ`` do.

:meth:`~mpstab.models.noise.NoiseModel.apply` returns the same noisy circuit as a
qibo density-matrix circuit, for exact reference values on small systems.

Two methods compute the noisy value, each with its own options:

- :class:`~mpstab.models.noise.NoiseMPO`, the default, applies every gate and
  every noise channel exactly to matrix product operators. It is
  deterministic; its only error is their truncation to ``max_bond_dimension``,
  which ``return_error=True`` estimates.
- :class:`~mpstab.models.noise.MonteCarloNoiseSampling` averages over
  realizations of the noise, each a noiseless circuit computed exactly, with
  no shots. Its error, which ``return_error=True`` also returns, is mostly
  statistical.

``NoiseMPO(split=...)`` sets where the two halves of its computation meet.
The noisy density matrix is carried forward from the initial state through
the first ``split`` of the rotation chain, the observable backward through
the rest, and the value is the trace of their product. Every split gives the
same value up to truncation; they differ in the bond dimension they need:

- ``split=0``, the default, carries the observable alone, in the Heisenberg
  picture. Its MPO starts as a few Pauli strings and grows only inside the
  observable's light cone, so local observables and shallow cones keep it
  small, and the noise damps it further. It never has to hold the state,
  which makes it the safe choice.
- ``split=0.5`` halves the depth each MPO crosses. On deep circuits the
  observable's MPO grows with the depth it crosses, and two half-depth MPOs
  can need a smaller bond than one full-depth MPO. The price is the density
  matrix: for a nearly pure state it needs about the square of the state's
  bond dimension. So this loses when the state becomes entangled early and
  the noise is weak, as on narrow, deep circuits with Clifford two-qubit
  couplings.
- ``split=1`` carries the density matrix alone, in the Schrödinger picture.

To choose on a given circuit, run both at the same ``max_bond_dimension`` and
keep the one with the smaller ``truncation_error``, as in the example below.

Many observables of one circuit, as a fit needs, go in one call as a list,
which returns arrays with one value and one error per entry (see below). The
split then also sets what they share: with ``split=0`` each one has its own
Heisenberg pass over its own light cone, with ``split=1`` one density matrix
serves them all and each costs only a trace. The shared density matrix is
much cheaper for many observables but holds the whole state, so it needs a
larger ``max_bond_dimension`` for the same accuracy, the more so the deeper
the circuit: check its ``truncation_error`` before relying on it.

``return_error=True`` estimates that truncation error in one of two ways, set
by ``NoiseMPO(error_estimate=...)``. ``"norm"``, the default, takes it from
the norm the truncations drop, in the same run: cheap and on the safe side,
often by an order of magnitude. ``"doubled_bond"`` runs once more at twice
``max_bond_dimension`` and gives the change of the value, close to its true
error. To choose the bond of a fit, run one of its circuits with
``"doubled_bond"`` and keep the smallest ``max_bond_dimension`` whose errors
are well below the shot noise of the data.

:meth:`~mpstab.HSMPO.noisy_gradient` gives, from the same matrix product
operators, the derivative with respect to every gate angle and every noise
parameter, and the change when each error is removed.

Both take ``observable=`` in the three forms of :mod:`mpstab.hamiltonians`: a
Pauli string, a ``{pauli_string: coefficient}`` dict for a weighted sum, or a
list of observables, such as ``["ZIIZ", "XIIX", {"ZIIZ": 0.5, "XIIX": 0.5}]``,
for one result per entry. With a list, the observables share the compilation
of the noise, and the gradients share the forward pass of the density matrix,
each with its own backward pass.

For the Monte Carlo method, a Pauli fault pulled into the Clifford frame leaves
the tableau unchanged: it
only negates the angle of every later dressed rotation it anticommutes with,
and the sign of the dressed observable if it anticommutes with that too. A noisy
expectation value is then an average of noiseless HSMPO expectation values over
sign patterns of the rotation chain: the patterns with zero and one fault are
summed exactly, those with two or more are sampled. Coherent errors are dressed
like magic gates and join the chain.

A general channel, written in the Pauli basis as
``sum_{A, B} chi[A, B] A rho B``, splits into its diagonal, a Pauli channel
handled as above, and its off-diagonal coherences, which make it non-unital.
A coherence acts on the ket with ``A`` and on the bra with ``B``: it flips
the two chains' signs differently and contributes the transition amplitude
between them, weighted by the complex ``chi[A, B]``. The one-location terms
stay exact; with several locations the sampled weights become a
quasi-probability, whose total exceeds 1 by about the summed ``|chi|`` of the
coherences.

``DepolarizingError(lam)`` follows qibo: on the ``k`` qubits of its gate it
is ``(1 - lam) rho + lam I / 2**k``, probability ``lam / 4**k`` on each
non-identity Pauli. ``lam`` is therefore not the probability of an error,
which is ``3 lam / 4`` on one qubit and ``15 lam / 16`` on two. From the
average gate fidelity ``F`` that randomized benchmarking reports, build it with
:meth:`~mpstab.models.noise.DepolarizingError.from_average_gate_fidelity`,
which sets ``lam = 2 (1 - F)`` for one qubit and ``lam = 4 (1 - F) / 3`` for
two, equivalently ``lam = 1 - p`` with ``p`` the decay parameter. ``F`` must
be the fidelity of the gate, as interleaved randomized benchmarking measures
it, not the fidelity per Clifford of standard randomized benchmarking. It
already includes relaxation, dephasing and coherent errors, so adding
:class:`~mpstab.models.noise.ThermalRelaxationError` or other errors to the
same gates counts them twice.

Readout noise flips a measured ``0`` with probability ``p0`` and a ``1`` with
probability ``p1``: every non-identity factor of a Pauli term on that qubit
becomes ``(1 - p0 - p1) P + (p1 - p0) I``.

**Usage Example**::

    from qibo import gates
    from mpstab import (
        HSMPO,
        CoherentError,
        DepolarizingError,
        MonteCarloNoiseSampling,
        NoiseModel,
        NoiseMPO,
        PauliError,
        ReadoutError,
        StatePreparationError,
        ThermalRelaxationError,
    )
    from mpstab.models.ansatze import KickedIsing

    ansatz = KickedIsing(nqubits=4, n_steps=1, theta_h=0.7, theta_z=0.3)
    surrogate = HSMPO(ansatz)

    noise = NoiseModel()
    noise.add(PauliError({"X": 1e-3, "Y": 1e-3, "Z": 1e-3}))  # every gate, every qubit
    noise.add(DepolarizingError(0.01), gates.CNOT)           # two-qubit depolarizing
    noise.add(PauliError({"ZZ": 0.005}), gates.CNOT)         # correlated dephasing
    noise.add(CoherentError("ZZ", 0.02), gates.CNOT)         # residual coupling
    noise.add(ThermalRelaxationError(t1=100.0, t2=80.0, time=0.05), gates.CNOT)

    chain = [(0, 1), (1, 2), (2, 3)]
    noise.add_crosstalk(CoherentError("ZZ", 0.01), chain, gates.CNOT)
    noise.add_idle(ThermalRelaxationError(t1=100.0, t2=80.0, time=0.02))
    noise.add_idle(CoherentError("ZZ", 0.005).twirled(), coupling=chain)

    noise.add(StatePreparationError(0.005))                  # |0> prepared as |1>
    noise.add(ReadoutError(0.01, 0.03))                      # 1 -> 0 likelier

    # Deterministic, with NoiseMPO by default:
    value, error = surrogate.noisy_expectation(
        observable="ZIIZ", noise=noise, return_error=True
    )
    print(f"noiseless {surrogate.expectation(observable='ZIIZ'):+.4f}")
    print(f"noisy     {value:+.4f} +- {error:.1e}")

    # Where the backward observable meets the forward density matrix:
    # the same value, keep the split with the smaller truncation error.
    for split in (0.0, 0.5):
        value, error = surrogate.noisy_expectation(
            observable="ZIIZ",
            noise=noise,
            method=NoiseMPO(split=split),
            return_error=True,
        )
        print(f"split {split}: {value:+.4f} +- {error:.1e}")

    # The same value as an average over realizations of the noise:
    value, error = surrogate.noisy_expectation(
        observable="ZIIZ",
        noise=noise,
        method=MonteCarloNoiseSampling(n_samples=2000, seed=1),
        return_error=True,
    )
    print(f"sampled   {value:+.4f} +- {error:.1e}")

    # A list: one value per entry, from one density matrix for all of them:
    values, errors = surrogate.noisy_expectation(
        observable=["ZIIZ", "XIIX", {"ZIIZ": 0.5, "ZZII": 0.5}],
        noise=noise,
        method=NoiseMPO(split=1.0),
        return_error=True,
    )
    print(values, errors)

    # Derivatives, and the change when each error is removed:
    gradient = surrogate.noisy_gradient(observable="ZIIZ", noise=noise)
    print(gradient.gate_derivatives, gradient.event_derivatives)
    print(gradient.removal_changes)

    # A list: one gradient per entry, sharing the forward pass:
    gradients = surrogate.noisy_gradient(observable=["ZIIZ", "XIIX"], noise=noise)
    print([gradient.mean for gradient in gradients])

    # Noise-strength sweeps, e.g. for zero-noise extrapolation:
    stronger = noise.scaled(2.0)

Device noise as rules
---------------------

A device's noise model can be written with rules alone, its parameters named
for a fit. :meth:`~mpstab.models.noise.NoiseModel.add_timed` takes the
duration of every gate, per gate class or per gate on given qubits, with an
optional spacing after a gate class. Its moments are qibo's
(``circuit.queue.moments``) of the gates that take time: a gate of duration 0,
such as a virtual ``RZ``, takes no moment; a ``gates.I`` on several qubits is a
barrier between moments; a ``gates.Align(q, delay=...)`` is a wait, such as the one before the
readout, which HSMPO skips. ``on=`` puts a single-qubit error on one qubit of
a pair, whatever the order of the qubits in the gate.

Rules given the same ``parameter=`` name share one parameter:
:meth:`~mpstab.models.noise.NoiseModel.parameters` lists the values,
:meth:`~mpstab.models.noise.NoiseModel.with_parameters` sets them, and
:meth:`~mpstab.HSMPO.noisy_gradient` gives the derivative with respect to
each, one row of the Jacobian of a least-squares fit.
:meth:`~mpstab.models.noise.NoiseModel.to_dict` stores the model as JSON::

    import json

    import numpy as np
    from qibo import Circuit, gates
    from mpstab import (
        HSMPO,
        CoherentError,
        DepolarizingError,
        NoiseModel,
        ThermalRelaxationError,
    )

    chain = [(0, 1), (1, 2), (2, 3)]
    circuit = Circuit(4)
    for q in range(4):
        circuit.add(gates.RX(q, theta=0.7))
    circuit.add(gates.I(0, 1, 2, 3))                # barrier
    for q in range(4):
        circuit.add(gates.RZ(q, theta=0.3))         # virtual: no time
    circuit.add(gates.CZ(0, 1))
    circuit.add(gates.CZ(2, 3))
    circuit.add(gates.I(0, 1, 2, 3))
    circuit.add(gates.CZ(1, 2))
    circuit.add(gates.I(0, 1, 2, 3))
    for q in range(4):
        circuit.add(gates.Align(q, delay=1000))     # wait before the readout, ns

    # Durations in ns: each qubit its pulse, each coupler its CZ.
    durations = {gates.RZ: 0, gates.RX: 40, (gates.RX, 3): 48}
    durations.update({(gates.CZ, edge): time for edge, time in zip(chain, [220, 250, 230])})
    spacing = {gates.CZ: 20}

    noise = NoiseModel()
    for a, b in chain:
        noise.add(CoherentError("Z", 0.0), gates.CZ, qubits=(a, b), on=a,
                  parameter=f"z{a}_{a}{b}")
        noise.add(CoherentError("Z", 0.0), gates.CZ, qubits=(a, b), on=b,
                  parameter=f"z{b}_{a}{b}")
        noise.add(DepolarizingError(0.02), gates.CZ, qubits=(a, b),
                  parameter=f"p{a}{b}")
        noise.add_crosstalk(CoherentError("ZZ", 0.01), coupling=[(a, b)],
                            gate=gates.CZ, parameter=f"phi{a}{b}")
        # Always-on ZZ of 50 kHz: exp(-i pi xi t ZZ / 2), angle pi xi per ns.
        noise.add_timed(CoherentError("ZZ", np.pi * 50e3 * 1e-9), durations=durations,
                        reference=1.0, coupling=[(a, b)], spacing=spacing,
                        parameter=f"xi{a}{b}")
    for q, (t1, t2) in enumerate([(80e3, 60e3), (90e3, 70e3), (70e3, 50e3), (85e3, 90e3)]):
        noise.add_timed(ThermalRelaxationError(t1=t1, t2=t2, time=1.0),
                        durations=durations, reference=1.0, qubits=q,
                        spacing=spacing, parameter="relax")

    surrogate = HSMPO(circuit)
    gradients = surrogate.noisy_gradient(observable=["ZIII", "ZZII"], noise=noise)
    jacobian = np.array([
        [gradient.parameter_derivatives[name] for name in noise.parameters()]
        for gradient in gradients
    ])
    print(jacobian.shape)  # (2, 16)

    # One step of a fit, then the model stored next to its data.
    fitted = noise.with_parameters({"relax": 1.1, "xi12": np.pi * 60e3 * 1e-9})
    stored = json.dumps(fitted.to_dict())
    print(NoiseModel.from_dict(json.loads(stored)).parameters()["relax"])  # 1.1

.. automodule:: mpstab.models.noise.model
   :members: NoiseModel, PauliError, DepolarizingError, CoherentError, KrausError,
      AmplitudeDampingError, ThermalRelaxationError, StatePreparationError,
      ReadoutError

.. autoclass:: mpstab.models.noise.NoiseMPO

.. autoclass:: mpstab.models.noise.MonteCarloNoiseSampling

.. autoclass:: mpstab.models.noise.NoisyExpectation

.. autoclass:: mpstab.models.noise.NoiseGradient

Low-level interface
-------------------

:meth:`~mpstab.HSMPO.noisy_expectation` resolves the model into noise events
placed by gate index, compiles them into the Clifford frame and runs the
chosen method. The steps are available on their own.

.. automodule:: mpstab.models.noise.events
   :members:
   :show-inheritance:

.. automodule:: mpstab.models.noise.compile
   :members:

.. automodule:: mpstab.models.noise.noise_mpo
   :members: noise_mpo_expectation, noise_mpo_expectations, noise_gradient

.. automodule:: mpstab.models.noise.mc_noise_estimator
   :members: monte_carlo_expectation

The :doc:`../tutorials/noise` tutorial compares these values against an exact
density-matrix simulation.
