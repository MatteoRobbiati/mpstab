"""Gradients of a noisy expectation value: mpstab against the usual tools.

The circuit is the kicked Ising chain of ``benchmark_paulipropagation.py`` with
every rotation angle drawn at random (``circuit="random"``), so that every gate
is a parameter, with depolarizing or amplitude-damping noise after every RX and
CNOT. The quantity is the gradient of ``<Z_{n/2} Z_{n/2+1}>`` of the noisy
circuit with respect to every rotation angle. Methods, each in its own process
and timed after a warm-up:

- ``mpstab``: ``HSMPO.noise_budget``, one forward density MPO and one backward
  observable MPO, over bond caps; it also returns the change of the value when
  any single noise location is removed, at no extra cost;
- ``pennylane``: ``default.mixed`` with JAX backpropagation, jitted; the
  compilation is reported apart from the steady-state gradient;
- ``dm_psr``: the parameter-shift rule on qulacs density matrices, two
  simulations per angle; this is the exact reference;
- ``dmpo_psr``: the parameter-shift rule on the density MPO without the
  Clifford frame (``run_dmpo`` of the other script), over bond caps;
- ``pp``: PauliPropagation.jl with ReverseDiff: a compiled tape with no
  coefficient threshold over ``max_weight``, and an uncompiled tape (recorded
  at every call) over ``min_abs_coeff``.

The error of a gradient is ``|g - g_ref| / |g_ref|`` with the parameter-shift
density matrix as reference. Results append to a ``.jsonl`` file.

Run with::

    python examples/scripts/noise/benchmark_noisy_gradients.py --python pennylane=... pp=...
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import benchmark_paulipropagation as bench  # noqa: E402

OUTPUT = Path(__file__).with_name("benchmark_noisy_gradients.jsonl")
BONDS = (16, 32, 64, 128)
CASES = [
    dict(n=n, steps=s, scale=1.0, obs="ZZ_mid", noise=f, circuit="random")
    for s in (4,)
    for n in (6, 8, 10, 12, 16, 20, 30, 40)
    for f in ("pauli", "damping")
]


def build(cfg):
    """Circuit, noise model and observable terms, without readout."""
    circuit, noise, _, constant, terms = bench.build(**cfg, p0=0.0, p1=0.0)
    return circuit, noise, constant, terms


def rotations(circuit):
    """Queue indices of the rotation gates: the parameters, in order."""
    return [i for i, g in enumerate(circuit.queue) if type(g).__name__ in ("RX", "RZ")]


def warm(method):
    METHODS[method](dict(n=4, steps=1, scale=1.0, obs="ZZ_mid", circuit="random"), None)


# -- Methods ------------------------------------------------------------------------


def run_mpstab(cfg, args):
    from mpstab import HSMPO
    from mpstab.engines import QuimbEngine

    circuit, noise, _, terms = build(cfg)
    params = rotations(circuit)
    grid = []
    for bond in BONDS if args else (16,):
        start = time.perf_counter()
        hsmpo = HSMPO(circuit, tn_engine=QuimbEngine(svd_cutoff=1e-12))
        budget = hsmpo.noise_budget(terms, noise, operator_bond=bond)
        wall = time.perf_counter() - start
        gradient = np.zeros(len(params))
        index = {q: k for k, q in enumerate(params)}
        for source, value in zip(budget.rotation_source, budget.rotation_gradient):
            if source >= 0:
                gradient[index[source]] = value
        grid.append(
            dict(
                bond=bond,
                wall_s=wall,
                gradient=gradient.tolist(),
                value=budget.mean,
                fidelity=budget.operator_fidelity,
                n_locations=len(budget.location_gain),
            )
        )
    return dict(grid=grid)


def _shifted(circuit, k, shift):
    """A copy of the circuit with the angle of queue gate ``k`` shifted."""
    copy = circuit.copy(deep=True)
    gate = copy.queue[k]
    gate.parameters = (float(gate.parameters[0]) + shift,)
    return copy


def _qulacs_value(circuit, noise, constant, terms):
    from qulacs import DensityMatrix, Observable, QuantumCircuit
    from qulacs.gate import CNOT, CPTP, RX, RZ, DenseMatrix

    n = circuit.nqubits
    qc = QuantumCircuit(n)
    for gate, events in bench._noisy_queue(circuit, noise):
        if gate is not None:
            name = type(gate).__name__
            if name == "CNOT":
                qc.add_gate(CNOT(*gate.qubits))
            else:
                rotation = {"RX": RX, "RZ": RZ}[name]
                qc.add_gate(rotation(gate.qubits[0], -float(gate.parameters[0])))
        for event in events:
            targets = list(event.qubits)[::-1]
            qc.add_gate(CPTP([DenseMatrix(targets, k) for k in bench._kraus(event)]))
    observable = Observable(n)
    for pauli, c in terms.items():
        observable.add_operator(
            float(c), " ".join(f"{p} {q}" for q, p in enumerate(pauli) if p != "I")
        )
    state = DensityMatrix(n)
    qc.update_quantum_state(state)
    return float(np.real(observable.get_expectation_value(state))) + constant


def run_dm_psr(cfg, args):
    circuit, noise, constant, terms = build(cfg)
    start = time.perf_counter()
    gradient = []
    for k in rotations(circuit):
        plus = _qulacs_value(_shifted(circuit, k, np.pi / 2), noise, constant, terms)
        minus = _qulacs_value(_shifted(circuit, k, -np.pi / 2), noise, constant, terms)
        gradient.append((plus - minus) / 2)
    value = _qulacs_value(circuit, noise, constant, terms)
    return dict(wall_s=time.perf_counter() - start, gradient=gradient, value=value)


def run_dmpo_psr(cfg, args):
    circuit, noise, constant, terms = build(cfg)
    params = rotations(circuit)
    grid = []

    class Options:
        budget = float("inf")

    for bond in BONDS if args else (16,):

        def value(c):
            # run_dmpo takes a config; evaluate one bond on a given circuit.
            return _dmpo_value(c, noise, constant, terms, bond)

        start = time.perf_counter()
        gradient = []
        for k in params:
            gradient.append(
                (
                    value(_shifted(circuit, k, np.pi / 2))
                    - value(_shifted(circuit, k, -np.pi / 2))
                )
                / 2
            )
            if args and time.perf_counter() - start > args.budget:
                break
        wall = time.perf_counter() - start
        complete = len(gradient) == len(params)
        grid.append(
            dict(
                bond=bond,
                wall_s=wall if complete else wall * len(params) / len(gradient),
                extrapolated=not complete,
                gradient=gradient if complete else None,
            )
        )
        if not complete:
            break
    return dict(grid=grid)


def _dmpo_value(circuit, noise, constant, terms, bond):
    import quimb.tensor as qtn

    paulis = {
        "I": np.eye(2),
        "X": np.array([[0, 1], [1, 0]]),
        "Y": np.array([[0, -1j], [1j, 0]]),
        "Z": np.diag([1.0, -1.0]),
    }
    rho = qtn.MPS_product_state([np.array([1.0, 0, 0, 0], complex)] * circuit.nqubits)
    for gate, events in bench._noisy_queue(circuit, noise):
        steps = []
        if gate is not None:
            steps.append((bench._superoperator([gate.matrix()]), gate.qubits))
        steps += [(bench._superoperator(bench._kraus(e)), e.qubits) for e in events]
        for matrix, qubits in steps:
            if len(qubits) == 1:
                rho.gate_(matrix, qubits[0], contract=True)
            else:
                rho.gate_with_auto_swap_(
                    matrix, tuple(qubits), max_bond=bond, cutoff=1e-12
                )
    value = constant
    for pauli, c in terms.items():
        test = qtn.MPS_product_state([np.conj(paulis[p].T.reshape(4)) for p in pauli])
        value += c * float(np.real(test.H @ rho))
    return value


def run_pennylane(cfg, args):
    import jax
    import pennylane as qml

    jax.config.update("jax_enable_x64", True)
    circuit, noise, constant, terms = build(cfg)
    n = circuit.nqubits
    params = rotations(circuit)
    queue = list(bench._noisy_queue(circuit, noise))
    device = qml.device("default.mixed", wires=n)
    observable = qml.Hamiltonian(
        [float(c) for c in terms.values()],
        [
            qml.prod(*[getattr(qml, p)(q) for q, p in enumerate(pauli) if p != "I"])
            for pauli in terms
        ],
    )

    @qml.qnode(device, interface="jax", diff_method="backprop")
    def energy(thetas):
        k = 0
        for gate, events in queue:
            if gate is not None:
                name = type(gate).__name__
                if name == "CNOT":
                    qml.CNOT(wires=list(gate.qubits))
                else:
                    getattr(qml, name)(thetas[k], wires=gate.qubits[0])
                    k += 1
            for event in events:
                qml.QubitChannel(bench._kraus(event), wires=list(event.qubits))
        return qml.expval(observable)

    thetas = jax.numpy.array([float(circuit.queue[k].parameters[0]) for k in params])
    grad = jax.jit(jax.grad(energy))
    start = time.perf_counter()
    grad(thetas).block_until_ready()
    compile_s = time.perf_counter() - start
    start = time.perf_counter()
    gradient = grad(thetas).block_until_ready()
    return dict(
        compile_s=compile_s,
        wall_s=time.perf_counter() - start,
        gradient=np.asarray(gradient).tolist(),
    )


def run_pp(cfg, args):
    import juliapkg

    juliapkg.add("ReverseDiff", "37e2e3b7-166d-5795-8a7a-e32c996b4267")
    juliapkg.resolve()
    from juliacall import Main as jl

    jl.seval("using PauliPropagation, ReverseDiff")
    jl.seval("using ReverseDiff: GradientTape, gradient!, compile")
    jl.seval(bench._AMPLITUDE_DAMPING_FIX)
    circuit, noise, constant, terms = build(cfg)
    n = circuit.nqubits
    items, thetas = [], []
    for gate, events in bench._noisy_queue(circuit, noise):
        if gate is not None:
            name = type(gate).__name__
            q = [x + 1 for x in gate.qubits]
            if name == "CNOT":
                items.append(f"CliffordGate(:CNOT, {q})")
            else:
                items.append(f"PauliRotation(:{name[1]}, {q[0]})")
                thetas.append(float(gate.parameters[0]))
        items += [g for e in events for g in bench._pp_noise(e)]
    jl.seval("circ = Gate[" + ", ".join(items) + "]")
    jl.seval(f"thetas = Float64[{', '.join(repr(t) for t in thetas)}]")
    adds = []
    for pauli, c in terms.items():
        support = [q for q, p in enumerate(pauli) if p != "I"]
        adds.append(
            f"add!(H, [{', '.join(':' + pauli[q] for q in support)}], "
            f"[{', '.join(str(q + 1) for q in support)}], T({float(c)!r}))"
        )
    body = "; ".join(adds)
    grid = []
    for max_weight in ("Inf", "8", "6"):
        jl.seval(
            f"""
            function loss(th)
                T = eltype(th); H = PauliSum(T, {n}); {body}
                out = propagate!(circ, H, th; max_weight={max_weight}, min_abs_coeff=0.0)
                return overlapwithzero(out)
            end"""
        )
        start = time.perf_counter()
        jl.seval("tape = compile(GradientTape(loss, thetas)); buf = similar(thetas)")
        compile_s = time.perf_counter() - start
        start = time.perf_counter()
        jl.seval("gradient!(buf, tape, thetas)")
        grid.append(
            dict(
                mode="compiled",
                max_weight=max_weight,
                compile_s=compile_s,
                wall_s=time.perf_counter() - start,
                gradient=list(jl.seval("collect(buf)")),
            )
        )
        if args and compile_s > args.budget:
            break
    for exponent in (3, 4, 5, 6, 8):
        coeff = 10.0**-exponent
        jl.seval(
            f"""
            function loss(th)
                T = eltype(th); H = PauliSum(T, {n}); {body}
                out = propagate!(circ, H, th; min_abs_coeff={coeff!r})
                return overlapwithzero(out)
            end"""
        )
        jl.seval("ReverseDiff.gradient(loss, thetas)")  # compile the methods
        start = time.perf_counter()
        gradient = list(jl.seval("ReverseDiff.gradient(loss, thetas)"))
        wall = time.perf_counter() - start
        grid.append(
            dict(mode="recorded", min_abs_coeff=coeff, wall_s=wall, gradient=gradient)
        )
        if args and wall > args.budget:
            break
    return dict(grid=grid)


METHODS = {
    "mpstab": run_mpstab,
    "dm_psr": run_dm_psr,
    "dmpo_psr": run_dmpo_psr,
    "pennylane": run_pennylane,
    "pp": run_pp,
}


# -- Driver -------------------------------------------------------------------------


def drive(args):
    done = set()
    if args.output.exists():
        for line in args.output.read_text().splitlines():
            r = json.loads(line)
            done.add((r["method"], bench.case_key(r)))
    pythons = dict(p.split("=", 1) for p in args.python)
    for cfg in CASES:
        for method in args.methods:
            if method in ("dm_psr", "pennylane") and cfg["n"] > args.dm_max:
                continue
            if (method, bench.case_key(cfg)) in done:
                continue
            if bench.free_memory_percent() < 25:
                sys.exit("memory pressure: stopping")
            command = [
                pythons.get(method, sys.executable),
                __file__,
                "--worker",
                method,
                "--cfg",
                json.dumps(cfg),
                "--budget",
                str(args.budget),
            ]
            start = time.perf_counter()
            try:
                process = subprocess.run(
                    command, capture_output=True, text=True, timeout=args.timeout
                )
                lines = [l for l in process.stdout.splitlines() if l.startswith("{")]
                payload = (
                    json.loads(lines[-1])
                    if lines
                    else dict(error=process.stderr[-600:])
                )
            except subprocess.TimeoutExpired:
                payload = dict(error=f"timeout {args.timeout}s")
            record = dict(
                method=method, **cfg, total_s=time.perf_counter() - start, **payload
            )
            with args.output.open("a") as f:
                f.write(json.dumps(record) + "\n")
            print(
                f"{method:10s} {cfg} {record['total_s']:.0f}s"
                + (f" ERROR {payload['error'][-200:]}" if "error" in payload else ""),
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--methods", nargs="+", default=list(METHODS))
    parser.add_argument("--python", nargs="*", default=[], help="method=interpreter")
    parser.add_argument("--budget", type=float, default=120.0)
    parser.add_argument("--dm-max", type=int, default=12)
    parser.add_argument("--timeout", type=float, default=1800)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--worker")
    parser.add_argument("--cfg")
    args = parser.parse_args()
    if args.worker:
        warm(args.worker)
        print(json.dumps(METHODS[args.worker](json.loads(args.cfg), args)))
        return
    drive(args)


if __name__ == "__main__":
    main()
