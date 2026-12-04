"""mpstab's noisy estimators against PauliPropagation.jl, as time to a target error.

Model, the same for every method: a kicked Ising chain queued layer by layer
(RX and RZ kicks, RZZ as CNOT RZ CNOT on even then odd bonds), noise on every
qubit of every RX (strength ``1e-3 * scale``) and of every CNOT
(``5e-3 * scale``), and a readout error on every qubit. The noise is
single-qubit depolarizing ``PauliError({X, Y, Z: p/3})`` (``"pauli"``) or
amplitude damping ``AmplitudeDampingError(gamma)``, which is not unital
(``"damping"``). Readout acts on the measured bits, so every
method gets the same readout-folded observable: a constant plus Pauli terms.

Methods, each in its own subprocess, timed after imports and a warm-up run:

- ``mpo``: ``HSMPO.noisy_expectation(method="mpo")`` over a grid of operator
  bonds and of ``split`` (0: observable backward only; 0.5: meeting the
  density matrix halfway);
- ``sampling``: ``first_order="adjoint"`` with control variates, run to each
  standard error of ``TARGETS``;
- ``pp``: PauliPropagation.jl through juliacall, over ``min_abs_coeff`` (loose
  to tight) and ``max_weight`` (Inf, 10, 6); a setting slower than
  ``--budget`` stops the tighter ones. Its ``AmplitudeDampingNoise`` is
  patched: version 0.4.1 sets a damped ``X`` or ``Y`` coefficient to
  ``sqrt(1 - gamma)`` instead of multiplying it by that;
- ``dm``: the qibo density matrix, up to ``--dm-max`` qubits.

The time to an error ``eps`` is that of the fastest setting within ``eps`` of
the reference: the density matrix where it runs, otherwise the tightest MPO
setting, checked against the tightest PauliPropagation one. Results append to
a ``.jsonl`` file, so an interrupted run resumes.

PauliPropagation.jl comes from ``juliacall`` and ``juliapkg``, which mpstab
does not depend on. A run stops when the free memory reported by
``memory_pressure`` (macOS) drops below 25%.

Run with::

    python examples/scripts/noise/benchmark_paulipropagation.py --scans steps scale
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

OUTPUT = Path(__file__).with_name("benchmark_paulipropagation.jsonl")
OPERATOR_BONDS = (16, 32, 64, 128)
SPLITS = (0.0, 0.5)
TARGETS = (1e-3, 1e-4)

SCANS = {
    "steps": [
        dict(n=20, steps=s, scale=1.0, obs="ZZ_mid") for s in (2, 4, 6, 8, 10, 12)
    ],
    "scale": [dict(n=20, steps=8, scale=x, obs="ZZ_mid") for x in (0.1, 0.3, 1.0, 3.0)],
    "n": [
        dict(n=n, steps=s, scale=1.0, obs=o)
        for o in ("ZZ_mid", "Z_avg")
        for s in (4, 8)
        for n in (12, 20, 30, 40)
    ],
    # Width first, so every curve grows together.
    "qubits": [
        dict(n=n, steps=6, scale=x, obs="ZZ_mid", noise=family)
        for n in (4, 6, 8, 10, 12, 16, 20, 30, 40, 60)
        for family in ("pauli", "damping")
        for x in (0.1, 1.0, 3.0)
    ],
}


def kicked_ising_layered(nqubits, n_steps, theta_h=0.7, theta_z=0.3, theta_j=-1.3):
    """Kicked Ising with commuting gates of one layer consecutive in the queue."""
    from qibo import Circuit, gates

    circuit = Circuit(nqubits)
    bonds = [[(q, q + 1) for q in range(s, nqubits - 1, 2)] for s in (0, 1)]
    for _ in range(n_steps):
        circuit.add([gates.RX(q, theta=theta_h) for q in range(nqubits)])
        circuit.add([gates.RZ(q, theta=theta_z) for q in range(nqubits)])
        for layer in bonds:
            circuit.add([gates.CNOT(a, b) for a, b in layer])
            circuit.add([gates.RZ(b, theta=theta_j) for _, b in layer])
            circuit.add([gates.CNOT(a, b) for a, b in layer])
    return circuit


def build(n, steps, scale, obs, noise="pauli", p1q=1e-3, p2q=5e-3, p0=0.01, p1=0.03):
    """The circuit, noise model, observable and readout-folded terms of a case."""
    from qibo import gates

    from mpstab import AmplitudeDampingError, NoiseModel, PauliError, ReadoutError

    def local(p):
        if noise == "damping":
            return AmplitudeDampingError(p)
        return PauliError({"X": p / 3, "Y": p / 3, "Z": p / 3})

    circuit = kicked_ising_layered(n, steps)
    model = (
        NoiseModel()
        .add(local(p1q * scale), gates.RX)
        .add(local(p2q * scale), gates.CNOT)
        .add(ReadoutError(p0, p1))
    )
    if obs == "ZZ_mid":
        labels = ["I"] * n
        labels[n // 2 - 1] = labels[n // 2] = "Z"
        observable = "".join(labels)
    else:
        observable = {"I" * q + "Z" + "I" * (n - q - 1): 1 / n for q in range(n)}
    constant, terms = model.readout_observable(observable, n)
    return circuit, model, observable, constant, terms


def peak_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


# -- Methods, run inside the worker process ----------------------------------------


def _surrogate(circuit):
    from mpstab import HSMPO
    from mpstab.engines import QuimbEngine

    return HSMPO(circuit, tn_engine=QuimbEngine(svd_cutoff=1e-12))


def _warm_up(**options):
    circuit, noise, observable, _, _ = build(4, 1, 1.0, "ZZ_mid")
    _surrogate(circuit).noisy_expectation(observable, noise, **options)


def run_mpo(cfg, args):
    _warm_up(method="mpo")
    circuit, noise, observable, _, _ = build(**cfg)
    grid = []
    for split in SPLITS:
        for bond in OPERATOR_BONDS:
            start = time.perf_counter()
            result = _surrogate(circuit).noisy_expectation(
                observable, noise, method="mpo", operator_bond=bond, split=split
            )
            grid.append(
                dict(
                    split=split,
                    bond=bond,
                    value=result.mean,
                    wall_s=time.perf_counter() - start,
                    largest_bond=result.operator_bond,
                    fidelity=result.operator_fidelity,
                )
            )
    return dict(grid=grid, peak_rss_MiB=peak_mib())


def run_sampling(cfg, args):
    options = dict(first_order="adjoint", control_variates=True)
    _warm_up(n_samples=100, **options)
    circuit, noise, observable, _, _ = build(**cfg)
    runs = []
    for target in TARGETS:
        start = time.perf_counter()
        result = _surrogate(circuit).noisy_expectation(
            observable,
            noise,
            n_samples=args.max_samples,
            seed=0,
            target_stderr=target,
            **options,
        )
        runs.append(
            dict(
                target=target,
                value=result.mean,
                stderr=result.stderr,
                samples=result.n_samples,
                wall_s=time.perf_counter() - start,
            )
        )
    return dict(runs=runs, peak_rss_MiB=peak_mib())


def _pp_gate(gate):
    q = [x + 1 for x in gate.qubits]
    name = type(gate).__name__
    if name in ("RX", "RY", "RZ"):
        return [f"PauliRotation(:{name[1]}, {q[0]}, {float(gate.parameters[0])!r})"]
    if name == "CNOT":
        return [f"CliffordGate(:CNOT, {q})"]
    raise NotImplementedError(name)


#: PauliPropagation 0.4.1's amplitude damping with the damped X and Y
#: coefficients multiplied by ``sqrt(1 - gamma)``, as they should be.
_AMPLITUDE_DAMPING_FIX = """
function PauliPropagation.applytoall!(gate::AmplitudeDampingNoise, gamma, psum, aux_psum; kwargs...)
    PauliPropagation._check_noise_strength(AmplitudeDampingNoise, gamma)
    for (pstr, coeff) in psum
        pauli = getpauli(pstr, gate.qind)
        if pauli == 0
            continue
        elseif pauli == 1 || pauli == 2
            set!(psum, pstr, coeff * sqrt(1 - gamma))
        else
            set!(psum, pstr, (1 - gamma) * coeff)
            add!(aux_psum, setpauli(pstr, 0, gate.qind), gamma * coeff)
        end
    end
    return
end
"""


def _pp_noise(event):
    from mpstab.models.noise.events import KrausChannel

    (q,) = event.qubits
    if isinstance(event, KrausChannel):
        # Amplitude damping: K1 = sqrt(gamma) |0><1|.
        gamma = float(abs(event.kraus[1][0, 1]) ** 2)
        return [f"AmplitudeDampingNoise({q + 1}, {gamma!r})"]
    # Single-qubit depolarizing {X, Y, Z: p/3} has Pauli eigenvalue 1 - 4p/3,
    # which is PauliPropagation's DepolarizingNoise(q, 4p/3).
    probs = [event.probs.get(k, 0.0) for k in "XYZ"]
    if not np.allclose(probs, probs[0]):
        raise NotImplementedError("only symmetric single-qubit depolarizing")
    return [f"DepolarizingNoise({q + 1}, {4 * probs[0]!r})"]


def run_pp(cfg, args):
    from juliacall import Main as jl

    jl.seval("using PauliPropagation")
    jl.seval(_AMPLITUDE_DAMPING_FIX)
    circuit, noise, _, constant, terms = build(**cfg)
    by_gate = {}
    for event in noise.events(circuit):
        by_gate.setdefault(event.after_gate, []).append(event)
    items = [g for e in by_gate.get(-1, ()) for g in _pp_noise(e)]
    for index, gate in enumerate(circuit.queue):
        items += _pp_gate(gate)
        items += [g for e in by_gate.get(index, ()) for g in _pp_noise(e)]
    jl.seval("circ = Gate[" + ", ".join(items) + "]")
    lines = [f"let H = PauliSum({circuit.nqubits})"]
    for pauli, c in terms.items():
        support = [q for q, p in enumerate(pauli) if p != "I"]
        lines.append(
            f"add!(H, [{', '.join(':' + pauli[q] for q in support)}], "
            f"[{', '.join(str(q + 1) for q in support)}], {float(c)!r})"
        )
    jl.seval("obs = " + "; ".join(lines) + "; H end")
    jl.seval("overlapwithzero(propagate(circ, obs; min_abs_coeff=1e-1))")  # compile
    grid = []
    for max_weight in ("Inf", "10", "6"):
        for exponent in range(2, 10):
            coeff = 10.0**-exponent
            start = time.perf_counter()
            value = float(
                jl.seval(
                    f"begin out = propagate(circ, obs; max_weight={max_weight}, "
                    f"min_abs_coeff={coeff!r}); overlapwithzero(out) end"
                )
            )
            wall = time.perf_counter() - start
            grid.append(
                dict(
                    max_weight=max_weight,
                    min_abs_coeff=coeff,
                    value=value + constant,
                    wall_s=wall,
                    n_strings=int(jl.seval("length(out)")),
                )
            )
            if wall > args.budget or peak_mib() > args.max_rss_mib:
                break
    return dict(grid=grid, peak_rss_MiB=peak_mib())


def run_dm(cfg, args):
    circuit, noise, _, constant, terms = build(**cfg)
    start = time.perf_counter()
    rho = np.asarray(noise.apply(circuit)().state())
    n = circuit.nqubits
    index = np.arange(2**n)
    value = constant
    for pauli, c in terms.items():
        signs = np.ones(2**n)
        for q, p in enumerate(pauli):
            if p == "Z":
                signs *= 1 - 2 * ((index >> (n - 1 - q)) & 1)
        value += c * float(np.real(np.diagonal(rho) @ signs))
    return dict(
        value=value, wall_s=time.perf_counter() - start, peak_rss_MiB=peak_mib()
    )


METHODS = {"mpo": run_mpo, "sampling": run_sampling, "pp": run_pp, "dm": run_dm}


# -- Driver -----------------------------------------------------------------------


def free_memory_percent():
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if "free percentage" in line:
            return int(line.rsplit(":", 1)[1].strip().rstrip("%"))
    return 100


def drive(args):
    done = set()
    if args.output.exists():
        for line in args.output.read_text().splitlines():
            r = json.loads(line)
            done.add(
                (
                    r["method"],
                    r["n"],
                    r["steps"],
                    r["scale"],
                    r["obs"],
                    r.get("noise", "pauli"),
                )
            )
    configs = []
    for scan in args.scans:
        configs += [cfg for cfg in SCANS[scan] if cfg not in configs]
    for cfg in configs:
        for method in args.methods:
            if method == "dm" and cfg["n"] > args.dm_max:
                continue
            key = (
                method,
                cfg["n"],
                cfg["steps"],
                cfg["scale"],
                cfg["obs"],
                cfg.get("noise", "pauli"),
            )
            if key in done:
                continue
            if free_memory_percent() < 25:
                sys.exit("memory pressure: stopping")
            python = args.julia_python if method == "pp" else sys.executable
            command = [
                python,
                __file__,
                "--worker",
                method,
                "--cfg",
                json.dumps(cfg),
                "--budget",
                str(args.budget),
                "--max-rss-mib",
                str(args.max_rss_mib),
                "--max-samples",
                str(args.max_samples),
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
                f"{method:8s} {cfg} {record['total_s']:.0f}s"
                + (f" ERROR {payload['error'][-200:]}" if "error" in payload else ""),
                flush=True,
            )
        if args.plot_command:
            subprocess.run(args.plot_command, shell=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--scans", nargs="+", default=["steps"], choices=list(SCANS))
    parser.add_argument("--methods", nargs="+", default=["dm", "mpo", "sampling", "pp"])
    parser.add_argument("--julia-python", default=sys.executable)
    parser.add_argument("--budget", type=float, default=60.0)
    parser.add_argument("--max-rss-mib", type=float, default=6000)
    parser.add_argument("--max-samples", type=int, default=5000)
    parser.add_argument("--dm-max", type=int, default=12)
    parser.add_argument("--timeout", type=float, default=1200)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument(
        "--plot-command", help="shell command run after every case, e.g. a plot"
    )
    parser.add_argument("--worker")
    parser.add_argument("--cfg")
    args = parser.parse_args()
    if args.worker:
        print(json.dumps(METHODS[args.worker](json.loads(args.cfg), args)))
        return
    drive(args)


if __name__ == "__main__":
    main()
