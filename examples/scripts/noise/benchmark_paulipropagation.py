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


def _stress():
    """
    Cases chosen to favour PauliPropagation: a 2D lattice (long bonds for an
    MPS), strong noise (short Pauli strings survive), deep circuits, random
    angles and a global observable. The families are interleaved, smallest
    first, so every curve grows together.
    """
    families = [
        [
            dict(n=n, steps=4, scale=1.0, obs="ZZ_mid", noise=f, circuit="square")
            for n in (9, 12, 16, 20, 25, 36)
            for f in ("pauli", "damping")
        ],
        [
            dict(n=n, steps=6, scale=x, obs="ZZ_mid", noise=f)
            for n in (10, 20, 40)
            for x, f in ((10.0, "pauli"), (30.0, "pauli"), (10.0, "damping"))
        ],
        [dict(n=10, steps=s, scale=1.0, obs="ZZ_mid") for s in (8, 10, 12, 16, 20)],
        [
            dict(n=n, steps=6, scale=1.0, obs="ZZ_mid", circuit="random")
            for n in (8, 12, 20, 40)
        ],
        [dict(n=n, steps=6, scale=1.0, obs="Z_avg") for n in (8, 20, 40)],
    ]
    longest = max(len(f) for f in families)
    return [f[i] for i in range(longest) for f in families if i < len(f)]


SCANS["stress"] = _stress()
SCANS["qubits_core"] = [cfg for cfg in SCANS["qubits"] if cfg["scale"] == 1.0]

#: Fields of a case, with their defaults, so old records keep their keys.
CASE_DEFAULTS = dict(noise="pauli", circuit="chain")


def case_key(record):
    """The case of a record or config, as a hashable tuple."""
    fields = dict(CASE_DEFAULTS, **record)
    return tuple(fields[k] for k in ("n", "steps", "scale", "obs", *CASE_DEFAULTS))


def lattice(n):
    """``rows, cols`` of the most square lattice with ``n`` sites."""
    rows = max(r for r in range(1, int(np.sqrt(n)) + 1) if n % r == 0)
    return rows, n // rows


def bond_layers(n, circuit):
    """Layers of disjoint nearest-neighbour bonds, of a chain or square lattice."""
    if circuit != "square":
        return [[(q, q + 1) for q in range(s, n - 1, 2)] for s in (0, 1)]
    rows, cols = lattice(n)
    horizontal = [
        [
            (q, q + 1)
            for q in range(rows * cols)
            if q % cols % 2 == s and q % cols < cols - 1
        ]
        for s in (0, 1)
    ]
    vertical = [
        [
            (q, q + cols)
            for q in range(rows * cols)
            if q // cols % 2 == s and q // cols < rows - 1
        ]
        for s in (0, 1)
    ]
    return horizontal + vertical


def kicked_ising_layered(
    nqubits,
    n_steps,
    theta_h=0.7,
    theta_z=0.3,
    theta_j=-1.3,
    circuit="chain",
    seed=0,
):
    """
    Kicked Ising with commuting gates of one layer consecutive in the queue,
    on a chain or a square lattice (``"square"``); ``"random"`` is the chain
    with every angle drawn uniformly in ``[0, 2 pi)``.
    """
    from qibo import Circuit, gates

    rng = np.random.default_rng(seed)

    def angle(value):
        return rng.uniform(0, 2 * np.pi) if circuit == "random" else value

    out = Circuit(nqubits)
    for _ in range(n_steps):
        out.add([gates.RX(q, theta=angle(theta_h)) for q in range(nqubits)])
        out.add([gates.RZ(q, theta=angle(theta_z)) for q in range(nqubits)])
        for layer in bond_layers(nqubits, circuit):
            out.add([gates.CNOT(a, b) for a, b in layer])
            out.add([gates.RZ(b, theta=angle(theta_j)) for _, b in layer])
            out.add([gates.CNOT(a, b) for a, b in layer])
    return out


def build(
    n,
    steps,
    scale,
    obs,
    noise="pauli",
    circuit="chain",
    p1q=1e-3,
    p2q=5e-3,
    p0=0.01,
    p1=0.03,
):
    """The circuit, noise model, observable and readout-folded terms of a case."""
    from qibo import gates

    from mpstab import AmplitudeDampingError, NoiseModel, PauliError, ReadoutError

    def local(p):
        if noise == "damping":
            return AmplitudeDampingError(p)
        return PauliError({"X": p / 3, "Y": p / 3, "Z": p / 3})

    model = (
        NoiseModel()
        .add(local(p1q * scale), gates.RX)
        .add(local(p2q * scale), gates.CNOT)
        .add(ReadoutError(p0, p1))
    )
    if obs == "ZZ_mid":
        # Two neighbours in the middle of the chain, or of the lattice's middle row.
        rows, cols = lattice(n) if circuit == "square" else (1, n)
        first = (rows // 2) * cols + cols // 2 - 1
        labels = ["I"] * n
        labels[first] = labels[first + 1] = "Z"
        observable = "".join(labels)
    else:
        observable = {"I" * q + "Z" + "I" * (n - q - 1): 1 / n for q in range(n)}
    constant, terms = model.readout_observable(observable, n)
    circuit = kicked_ising_layered(n, steps, circuit=circuit)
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


def _kraus(event):
    """Kraus operators of an event, on its qubits in their order."""
    from mpstab.models.noise.events import KrausChannel

    if isinstance(event, KrausChannel):
        return [np.asarray(k) for k in event.kraus]
    single = {
        "I": np.eye(2),
        "X": np.array([[0, 1], [1, 0]]),
        "Y": np.array([[0, -1j], [1j, 0]]),
        "Z": np.diag([1.0, -1.0]),
    }

    def matrix(label):
        out = np.eye(1)
        for c in label:
            out = np.kron(out, single[c])
        return out

    rest = 1 - sum(event.probs.values())
    ops = [np.sqrt(rest) * matrix("I" * len(event.qubits))]
    return ops + [np.sqrt(p) * matrix(label) for label, p in event.probs.items()]


def _noisy_queue(circuit, noise):
    """``(gate or None, events)`` in circuit order: initial events, then each gate's."""
    by_gate = {}
    for event in noise.events(circuit):
        by_gate.setdefault(event.after_gate, []).append(event)
    yield None, by_gate.get(-1, [])
    for index, gate in enumerate(circuit.queue):
        yield gate, by_gate.get(index, [])


def _aer_circuit(circuit, noise, terms):
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import SparsePauliOp
    from qiskit_aer.noise import kraus_error

    n = circuit.nqubits
    qc = QuantumCircuit(n)
    for gate, events in _noisy_queue(circuit, noise):
        if gate is not None:
            name = type(gate).__name__.lower()
            if name == "cnot":
                qc.cx(*gate.qubits)
            else:
                getattr(qc, name)(float(gate.parameters[0]), gate.qubits[0])
        for event in events:
            # Qiskit orders a multi-qubit operator little-endian: reverse the qubits.
            qc.append(
                kraus_error(_kraus(event)).to_instruction(), list(event.qubits)[::-1]
            )
    # Qiskit labels are little-endian too.
    observable = SparsePauliOp.from_list(
        [(pauli[::-1], float(c)) for pauli, c in terms.items()]
    )
    return qc, observable


def run_aer_mps(cfg, args):
    """Qiskit Aer's MPS simulator, noise sampled as trajectories (one per shot)."""
    from qiskit_aer import AerSimulator

    circuit, noise, _, constant, terms = build(**cfg)
    qc, observable = _aer_circuit(circuit, noise, terms)
    qc.save_expectation_value(observable, range(circuit.nqubits), pershot=True)
    grid = []
    for bond in (16, 64, 256):
        for shots in (100, 1000, 10000):
            simulator = AerSimulator(
                method="matrix_product_state",
                matrix_product_state_max_bond_dimension=bond,
                seed_simulator=0,
            )
            start = time.perf_counter()
            values = np.real(
                simulator.run(qc, shots=shots).result().data()["expectation_value"]
            )
            wall = time.perf_counter() - start
            grid.append(
                dict(
                    bond=bond,
                    shots=shots,
                    value=float(np.mean(values)) + constant,
                    stderr=float(np.std(values) / np.sqrt(shots)),
                    wall_s=wall,
                )
            )
            if wall > args.budget:
                break
    return dict(grid=grid, peak_rss_MiB=peak_mib())


def run_aer_dm(cfg, args):
    """Qiskit Aer's density-matrix simulator, exact."""
    from qiskit_aer import AerSimulator

    circuit, noise, _, constant, terms = build(**cfg)
    qc, observable = _aer_circuit(circuit, noise, terms)
    qc.save_expectation_value(observable, range(circuit.nqubits))
    simulator = AerSimulator(method="density_matrix")
    start = time.perf_counter()
    value = float(np.real(simulator.run(qc).result().data()["expectation_value"]))
    return dict(
        value=value + constant,
        wall_s=time.perf_counter() - start,
        peak_rss_MiB=peak_mib(),
    )


def run_qulacs_dm(cfg, args):
    """qulacs's density-matrix simulator, exact."""
    from qulacs import DensityMatrix, Observable, QuantumCircuit
    from qulacs.gate import CNOT, CPTP, RX, RZ, DenseMatrix

    circuit, noise, _, constant, terms = build(**cfg)
    n = circuit.nqubits
    qc = QuantumCircuit(n)
    for gate, events in _noisy_queue(circuit, noise):
        if gate is not None:
            name = type(gate).__name__
            if name == "CNOT":
                qc.add_gate(CNOT(*gate.qubits))
            else:
                # qulacs rotates by exp(+i theta P / 2): flip the angle.
                rotation = {"RX": RX, "RZ": RZ}[name]
                qc.add_gate(rotation(gate.qubits[0], -float(gate.parameters[0])))
        for event in events:
            # qulacs orders a multi-qubit matrix with the first target least significant.
            targets = list(event.qubits)[::-1]
            qc.add_gate(CPTP([DenseMatrix(targets, k) for k in _kraus(event)]))
    observable = Observable(n)
    for pauli, c in terms.items():
        observable.add_operator(
            float(c), " ".join(f"{p} {q}" for q, p in enumerate(pauli) if p != "I")
        )
    start = time.perf_counter()
    state = DensityMatrix(n)
    qc.update_quantum_state(state)
    value = observable.get_expectation_value(state)
    return dict(
        value=float(np.real(value)) + constant,
        wall_s=time.perf_counter() - start,
        peak_rss_MiB=peak_mib(),
    )


def _superoperator(kraus):
    """``rho -> sum K rho K^dag`` on the vectorized density matrix, one 4-dim leg per qubit."""
    m = int(np.log2(kraus[0].shape[0]))
    out = 0
    for k in kraus:
        t = np.asarray(k).reshape([2] * 2 * m)
        # K carries the ket (out legs 0..m-1, in legs m..2m-1), conj(K) the bra
        # (2m..3m-1 out, 3m..4m-1 in); pair ket and bra leg of each qubit.
        s = np.einsum(t, list(range(2 * m)), np.conj(t), list(range(2 * m, 4 * m)))
        order = [i for q in range(m) for i in (q, 2 * m + q)]
        order += [i for q in range(m) for i in (m + q, 3 * m + q)]
        out = out + s.transpose(order).reshape(4**m, 4**m)
    return out


def run_dmpo(cfg, args):
    """
    The standard density-MPO simulation, without the Clifford frame: the density
    matrix vectorized as an MPS with a 4-dim leg per qubit (as PastaQ.jl does),
    every gate and channel applied as a superoperator with SVD truncation to the
    bond cap (quimb, long-range gates by swaps).
    """
    import quimb.tensor as qtn

    circuit, noise, _, constant, terms = build(**cfg)
    n = circuit.nqubits
    steps = []
    for gate, events in _noisy_queue(circuit, noise):
        if gate is not None:
            steps.append((_superoperator([gate.matrix()]), gate.qubits))
        for event in events:
            steps.append((_superoperator(_kraus(event)), event.qubits))
    paulis = {
        "I": np.eye(2),
        "X": np.array([[0, 1], [1, 0]]),
        "Y": np.array([[0, -1j], [1j, 0]]),
        "Z": np.diag([1.0, -1.0]),
    }
    grid = []
    for bond in (16, 32, 64, 128, 256):
        start = time.perf_counter()
        rho = qtn.MPS_product_state([np.array([1.0, 0, 0, 0], complex)] * n)
        for matrix, qubits in steps:
            if len(qubits) == 1:
                rho.gate_(matrix, qubits[0], contract=True)
            else:
                rho.gate_with_auto_swap_(
                    matrix, tuple(qubits), max_bond=bond, cutoff=1e-12
                )
        value = constant
        for pauli, c in terms.items():
            # Tr(rho P) = sum_{k, b} rho[k, b] P[b, k]: the vector P^T, conjugated for .H.
            test = qtn.MPS_product_state(
                [np.conj(paulis[p].T.reshape(4)) for p in pauli]
            )
            value += c * float(np.real(test.H @ rho))
        wall = time.perf_counter() - start
        grid.append(
            dict(bond=bond, value=value, wall_s=wall, largest_bond=rho.max_bond())
        )
        if wall > args.budget or rho.max_bond() < bond:
            break
    return dict(grid=grid, peak_rss_MiB=peak_mib())


METHODS = {
    "mpo": run_mpo,
    "sampling": run_sampling,
    "pp": run_pp,
    "dm": run_dm,
    "aer_mps": run_aer_mps,
    "aer_dm": run_aer_dm,
    "qulacs_dm": run_qulacs_dm,
    "dmpo": run_dmpo,
}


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
            done.add((r["method"], case_key(r)))
    configs = []
    for scan in args.scans:
        configs += [cfg for cfg in SCANS[scan] if cfg not in configs]
    for cfg in configs:
        for method in args.methods:
            if method.endswith("dm") and cfg["n"] > args.dm_max:
                continue
            key = (method, case_key(cfg))
            if key in done:
                continue
            if free_memory_percent() < 25:
                sys.exit("memory pressure: stopping")
            python = dict(p.split("=", 1) for p in args.python).get(
                method, sys.executable
            )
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
    parser.add_argument(
        "--python",
        nargs="*",
        default=[],
        help="interpreter of a method's worker, as method=path",
    )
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
