"""Where a noisy circuit loses its accuracy: the noise budget of one circuit.

A kicked Ising chain with random angles and a realistic mix of noise:
depolarizing after every RX and CNOT, thermal relaxation on idle qubits, ZZ
crosstalk on the spectators of every CNOT, and asymmetric readout. One call to
``HSMPO.noise_budget`` gives, from one forward and one backward MPO pass, the
change of ``<Z_{n/2} Z_{n/2+1}>`` when any single noise location is removed and
the derivative with respect to every angle. The script saves, for every
location, its rule, qubit, moment and gain; for every angle, the noisy and the
noiseless derivative; and the time of the budget against the time of removing
the locations one by one (on a random subset, extrapolated).

Run with::

    python examples/scripts/noise/noise_budget_map.py --nqubits 20 --steps 6
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
from qibo import gates

sys.path.insert(0, str(Path(__file__).parent))
import benchmark_paulipropagation as bench  # noqa: E402

from mpstab import (  # noqa: E402
    HSMPO,
    DepolarizingError,
    NoiseModel,
    PauliError,
    ReadoutError,
    ThermalRelaxationError,
)
from mpstab.engines import QuimbEngine  # noqa: E402

RULES = {
    "1q gates": lambda m: m.add(DepolarizingError(1e-3), gates.RX),
    "CNOT": lambda m: m.add(PauliError({k: 5e-3 / 3 for k in "XYZ"}), gates.CNOT),
    "idle": lambda m: m.add_idle(
        ThermalRelaxationError(t1=100e-6, t2=80e-6, time=60e-9)
    ),
    "crosstalk": lambda m, chain=None: m.add_crosstalk(
        PauliError({"ZZ": 1e-3}), chain, gates.CNOT
    ),
}


def moments(circuit):
    """In-order layering of the queue, as mpstab's idle rule does it."""
    free, out, last = {}, [], 0
    for gate in circuit.queue:
        m = max([last] + [free.get(q, 0) for q in gate.qubits])
        for q in gate.qubits:
            free[q] = m + 1
        out.append(m)
        last = m
    return np.array(out)


def key(event):
    data = getattr(event, "probs", None)
    if data is None:
        data = tuple(np.round(np.asarray(k), 12).tobytes() for k in event.kraus)
    else:
        data = tuple(sorted(data.items()))
    return (event.after_gate, tuple(event.qubits), type(event).__name__, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--nqubits", type=int, default=20)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--bond", type=int, default=64)
    parser.add_argument("--removals", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("noise_budget_map.npz"))
    args = parser.parse_args()
    n = args.nqubits
    circuit = bench.kicked_ising_layered(n, args.steps, circuit="random")
    chain = [(q, q + 1) for q in range(n - 1)]
    labels = ["I"] * n
    labels[n // 2 - 1] = labels[n // 2] = "Z"
    observable = "".join(labels)

    model = NoiseModel()
    tag = {}
    for name, rule in RULES.items():
        single = (
            rule(NoiseModel(), chain) if name == "crosstalk" else rule(NoiseModel())
        )
        for event in single.events(circuit):
            tag[key(event)] = name
        model = rule(model, chain) if name == "crosstalk" else rule(model)
    model.add(ReadoutError(0.01, 0.03))
    events = model.events(circuit)
    layer = moments(circuit)

    hsmpo = HSMPO(circuit, tn_engine=QuimbEngine(svd_cutoff=1e-12))
    start = time.perf_counter()
    budget = hsmpo.noise_budget(observable, model, operator_bond=args.bond)
    budget_s = time.perf_counter() - start

    rules, qubits, where = [], [], []
    for index in budget.location_event:
        event = events[index]
        rules.append(tag.get(key(event), "other"))
        qubits.append(int(np.mean(event.qubits)))
        anchor = event.after_gate
        where.append(-1 if anchor < 0 else int(layer[anchor]) + (rules[-1] == "idle"))

    # Removing locations one at a time, on a random subset, to time the naive way.
    rng = np.random.default_rng(0)
    subset = rng.choice(
        len(budget.location_event),
        size=min(args.removals, len(budget.location_event)),
        replace=False,
    )
    start = time.perf_counter()
    naive = []
    for s in subset:
        kept = [e for i, e in enumerate(events) if i != budget.location_event[s]]
        value = hsmpo.noisy_expectation(
            observable,
            _ListModel(kept, model),
            method="mpo",
            operator_bond=args.bond,
            split=0.5,
        ).mean
        naive.append(value - budget.mean)
    naive_s = (time.perf_counter() - start) / len(subset) * len(budget.location_event)

    noiseless = np.asarray(hsmpo.gradient(observable))
    noisy = np.zeros(len(noiseless))
    rotation_index = {q: k for k, q in enumerate(bench_rotations(circuit))}
    for source, value in zip(budget.rotation_source, budget.rotation_gradient):
        if source >= 0:
            noisy[rotation_index[source]] = value

    np.savez(
        args.output,
        rule=np.array(rules),
        qubit=np.array(qubits),
        moment=np.array(where),
        gain=budget.location_gain,
        mean=budget.mean,
        noisy_gradient=noisy,
        noiseless_gradient=noiseless,
        budget_s=budget_s,
        naive_s=naive_s,
        check_gain=budget.location_gain[subset],
        check_naive=np.array(naive),
        n_locations=len(budget.location_event),
        fidelity=budget.operator_fidelity,
    )
    print(
        f"{len(budget.location_event)} locations, {len(noisy)} angles: budget {budget_s:.2f} s, "
        f"one by one ~{naive_s:.0f} s; max |gain - naive| "
        f"{np.max(np.abs(budget.location_gain[subset] - naive)):.1e}; saved {args.output}"
    )


def bench_rotations(circuit):
    return [i for i, g in enumerate(circuit.queue) if type(g).__name__ in ("RX", "RZ")]


class _ListModel:
    """A noise model that returns a fixed list of events, plus the readout of another."""

    def __init__(self, events, model):
        self._events = events
        self._model = model

    def events(self, circuit):
        return self._events

    def __getattr__(self, name):
        return getattr(self._model, name)


if __name__ == "__main__":
    main()
