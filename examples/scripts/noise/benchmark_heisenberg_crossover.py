"""Noisy Heisenberg MPO against fault-pattern sampling, as the noise grows.

For kicked Ising chains under depolarizing noise, and under idle amplitude
damping on top of it, each case runs

- the sampling estimator at its fastest (``first_order="adjoint"``, control
  variates) until its standard error reaches ``TARGET_STDERR``;
- the noisy Heisenberg MPO (``method="mpo"``) at each operator bond of
  ``OPERATOR_BONDS``,

and records time, value, standard error or truncation fidelity, against the
total fault probability ``lam`` of the light cone. Up to ``REFERENCE_QUBITS``
qubits the qibo density matrix gives the exact value. Results go to an
``.npz`` file; ``plot_heisenberg_crossover.py`` draws them.

Run with::

    python examples/scripts/noise/benchmark_heisenberg_crossover.py
    python examples/scripts/noise/benchmark_heisenberg_crossover.py --qubits 10
"""

import argparse
import time
from pathlib import Path

import numpy as np
from benchmark_noise_methods import (
    MAX_BOND,
    REFERENCE_QUBITS,
    cone_size,
    exact_value,
    kicked_ising,
    observable,
)

from mpstab import HSMPO, AmplitudeDampingError, DepolarizingError, NoiseModel

DEPOLARIZING = (1e-4, 1e-3, 5e-3, 2e-2)
DAMPING = (1e-3, 5e-3, 2e-2)
OPERATOR_BONDS = (16, 32, 64, 128)
TARGET_STDERR = 1e-4
MAX_SAMPLES = 5000
OUTPUT = Path(__file__).with_name("benchmark_heisenberg_crossover.npz")


def noise_models():
    for p in DEPOLARIZING:
        yield "depolarizing", p, NoiseModel().add(DepolarizingError(p))
    for gamma in DAMPING:
        noise = NoiseModel().add(DepolarizingError(1e-3))
        yield "damping", gamma, noise.add_idle(AmplitudeDampingError(gamma))


def run(nqubits, n_steps, kind, noise_kind, strength, noise, reference):
    ansatz = kicked_ising(nqubits, n_steps)
    hsmpo = HSMPO(ansatz, max_bond_dimension=MAX_BOND)
    terms = observable(kind, nqubits)
    n_rotations, n_faults, lam, n_coherences = cone_size(hsmpo, noise, terms)

    start = time.perf_counter()
    sampled = hsmpo.noisy_expectation(
        terms,
        noise,
        n_samples=MAX_SAMPLES,
        seed=0,
        first_order="adjoint",
        control_variates=True,
        target_stderr=TARGET_STDERR,
    )
    sampling_time = time.perf_counter() - start

    mpo = []
    for bond in OPERATOR_BONDS:
        start = time.perf_counter()
        result = hsmpo.noisy_expectation(terms, noise, method="mpo", operator_bond=bond)
        mpo.append(
            (
                result.mean,
                time.perf_counter() - start,
                result.operator_bond,
                result.operator_fidelity,
            )
        )
    mpo = np.array(mpo)

    exact = np.nan
    if reference and nqubits <= REFERENCE_QUBITS:
        exact = float(exact_value(ansatz.circuit, noise, terms))
    return {
        "nqubits": nqubits,
        "n_steps": n_steps,
        "observable": kind,
        "noise": noise_kind,
        "strength": strength,
        "n_rotations": n_rotations,
        "n_faults": n_faults,
        "n_coherences": n_coherences,
        "lam": lam,
        "sampling_mean": sampled.mean,
        "sampling_stderr": sampled.stderr,
        "sampling_samples": sampled.n_samples,
        "sampling_time": sampling_time,
        "stratum_weights": np.array(sampled.stratum_weights),
        "mpo_bond_cap": np.array(OPERATOR_BONDS),
        "mpo_mean": mpo[:, 0],
        "mpo_time": mpo[:, 1],
        "mpo_bond": mpo[:, 2],
        "mpo_fidelity": mpo[:, 3],
        "exact": exact,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--qubits", type=int, nargs="+", default=[10, 20])
    parser.add_argument("--steps", type=int, nargs="+", default=[4, 6])
    parser.add_argument("--observables", nargs="+", default=["Zmid", "Zsum"])
    parser.add_argument("--no-reference", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    print(
        f"{'n':>3} {'L':>2} {'obs':>4} {'noise':>5} {'p':>7} {'lam':>6} | "
        f"{'sampling':>20} {'N':>5} {'time':>7} | "
        + " ".join(f"{'mpo ' + str(b):>16}" for b in OPERATOR_BONDS)
        + f" | {'exact':>9}"
    )
    rows = []
    for nqubits in args.qubits:
        for n_steps in args.steps:
            for kind in args.observables:
                for noise_kind, strength, noise in noise_models():
                    row = run(
                        nqubits,
                        n_steps,
                        kind,
                        noise_kind,
                        strength,
                        noise,
                        not args.no_reference,
                    )
                    rows.append(row)
                    mpo = " ".join(
                        f"{m:+.6f} {t:6.1f}s"
                        for m, t in zip(row["mpo_mean"], row["mpo_time"])
                    )
                    print(
                        f"{nqubits:>3} {n_steps:>2} {kind:>4} {noise_kind[:5]:>5} "
                        f"{strength:>7.0e} {row['lam']:>6.3f} | "
                        f"{row['sampling_mean']:+.6f}+-{row['sampling_stderr']:.1e} "
                        f"{row['sampling_samples']:>5} {row['sampling_time']:6.1f}s | "
                        f"{mpo} | {row['exact']:+.6f}",
                        flush=True,
                    )
                    np.savez(
                        args.output,
                        **{key: np.array([r[key] for r in rows]) for key in row},
                    )
    print(f"\nsaved to {args.output}")


if __name__ == "__main__":
    main()
