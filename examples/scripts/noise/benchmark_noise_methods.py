"""Time and accuracy of HSMPO.noisy_expectation on kicked Ising circuits.

Every case runs a kicked Ising chain under noise and records the noisy value
with its standard error, the number of sign patterns evaluated, the weights of
the ``k = 0``, ``k = 1`` and ``k >= 2`` fault strata and the wall time. Two
observables bracket the light cone: ``Z`` on the middle qubit, and the
magnetization ``sum_q Z_q / n``, whose light cone is the whole circuit.

The noise is depolarizing after every gate, ``p`` in ``P_VALUES``, and one
family adds amplitude damping on the idle qubits of every moment. Up to
``REFERENCE_QUBITS`` qubits the same noisy circuit also runs as a qibo density
matrix (:meth:`~mpstab.models.noise.NoiseModel.apply`) for the exact value.

The results go to an ``.npz`` file, one entry per column of the table it
prints; ``plot_noise_methods.py`` draws them.

Run with::

    python examples/scripts/noise/benchmark_noise_methods.py
    python examples/scripts/noise/benchmark_noise_methods.py --qubits 10 20 --steps 4
"""

import argparse
import time
from pathlib import Path

import numpy as np

from mpstab import (
    HSMPO,
    AmplitudeDampingError,
    DepolarizingError,
    NoiseModel,
    pauli_string_to_hamiltonian,
)
from mpstab.models.ansatze import KickedIsing
from mpstab.models.noise.compile import compile_noise

P_VALUES = (1e-4, 1e-3, 5e-3)
DAMPING = (1e-3, 5e-3)
REFERENCE_QUBITS = 10
MAX_BOND = 64
N_SAMPLES = 1000
OUTPUT = Path(__file__).with_name("benchmark_noise_methods.npz")
#: Ways of running noisy_expectation, as keyword arguments; each case runs
#: every selected variant back to back, so they share the machine load.
VARIANTS = {
    "plain": {},
    "fold": {"fold_observable_faults": True},
    "adjoint": {"first_order": "adjoint"},
    "fold+adjoint": {"fold_observable_faults": True, "first_order": "adjoint"},
    "adjoint+cv": {"first_order": "adjoint", "control_variates": True},
}


def kicked_ising(nqubits, n_steps):
    return KickedIsing(
        nqubits=nqubits, n_steps=n_steps, theta_h=0.7, theta_z=0.3, theta_j=0.4
    )


def observable(kind, nqubits):
    """``Z`` on the middle qubit, or the magnetization ``sum_q Z_q / n``."""
    if kind == "Zmid":
        middle = nqubits // 2
        return {"I" * middle + "Z" + "I" * (nqubits - middle - 1): 1.0}
    return {
        "I" * q + "Z" + "I" * (nqubits - q - 1): 1 / nqubits for q in range(nqubits)
    }


def noise_model(kind, strength):
    """Depolarizing after every gate; ``damping`` adds T1 on idle qubits."""
    if kind == "depolarizing":
        return NoiseModel().add(DepolarizingError(strength))
    noise = NoiseModel().add(DepolarizingError(1e-3))
    noise.add_idle(AmplitudeDampingError(strength))
    return noise


def cone_size(hsmpo, noise, terms):
    """Rotations, faults and total fault probability left in the light cone."""
    compiled = compile_noise(hsmpo, noise.events(hsmpo.ansatz.circuit))
    dressed = compiled.dress_observables(list(terms))
    cone = compiled.restricted_to([pauli for pauli, _ in dressed])
    return (
        len(cone.generators),
        len(cone.fault_probs),
        float(cone.fault_probs.sum()),
        len(cone.coherence_weights),
    )


def exact_value(circuit, noise, terms):
    """The same noisy circuit as a qibo density matrix."""
    rho = noise.apply(circuit)().state()
    return sum(
        coefficient * pauli_string_to_hamiltonian(pauli).expectation_from_state(rho)
        for pauli, coefficient in terms.items()
    )


def cases(qubits, steps):
    for nqubits in qubits:
        for n_steps in steps:
            for kind in ("Zmid", "Zsum"):
                for p in P_VALUES:
                    yield nqubits, n_steps, kind, "depolarizing", p
    if REFERENCE_QUBITS in qubits:
        for gamma in DAMPING:
            yield REFERENCE_QUBITS, min(steps), "Zsum", "damping", gamma


def run(nqubits, n_steps, kind, noise_kind, strength, variants, n_samples, reference):
    ansatz = kicked_ising(nqubits, n_steps)
    hsmpo = HSMPO(ansatz, max_bond_dimension=MAX_BOND)
    noise = noise_model(noise_kind, strength)
    terms = observable(kind, nqubits)
    n_rotations, n_faults, lam, n_coherences = cone_size(hsmpo, noise, terms)

    exact, exact_time = np.nan, np.nan
    if reference and nqubits <= REFERENCE_QUBITS:
        start = time.perf_counter()
        exact = float(exact_value(ansatz.circuit, noise, terms))
        exact_time = time.perf_counter() - start
    case = {
        "nqubits": nqubits,
        "n_steps": n_steps,
        "observable": kind,
        "noise": noise_kind,
        "strength": strength,
        "n_rotations": n_rotations,
        "n_faults": n_faults,
        "n_coherences": n_coherences,
        "lam": lam,
        "exact": exact,
        "exact_time": exact_time,
    }

    rows = []
    for variant in variants:
        start = time.perf_counter()
        result = hsmpo.noisy_expectation(
            terms, noise, n_samples=n_samples, seed=0, **VARIANTS[variant]
        )
        elapsed = time.perf_counter() - start
        rows.append(
            {
                "variant": variant,
                **case,
                "mean": result.mean,
                "stderr": result.stderr,
                "n_patterns": result.n_patterns,
                "n_transitions": result.n_transitions,
                "stratum_weights": np.array(result.stratum_weights),
                "min_fidelity": float(np.min(result.fidelities)),
                "operator_bond": result.operator_bond,
                "operator_fidelity": result.operator_fidelity,
                "variance_reduction": result.variance_reduction,
                "n_samples": result.n_samples,
                "time": elapsed,
            }
        )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--qubits", type=int, nargs="+", default=[10, 20, 40])
    parser.add_argument("--steps", type=int, nargs="+", default=[4, 6])
    parser.add_argument("--n-samples", type=int, default=N_SAMPLES)
    parser.add_argument(
        "--variants", nargs="+", choices=list(VARIANTS), default=["plain"]
    )
    parser.add_argument("--no-reference", action="store_true")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    header = (
        f"{'variant':>12} {'n':>3} {'L':>2} {'obs':>4} {'noise':>5} {'p':>7} | {'R':>4} {'F':>5} "
        f"{'lam':>6} | {'mean':>9} {'stderr':>8} {'exact':>9} | {'patt':>5} "
        f"{'k>=2':>7} | {'time':>7} {'t ref':>7}"
    )
    print(header)
    print("-" * len(header))
    rows = []
    for case in cases(args.qubits, args.steps):
        for row in run(*case, args.variants, args.n_samples, not args.no_reference):
            rows.append(row)
            _print(row)
            np.savez(
                args.output, **{key: np.array([r[key] for r in rows]) for key in row}
            )
    print(f"\nsaved to {args.output}")


def _print(row):
    print(
        f"{row['variant']:>12} {row['nqubits']:>3} {row['n_steps']:>2} {row['observable']:>4} "
        f"{row['noise'][:5]:>5} {row['strength']:>7.0e} | "
        f"{row['n_rotations']:>4} {row['n_faults']:>5} {row['lam']:>6.3f} | "
        f"{row['mean']:>+9.5f} {row['stderr']:>8.1e} {row['exact']:>+9.5f} | "
        f"{row['n_patterns']:>5} {row['stratum_weights'][2]:>7.4f} | "
        f"{row['time']:>6.2f}s {row['exact_time']:>6.2f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
