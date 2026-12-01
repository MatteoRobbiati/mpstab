"""
Qrisp's DB-QITE (https://qrisp.eu/reference/Algorithms/QITE.html), set up as
in the reference code of arXiv:2412.04554 (github.com/renezander90/DB-QITE,
``QITE_experiments.ipynb`` and ``run_QITE.py``): open Heisenberg chain,
second-order commuting Trotterization with two steps of ``t / 10``, singlet
warm start, ``s_k`` the best of ``linspace(0.01, 1.5, 20)``, energies from
statevectors. Records the wall time of every step (circuit construction,
compilation and the 20 trial statevectors) and the energies.

Runs in a separate environment with ``qrisp`` installed; qrisp is not a
dependency of mpstab. The tutorial reads the results from qrisp_benchmark.json.

Example::

    python qrisp_benchmark.py --L 8 10 12 14 16 18 --steps 5 --out qrisp_benchmark.jsonl
"""

import argparse
import json
import time

import networkx as nx
import numpy as np
import sympy as sp
from qrisp import QuantumVariable
from qrisp.operators import X, Y, Z
from qrisp.qite import QITE
from qrisp.vqe.problems.heisenberg import create_heisenberg_init_function

ALPHA = 10
GRID = np.linspace(0.01, 1.5, 20)


def statevector(qc, n, subs=None):
    bqc = qc.bind_parameters(subs) if subs is not None else qc
    for _ in range(bqc.num_qubits() - n):
        bqc.qubits.insert(0, bqc.qubits.pop(-1))
    v = bqc.statevector_array()[: 2**n]
    return v / np.linalg.norm(v)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--L", type=int, nargs="+", default=[8, 10, 12])
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--max-step-time", type=float, default=1800.0)
    p.add_argument("--out", default="results/qrisp.jsonl")
    a = p.parse_args()
    with open(a.out, "a") as f:
        for L in a.L:
            G = nx.Graph()
            G.add_edges_from([(k, (k + 1) % L) for k in range(L - 1)])
            H = sum((X(i) * X(j) + Y(i) * Y(j) + Z(i) * Z(j)) for i, j in G.edges())
            Hm = H.to_sparse_matrix()

            def exp_H(qv, t):
                H.trotterization(order=2, method="commuting")(qv, t / ALPHA, 2)

            U0 = create_heisenberg_init_function(nx.maximal_matching(G))
            theta = sp.Symbol("theta")
            chosen = [theta]
            qv = QuantumVariable(L)
            U0(qv)
            v = statevector(qv.qs.compile(), L)
            energy = float(np.real(v.conj() @ Hm.dot(v)))
            f.write(json.dumps(dict(L=L, k=0, s=0.0, E=energy, time=0.0)) + "\n")
            f.flush()
            print(f"qrisp L={L} k=0: E={energy:.6f}", flush=True)
            for k in range(1, a.steps + 1):
                t0 = time.perf_counter()
                qv = QuantumVariable(L)
                QITE(qv, U0, exp_H, chosen, k, method="GC")
                qc = qv.qs.compile()
                t_compile = time.perf_counter() - t0
                energies = []
                for s in GRID:
                    v = statevector(qc, L, {theta: s})
                    energies.append(float(np.real(v.conj() @ Hm.dot(v))))
                best = int(np.argmin(energies))
                chosen.insert(-1, float(GRID[best]))
                t_step = time.perf_counter() - t0
                tqc = qc.bind_parameters({theta: GRID[best]}).transpile(
                    basis_gates=["cz", "u"]
                )
                ops = tqc.count_ops()
                row = dict(
                    L=L,
                    k=k,
                    s=float(GRID[best]),
                    E=energies[best],
                    time=t_step,
                    t_compile=t_compile,
                    cz=int(ops.get("cz", 0)),
                    depth=int(tqc.depth()),
                )
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(
                    f"qrisp L={L} k={k}: E={energies[best]:.6f} s={row['s']:.4f} "
                    f"t={t_step:.1f}s (compile {t_compile:.1f}s) CZ={row['cz']} "
                    f"depth={row['depth']}",
                    flush=True,
                )
                if t_step > a.max_step_time:
                    break


if __name__ == "__main__":
    main()
