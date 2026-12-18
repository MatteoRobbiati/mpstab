"""
Qrisp's DB-QITE circuits (https://qrisp.eu/reference/Algorithms/QITE.html)
for a mixed-field Ising chain, exported as OpenQASM 2 in the ``rz``, ``rx``,
``cz`` basis for the ``dbqite_on_hardware`` tutorial.

H = -sum_j Z_j Z_{j+1} - 1.05 sum_j X_j + 0.5 sum_j Z_j, open chain, start
|0...0>, one second-order commuting Trotter step per exponential and, at
each DB-QITE step, the duration ``s`` of ``GRID`` with the lowest energy on
Qrisp's statevector, as in arXiv:2412.04554. Qrisp adds ancillas for the reflection
about the current state; they come after the chain qubits in the files.

Runs in a separate environment with ``qrisp`` installed; qrisp is not a
dependency of mpstab.

Example::

    python qrisp_circuits.py --L 6 --steps 3
"""

import argparse
import re

import numpy as np
import sympy as sp
from qrisp import QuantumVariable
from qrisp.operators import X, Z
from qrisp.qite import QITE

GRID = np.linspace(0.01, 0.4, 40)


def hamiltonian(L):
    bonds = sum(-1 * Z(j) * Z(j + 1) for j in range(L - 1))
    fields = sum(-1.05 * X(j) + 0.5 * Z(j) for j in range(L))
    return bonds + fields


def energy(qc, n, Hm, subs):
    """Energy of the chain qubits; the ancillas end in |0>."""
    bound = qc.bind_parameters(subs)
    for _ in range(bound.num_qubits() - n):
        bound.qubits.insert(0, bound.qubits.pop(-1))
    v = bound.statevector_array()[: 2**n]
    v = v / np.linalg.norm(v)
    return float(np.real(v.conj() @ Hm.dot(v)))


def standard_qasm(text):
    """Qrisp's one-register-per-qubit QASM as a single register ``q``."""
    registers = re.findall(r"qreg (\w+)\[1\];", text)
    index = {name: i for i, name in enumerate(registers)}
    lines = ["OPENQASM 2.0;", 'include "qelib1.inc";', f"qreg q[{len(registers)}];"]
    for line in text.splitlines():
        match = re.match(r"(rz|rx)\((.+)\) (\w+)\[0\];", line)
        if match:
            lines.append(f"{match[1]}({match[2]}) q[{index[match[3]]}];")
            continue
        match = re.match(r"cz (\w+)\[0\],(\w+)\[0\];", line)
        if match:
            lines.append(f"cz q[{index[match[1]]}],q[{index[match[2]]}];")
    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--L", type=int, default=6)
    p.add_argument("--steps", type=int, default=3)
    a = p.parse_args()
    H = hamiltonian(a.L)

    def exp_H(qv, t):
        H.trotterization(order=2, method="commuting")(qv, t, 1)

    def U0(qv):
        pass

    theta = sp.Symbol("theta")
    chosen = [theta]
    Hm = H.to_sparse_matrix()
    for k in range(1, a.steps + 1):
        qv = QuantumVariable(a.L)
        QITE(qv, U0, exp_H, chosen, k, method="GC")
        compiled = qv.qs.compile()
        energies = [energy(compiled, a.L, Hm, {theta: s}) for s in GRID]
        best = float(GRID[int(np.argmin(energies))])
        chosen.insert(-1, best)
        qc = compiled.bind_parameters({theta: best}).transpile(
            basis_gates=["cz", "rz", "rx"]
        )
        path = f"qrisp_circuits/mixed_ising_L{a.L}_k{k}.qasm"
        with open(path, "w") as f:
            f.write(standard_qasm(qc.qasm()))
        print(
            f"{path}: s={best:.3f} E={min(energies):.6f}, {qc.num_qubits()} "
            f"qubits, {qc.count_ops().get('cz', 0)} CZ"
        )


if __name__ == "__main__":
    main()
