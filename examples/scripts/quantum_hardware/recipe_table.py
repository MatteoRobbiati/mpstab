"""HQSMPO recipe: where to cut, and what each cut costs on a device.

Prints the recipe table of two small cases:

1. a hard head (T-like rotations, CNOT bricks) followed by two small-angle
   Trotter steps of the transverse-field Ising model, priced three ways: by
   the two-qubit gate count, string by string under a depolarizing noise model
   with readout errors, and the same with zero-noise extrapolation;
2. spinless fermions on a 3x3 lattice, an interacting Trotter step followed by
   two free ones, with the free tail also priced as a Givens diagonalizer
   synthesised together with the head (``diagonalize="gaussian"``).

Every option is held to the same accuracy ``EPSILON``; the shots column is the
number of device shots each cut needs for it.
"""

import numpy as np
from qibo import Circuit, gates

from mpstab import HQSMPO
from mpstab.models.noise import DepolarizingError, NoiseModel, ReadoutError
from mpstab.qpu.synthesis import CnotLadderSynthesis
from mpstab.qpu.synthesis.utils import head_to_qibo_circuit

GAMMA = 0.018  # signal lost per two-qubit gate, exp(-GAMMA)
EPSILON = 1e-2
READOUT = 0.01


def hard_head_easy_tail(nqubits=6):
    rng = np.random.default_rng(0)
    circuit = Circuit(nqubits)
    for q in range(nqubits):
        circuit.add(gates.H(q))
    for layer in range(4):
        for q in range(nqubits):
            circuit.add(gates.RZ(q, np.pi / 4 * rng.choice([-1, 1])))
        for q in range(layer % 2, nqubits - 1, 2):
            circuit.add(gates.CNOT(q, q + 1))
    for _ in range(2):
        for q in range(nqubits - 1):
            circuit.add(gates.CNOT(q, q + 1))
            circuit.add(gates.RZ(q + 1, 0.04))
            circuit.add(gates.CNOT(q, q + 1))
        for q in range(nqubits):
            circuit.add(gates.RX(q, 0.036))
    return circuit


def fermions(side=3, interacting_steps=1, free_steps=2, hopping=0.25, interaction=0.5):
    """t-V model on a snake-ordered lattice from a Neel state."""
    n = side * side

    def site(r, c):
        return r * side + (c if r % 2 == 0 else side - 1 - c)

    bonds = []
    for r in range(side):
        for c in range(side):
            if c + 1 < side:
                bonds.append(tuple(sorted((site(r, c), site(r, c + 1)))))
            if r + 1 < side:
                bonds.append(tuple(sorted((site(r, c), site(r + 1, c)))))
    degree = np.zeros(n, int)
    for i, j in bonds:
        degree[i] += 1
        degree[j] += 1

    def string(letters):
        out = ["I"] * n
        for q, letter in letters.items():
            out[q] = letter
        return "".join(out)

    def hop(i, j, letter):
        return string({i: letter, j: letter, **{k: "Z" for k in range(i + 1, j)}})

    hops = [
        rotation
        for i, j in bonds
        for rotation in ((hop(i, j, "X"), -hopping), (hop(i, j, "Y"), -hopping))
    ]
    step = (
        hops
        + [(string({i: "Z", j: "Z"}), interaction / 2) for i, j in bonds]
        + [(string({i: "Z"}), -interaction * degree[i] / 2) for i in range(n)]
    )
    rotations = step * interacting_steps + hops * free_steps
    ladder, residual = CnotLadderSynthesis().synthesize(
        [pauli for pauli, _ in rotations], [angle for _, angle in rotations]
    )
    circuit = Circuit(n)
    for r in range(side):
        for c in range(side):
            if (r + c) % 2 == 0:
                circuit.add(gates.X(site(r, c)))
    circuit += head_to_qibo_circuit(ladder + residual, n)
    target = site(side // 2 - 1, side // 2)
    return circuit, "".join("Z" if q == target else "I" for q in range(n))


def section(title):
    print(f"\n{'=' * len(title)}\n{title}\n{'=' * len(title)}")


# 1. Hard head, easy tail.
model = HQSMPO(
    hard_head_easy_tail(),
    max_bond_dimension=2,
    head_synthesis="extraction",
    light_cone=True,
    progress=False,
)
# Two-qubit depolarizing that damps a string by exp(-GAMMA) per CNOT it meets.
noise = NoiseModel().add(DepolarizingError(15 / 16 * (1 - np.exp(-GAMMA))), gates.CNOT)
noise.add(ReadoutError(READOUT))
options = dict(gamma=GAMMA, epsilon=EPSILON, classical_check="bounds")

section("Gate count: Var exp(2 gamma N_2q) / eps^2")
print(model.recipe("IIZIII", **options).summary())

section(f"Per string, depolarizing CNOTs and readout p = {READOUT}")
print(model.recipe("IIZIII", noise=noise, damping="strings", **options).summary())

section("Per string, zero-noise extrapolation at scales (1, 3)")
print(
    model.recipe(
        "IIZIII", noise=noise, damping="strings", mitigation="zne", **options
    ).summary()
)

# 2. Fermions: interacting head, free tail.
circuit, observable = fermions()
model = HQSMPO(
    circuit,
    max_bond_dimension=4,
    head_synthesis="extraction",
    light_cone=True,
    progress=False,
)
section("Fermions 3x3: free tail measured, or diagonalized with the head")
print(
    model.recipe(
        observable,
        gamma=0.005,
        epsilon=EPSILON,
        classical_check="bounds",
        diagonalize="gaussian",
        n_cuts=4,
    ).summary()
)
