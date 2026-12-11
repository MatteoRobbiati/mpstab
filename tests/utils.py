import random

import numpy as np
from qibo import Circuit, gates, hamiltonians
from qibo.backends import Backend, construct_backend, get_backend
from qibo.symbols import X, Y, Z

from mpstab.engines import QuimbEngine

# jax is an optional backend: jax_x64 needs it, nothing else here does.
try:
    import jax
    import jax.experimental
except ImportError:
    jax = None
from mpstab.hamiltonians import pauli_string_to_hamiltonian
from mpstab.pauli import pauli_matrix

DEFAULT_REPLACEMENT_PROBABILITY = 0.75
DEFAULT_MAX_BD = 128
DEFAULT_RNG_SEED = 42
DEFAULT_ATOL = 1e-6


def set_rng_seed(seed: int = DEFAULT_RNG_SEED):
    """Set all the RNG seeds."""
    backend = get_backend()
    backend.set_seed(seed)
    random.seed(seed)
    np.random.seed(seed)


def construct_test_circuit(
    nqubits: int = 5,
    rng_seed: int = 42,
    is_clifford: bool = False,
) -> Circuit:
    set_rng_seed(rng_seed)

    circ = Circuit(nqubits)
    [circ.add(gates.H(q)) for q in range(nqubits)]
    for q in range(nqubits):
        if np.random.uniform(0, 1) < 0.5:
            circ.add(gates.CZ(q % nqubits, (q + 1) % nqubits))
        if np.random.uniform(0, 1) < 0.5:
            if is_clifford:
                theta = np.random.choice(np.arange(-2, 3)) * (np.pi / 2)
            else:
                theta = np.random.uniform(-np.pi, np.pi)
            circ.add(gates.RY(q=q, theta=theta))

    return circ


def ghz_circuit(nqubits):
    """Prepare the GHZ circuit."""
    circ = Circuit(nqubits)
    circ.add(gates.H(0))
    for q in range(nqubits - 1):
        circ.add(gates.CNOT(q, q + 1))
    return circ


def expectation_with_qibo(mpstab_ansatz, observable_str):
    """
    Take an mpstab ansatz and an observable string and compute the
    corresponding expectation value using qibo facilities.
    """
    if len(observable_str) >= 20:
        raise ValueError(
            f"Please consider lighten the test, this function is using statevector simulation, which can be really slow for the provided {len(observable_str)} problem"
        )

    qibo_ham = pauli_string_to_hamiltonian(observable_str)
    return qibo_ham.expectation_from_state(mpstab_ansatz.circuit().state())


def construct_symbolic_hamiltonian(
    nqubits: int,
    rng_seed: int = DEFAULT_RNG_SEED,
    n_terms: int = 5,
    qibo_backend: Backend = None,
):
    """Construct a random symbolic hamiltonian."""

    set_rng_seed(rng_seed)

    if qibo_backend is None:
        qibo_backend = construct_backend("numpy")

    symbols = [X, Y, Z]
    ham_form = 0

    for _ in range(n_terms):
        coeff = np.random.uniform(0.5, 2.0)
        # Pick 1 or 2 random qubits for this term
        target_qubits = np.random.choice(range(nqubits), size=2, replace=False)
        paulis = np.random.choice(symbols, size=2)

        # Construct term: e.g. 1.2 * X(0) * Z(3)
        term = (
            coeff * paulis[0](int(target_qubits[0])) * paulis[1](int(target_qubits[1]))
        )
        ham_form += term

    # Add a constant shift to test completeness
    constant_shift = 0.5
    ham_form += constant_shift

    return hamiltonians.SymbolicHamiltonian(
        nqubits=nqubits, form=ham_form, backend=qibo_backend
    )


def dense_expectation(state, pauli: str) -> float:
    """``<state|pauli|state>`` on a dense statevector."""
    state = np.asarray(state)
    return float(np.real(np.vdot(state, pauli_matrix(pauli) @ state)))


def rotation_unitary(generator: str, angle: float) -> np.ndarray:
    """Dense ``exp(-i angle/2 G)`` for a Pauli string ``G``."""
    return np.cos(angle / 2) * np.eye(2 ** len(generator)) - 1j * np.sin(
        angle / 2
    ) * pauli_matrix(generator)


def small_entangled_circuit(nqubits: int = 4) -> Circuit:
    """H layer + CZ chain + seeded RY layer: yields multi-qubit dressed rotations."""
    set_rng_seed()
    circ = Circuit(nqubits)
    for q in range(nqubits):
        circ.add(gates.H(q))
    for q in range(nqubits - 1):
        circ.add(gates.CZ(q, q + 1))
    for q in range(nqubits):
        circ.add(gates.RY(q, theta=float(np.random.uniform(0.1, 1.2))))
    return circ


def folded_mpo(base: str, generators, angles, max_bond=None):
    """A Pauli MPO conjugated by Pauli rotations, as HQSMPO folds a tail."""
    engine = QuimbEngine()
    mpo = engine.pauli_mpo(base)
    for generator, angle in zip(generators, angles):
        mpo = engine.conjugate_operator(mpo, generator, angle, max_bond)
    return mpo


def magic_gates(ansatz):
    """The ansatz's non-Clifford gates, with nothing replaced by a Clifford."""
    (gates_, _), _ = ansatz.partitionate_circuit(
        replacement_probability=0.0, replacement_method="closest"
    )
    return gates_


def jax_x64():
    """
    A context running jax in double precision, on whichever API the installed
    jax has: ``jax.enable_x64`` (current releases) or
    ``jax.experimental.enable_x64`` (0.4 to 0.7).
    """
    if hasattr(jax, "enable_x64"):
        return jax.enable_x64(True)
    return jax.experimental.enable_x64(True)


def surface_code_plaquettes(distance: int):
    """
    The stabilizers of the rotated surface code of ``distance`` as
    ``(letter, qubits)``: data qubits on a grid, ``(row, col) -> distance * row
    + col``; X and Z plaquettes in a checkerboard, the weight-2 X ones on the
    top and bottom edges, the weight-2 Z ones on the left and right edges.
    """
    plaquettes = []
    for row in range(-1, distance):
        for col in range(-1, distance):
            letter = "X" if (row + col) % 2 == 0 else "Z"
            qubits = [
                distance * r + c
                for r in (row, row + 1)
                for c in (col, col + 1)
                if 0 <= r < distance and 0 <= c < distance
            ]
            on_top_or_bottom = row in (-1, distance - 1)
            if len(qubits) == 4 or (
                len(qubits) == 2 and on_top_or_bottom == (letter == "X")
            ):
                plaquettes.append((letter, qubits))
    return plaquettes


def surface_code_trotter(distance: int, steps: int, dt: float = 0.5):
    """
    ``steps`` Trotter steps of ``H(s) = -(1 - s) sum_q X_q - s sum_j S_j`` on
    the rotated surface code, from ``|+...+>``, at ``s = (t - 1/2) / steps``:
    the field, then every plaquette as a CNOT ladder around an RZ.

    Returns:
        ``(circuit, observable)``, the observable the Z plaquette closest to the
        centre of the grid.
    """
    nqubits = distance * distance
    plaquettes = surface_code_plaquettes(distance)
    circuit = Circuit(nqubits)
    for qubit in range(nqubits):
        circuit.add(gates.H(qubit))
    for step in range(steps):
        s = (step + 0.5) / steps
        for qubit in range(nqubits):
            circuit.add(gates.RX(qubit, -2 * dt * (1 - s)))
        for letter, qubits in plaquettes:
            ladder = list(zip(qubits, qubits[1:]))
            basis = [gates.H(qubit) for qubit in qubits] if letter == "X" else []
            circuit.add(basis)
            circuit.add([gates.CNOT(a, b) for a, b in ladder])
            circuit.add(gates.RZ(qubits[-1], -2 * dt * s))
            circuit.add([gates.CNOT(a, b) for a, b in reversed(ladder)])
            circuit.add([gate.__class__(*gate.qubits) for gate in basis])
    centre = (distance - 1) / 2
    _, central = min(
        (plaquette for plaquette in plaquettes if plaquette[0] == "Z"),
        key=lambda plaquette: sum(
            (q // distance - centre) ** 2 + (q % distance - centre) ** 2
            for q in plaquette[1]
        ),
    )
    observable = "".join("Z" if q in central else "I" for q in range(nqubits))
    return circuit, observable


def tv_fermion_rotations(side: int, steps: int, tdt: float = 0.25, vdt: float = 0.5):
    """
    Trotterized t-V fermions on a ``side x side`` lattice, Jordan-Wigner along
    a snake, as Pauli rotations ``(string, angle)`` (``exp(-i angle P / 2)``,
    first applied first), with the density observable ``Z`` on a central site.

    Returns:
        ``(rotations, observable, nqubits)``.
    """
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
    degree = [0] * n
    for i, j in bonds:
        degree[i] += 1
        degree[j] += 1

    def label(letters):
        return "".join(letters.get(q, "I") for q in range(n))

    def hop(i, j, a):
        return label({i: a, j: a, **{k: "Z" for k in range(i + 1, j)}})

    step = []
    for i, j in bonds:
        step += [(hop(i, j, "X"), -tdt), (hop(i, j, "Y"), -tdt)]
    step += [(label({i: "Z", j: "Z"}), vdt / 2) for i, j in bonds]
    step += [(label({i: "Z"}), -vdt * degree[i] / 2) for i in range(n)]
    observable = label({site(side // 2 - 1, side // 2): "Z"})
    return step * steps, observable, n
