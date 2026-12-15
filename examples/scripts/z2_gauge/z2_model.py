"""
The Z2 lattice gauge theory in 2+1 dimensions and its toric-code Clifford frame.

The model is the pure-gauge Hamiltonian of Vallée et al., arXiv:2610.06272,
Eq. (35), on the links of an ``nx x ny`` square lattice of vertices with open
boundaries:

    H = -f sum_e X_e - h sum_p Z Z Z Z,

with ``X_e`` the electric term on link ``e`` and ``Z Z Z Z`` the magnetic term
on the four links of plaquette ``p``. Physical states obey Gauss's law,
``G_v = prod_{e at v} X_e = +1`` on every vertex ``v``.

The plaquettes ``B_p`` and the stars ``G_v`` (all but one, whose star is the
product of the others) are as many independent, commuting Pauli strings as
there are links: they fix a single stabilizer state, the toric code, which is
the ground state for ``h -> infinity``. :meth:`Lattice.toric_code_frame`
builds the Clifford circuit ``C`` that prepares it from ``|0...0>``, with
``C Z_k C^dag`` equal to one plaquette or one star for every qubit ``k``.

Used by the tutorial ``examples/notebooks/optimization/z2_gauge_theory.ipynb``
and by ``benchmark.py`` in this folder.
"""

import numpy as np
import scipy.sparse as sparse
import stim
from qibo import Circuit, gates
from scipy.sparse.linalg import eigsh

from mpstab.engines import StimEngine
from mpstab.pauli import PAULI_MATRICES

#: The qibo gate of each one-qubit stim gate.
_ONE_QUBIT_GATES = {
    "H": gates.H,
    "S": gates.S,
    "S_DAG": gates.SDG,
    "X": gates.X,
    "Y": gates.Y,
    "Z": gates.Z,
}
#: The qibo gate of each two-qubit stim gate.
_TWO_QUBIT_GATES = {"CX": gates.CNOT, "CZ": gates.CZ, "SWAP": gates.SWAP}


class Lattice:
    """
    The links, plaquettes and vertices of an ``nx x ny`` vertex lattice.

    Links are the qubits, numbered row by row: the horizontal links of a row,
    then the vertical links above it, a snake through the lattice as in the
    MPS calculations of arXiv:2610.06272. A horizontal link is
    ``("h", x, y)``, from vertex ``(x, y)`` to ``(x + 1, y)``; a vertical one
    ``("v", x, y)``, from ``(x, y)`` to ``(x, y + 1)``.

    Args:
        nx: vertices along x.
        ny: vertices along y.
    """

    def __init__(self, nx: int, ny: int):
        self.nx, self.ny = nx, ny
        self.links = []
        for y in range(ny):
            self.links += [("h", x, y) for x in range(nx - 1)]
            if y < ny - 1:
                self.links += [("v", x, y) for x in range(nx)]
        self.index = {link: qubit for qubit, link in enumerate(self.links)}
        self.nqubits = len(self.links)
        self.plaquettes = [(c, r) for r in range(ny - 1) for c in range(nx - 1)]
        #: The vertex whose star is left out: it is the product of the others.
        self.dropped_vertex = (nx - 1, ny - 1)
        self.vertices = [
            (x, y)
            for y in range(ny)
            for x in range(nx)
            if (x, y) != self.dropped_vertex
        ]

    def plaquette_links(self, c: int, r: int) -> list:
        """The four links around plaquette ``(c, r)``, lower-left corner ``(c, r)``."""
        return [("h", c, r), ("h", c, r + 1), ("v", c, r), ("v", c + 1, r)]

    def vertex_links(self, x: int, y: int) -> list:
        """The two to four links that meet at vertex ``(x, y)``."""
        candidates = [("h", x - 1, y), ("h", x, y), ("v", x, y - 1), ("v", x, y)]
        return [link for link in candidates if link in self.index]

    def pauli(self, letter: str, links: list) -> str:
        """The Pauli string with ``letter`` on ``links`` and ``I`` elsewhere."""
        chars = ["I"] * self.nqubits
        for link in links:
            chars[self.index[link]] = letter
        return "".join(chars)

    def hamiltonian(self, f: float, h: float) -> dict:
        """
        ``-f sum_e X_e - h sum_p ZZZZ`` as a ``{pauli_string: coefficient}`` map.

        Args:
            f: electric coupling.
            h: magnetic coupling.
        """
        terms = {self.pauli("X", [link]): -f for link in self.links}
        for c, r in self.plaquettes:
            terms[self.pauli("Z", self.plaquette_links(c, r))] = -h
        return terms

    def gauss_penalty(self, strength: float) -> dict:
        """
        ``-strength * sum_v G_v``: every vertex with a static charge
        (``G_v = -1``) costs ``2 * strength`` more than the physical sector.

        Args:
            strength: the penalty per vertex.
        """
        return {
            self.pauli("X", self.vertex_links(x, y)): -strength
            for x, y in self.vertices
        }

    def toric_code_frame(self) -> tuple[Circuit, list]:
        """
        The Clifford circuit that prepares the toric code from ``|0...0>``.

        Qubit ``k`` of the frame stands for one plaquette or one vertex: the
        circuit ``C`` maps ``Z_k`` to that plaquette's ``B_p`` or that vertex's
        ``G_v``, and ``X_k`` to a destabilizer, a Pauli string that
        anticommutes with that stabilizer only:

        - for a plaquette, ``X`` on the vertical links from it to the left
          edge of the lattice;
        - for a vertex, ``Z`` on a path from it to the dropped vertex, times
          the plaquettes needed to commute with the plaquette destabilizers.

        With these choices the electric term ``X_e`` becomes ``X X`` on the
        two plaquettes next to ``e`` (or ``X`` on one, at the edge) times
        ``Z`` on some vertex qubits. Plaquette and vertex qubits alternate row
        by row, so the dressed terms stay local along the chain.

        Returns:
            The qibo circuit, and for each qubit of the frame its role,
            ``("p", c, r)`` or ``("v", x, y)``.
        """
        roles = []
        for y in range(self.ny):
            roles += [
                ("v", x, y) for x in range(self.nx) if (x, y) != self.dropped_vertex
            ]
            if y < self.ny - 1:
                roles += [("p", c, y) for c in range(self.nx - 1)]

        stabilizers, destabilizers = [], []
        for kind, a, b in roles:
            if kind == "p":
                stabilizers.append(self.pauli("Z", self.plaquette_links(a, b)))
                destabilizers.append(
                    self.pauli("X", [("v", j, b) for j in range(a + 1)])
                )
            else:
                stabilizers.append(self.pauli("X", self.vertex_links(a, b)))
                path = [("h", j, b) for j in range(a, self.nx - 1)]
                path += [("v", self.nx - 1, k) for k in range(b, self.ny - 1)]
                destabilizers.append(self.pauli("Z", path))
        stabilizers = [stim.PauliString(p) for p in stabilizers]
        destabilizers = [stim.PauliString(p) for p in destabilizers]
        for k, role in enumerate(roles):
            if role[0] != "v":
                continue
            for q, other in enumerate(roles):
                if other[0] == "p" and not destabilizers[k].commutes(destabilizers[q]):
                    destabilizers[k] *= stabilizers[q]

        tableau = stim.Tableau.from_conjugated_generators(
            xs=destabilizers, zs=stabilizers
        )
        return stim_to_qibo(tableau.to_circuit("elimination"), self.nqubits), roles


def stim_to_qibo(circuit: stim.Circuit, nqubits: int) -> Circuit:
    """
    A stim Clifford circuit as a qibo circuit.

    Args:
        circuit: stim circuit of ``H``, ``S``, ``S_DAG``, Pauli, ``CX``, ``CZ``
            and ``SWAP`` gates.
        nqubits: circuit width.

    Raises:
        ValueError: on any other gate.
    """
    qibo_circuit = Circuit(nqubits)
    for instruction in circuit.flattened():
        targets = [target.value for target in instruction.targets_copy()]
        if instruction.name in _ONE_QUBIT_GATES:
            for qubit in targets:
                qibo_circuit.add(_ONE_QUBIT_GATES[instruction.name](qubit))
        elif instruction.name in _TWO_QUBIT_GATES:
            for control, target in zip(targets[::2], targets[1::2]):
                qibo_circuit.add(_TWO_QUBIT_GATES[instruction.name](control, target))
        else:
            raise ValueError(f"Unsupported stim gate {instruction.name}.")
    return qibo_circuit


def dressed_terms(terms: dict, circuit: Circuit) -> dict:
    """
    ``C^dag P C`` for every term: the Hamiltonian the MPS of an HSMPO with
    Clifford circuit ``C`` sees.

    Args:
        terms: ``{pauli_string: coefficient}`` map.
        circuit: a Clifford qibo circuit.
    """
    dressed = {}
    images = StimEngine().backpropagate_many(terms, circuit)
    for (pauli, sign), coefficient in zip(images, terms.values()):
        dressed[pauli] = dressed.get(pauli, 0.0) + sign * coefficient
    return dressed


def plaquette_hamiltonian(terms: dict, circuit: Circuit, roles: list) -> dict:
    """
    The dressed Hamiltonian with every vertex qubit in ``|0>`` (Gauss's law),
    on the plaquette qubits alone: a transverse-field Ising model, the dual
    of the gauge theory.

    Args:
        terms: the gauge-theory Hamiltonian.
        circuit: the toric-code frame of :meth:`Lattice.toric_code_frame`.
        roles: the frame's qubit roles.

    Raises:
        AssertionError: if a dressed term flips a vertex qubit.
    """
    plaquettes = [k for k, role in enumerate(roles) if role[0] == "p"]
    vertices = [k for k, role in enumerate(roles) if role[0] == "v"]
    reduced = {}
    for pauli, coefficient in dressed_terms(terms, circuit).items():
        assert all(pauli[k] in "IZ" for k in vertices), pauli
        key = "".join(pauli[k] for k in plaquettes)
        reduced[key] = reduced.get(key, 0.0) + coefficient
    return reduced


def exact_energy(terms: dict) -> float:
    """
    The lowest eigenvalue of a Pauli sum, from its sparse matrix.

    Args:
        terms: ``{pauli_string: coefficient}`` map on up to about 20 qubits.
    """
    total = 0
    for pauli, coefficient in terms.items():
        matrix = sparse.identity(1, format="csr")
        for letter in pauli:
            matrix = sparse.kron(matrix, PAULI_MATRICES[letter], format="csr")
        total = total + coefficient * matrix
    if total.shape[0] <= 64:
        return float(np.linalg.eigvalsh(total.toarray())[0])
    return float(eigsh(total, k=1, which="SA")[0][0])
