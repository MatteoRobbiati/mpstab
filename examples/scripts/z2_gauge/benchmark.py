"""
DMRG on the Z2 lattice gauge theory, with and without the toric-code frame.

For each lattice, coupling and bond dimension, runs ``minimize_expectation``
on the same Hamiltonian (gauge theory plus Gauss-law penalty) twice, on
:class:`~mpstab.engines.TenpyEngine`:

- ``plain``: an HSMPO with no Clifford gates, so the MPS lives on the links,
  as in a standard DMRG calculation; it starts from ``|+...+>``, the ground
  state at ``h = 0``;
- ``frame``: an HSMPO whose Clifford part prepares the toric code; it starts
  from ``|0...0>``, the toric code itself, the ground state at ``h -> inf``.

The error is relative to the exact ground energy when the dual Ising model has
at most 16 qubits, and to the lowest energy found otherwise.

The plot shows the error against the bond dimension and, for every target
error, the shortest run that reaches it. Run the scan, then plot it::

    python benchmark.py run --lattices 4x4,5x5,6x6 --out z2_benchmark.jsonl
    python benchmark.py plot z2_benchmark.jsonl --out z2_benchmark.png

Larger lattices (the 7x8 of arXiv:2610.06272 has 97 links) need a few GB of
memory at bond dimension 256 and above.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from qibo import Circuit, gates
from z2_model import Lattice, exact_energy, plaquette_hamiltonian

from mpstab import HSMPO
from mpstab.engines import TenpyEngine

sys.path.append(str(Path(__file__).resolve().parents[2]))  # examples/, plot style
from plotting import COLORS, set_style  # noqa: E402

#: Gauss-law penalty per vertex.
PENALTY = 2.0
#: Largest dual model solved exactly, in qubits.
MAX_EXACT_QUBITS = 16
#: Bond dimensions of the warm-up sweeps before the target one.
RAMP = (8, 16, 32, 64, 128, 256, 512)
#: Target errors of the time-to-accuracy plot.
TARGETS = np.logspace(-2, -14, 121)


def simulators(lattice: Lattice, frame: Circuit) -> dict:
    """The two HSMPOs: no Clifford gates on ``|+...+>``, and the toric-code frame."""
    plus = Circuit(lattice.nqubits)
    for qubit in range(lattice.nqubits):
        plus.add(gates.H(qubit))
    return {
        "plain": HSMPO(
            Circuit(lattice.nqubits),
            initial_state=plus,
            tn_engine=TenpyEngine(),
            progress=False,
        ),
        "frame": HSMPO(frame, tn_engine=TenpyEngine(), progress=False),
    }


def run(args):
    out = open(args.out, "a")
    for shape in args.lattices.split(","):
        nx, ny = (int(v) for v in shape.split("x"))
        lattice = Lattice(nx, ny)
        frame, roles = lattice.toric_code_frame()
        for h in (float(v) for v in args.h.split(",")):
            hamiltonian = {
                **lattice.hamiltonian(1.0, h),
                **lattice.gauss_penalty(PENALTY),
            }
            exact = None
            if len(lattice.plaquettes) <= MAX_EXACT_QUBITS:
                exact = exact_energy(plaquette_hamiltonian(hamiltonian, frame, roles))
            for chi in (int(v) for v in args.chis.split(",")):
                for mode, simulator in simulators(lattice, frame).items():
                    start = time.perf_counter()
                    result = simulator.minimize_expectation(
                        hamiltonian,
                        bond_dims=[b for b in RAMP if b < chi] + [chi],
                        cutoff=1e-12,
                        tol=1e-10,
                        max_sweeps=args.max_sweeps,
                        verbosity=0,
                    )
                    row = {
                        "lattice": shape,
                        "links": lattice.nqubits,
                        "h": h,
                        "chi": chi,
                        "mode": mode,
                        "energy": result["energy"],
                        "exact": exact,
                        "time": time.perf_counter() - start,
                        "sweeps": len(result["energy_history"]),
                        "bond": simulator.tn_engine.bond_dimension(
                            result["ground_state"]
                        ),
                    }
                    out.write(json.dumps(row) + "\n")
                    out.flush()
                    print(
                        f"{shape} h={h:<4} chi={chi:<4} {mode:5}  E={row['energy']:.10f}"
                        f"  {row['time']:7.1f} s  {row['sweeps']:2d} sweeps"
                    )


def plot(args):
    rows = [json.loads(line) for line in open(args.results)]
    lattices = sorted({r["lattice"] for r in rows}, key=lambda s: int(s.split("x")[0]))
    couplings = sorted({r["h"] for r in rows})
    reference = {}
    for r in rows:
        key = (r["lattice"], r["h"])
        best = min(reference.get(key, np.inf), r["energy"])
        reference[key] = r["exact"] if r["exact"] is not None else best

    set_style()
    figure, axes = plt.subplots(
        2, len(lattices), figsize=(5 * len(lattices), 9), squeeze=False
    )
    styles = {"plain": (COLORS["red"], "o"), "frame": (COLORS["blue"], "s")}
    lines = ["-", "--", ":", "-."]
    for column, shape in enumerate(lattices):
        for h, line in zip(couplings, lines):
            for mode, (color, marker) in styles.items():
                series = sorted(
                    (
                        r
                        for r in rows
                        if r["lattice"] == shape and r["h"] == h and r["mode"] == mode
                    ),
                    key=lambda r: r["chi"],
                )
                if not series:
                    continue
                ref = reference[(shape, h)]
                errors = [max((r["energy"] - ref) / abs(ref), 1e-16) for r in series]
                label = f"{mode}, h={h:g}"
                axes[0, column].loglog(
                    [r["chi"] for r in series],
                    errors,
                    line,
                    marker=marker,
                    color=color,
                    label=label,
                )
                # The shortest run that reaches each target error.
                reach = [
                    min(
                        (r["time"] for r, e in zip(series, errors) if e <= target),
                        default=np.nan,
                    )
                    for target in TARGETS
                ]
                axes[1, column].plot(
                    TARGETS,
                    reach,
                    line,
                    drawstyle="steps-post",
                    color=color,
                    label=label,
                )
        links = next(r["links"] for r in rows if r["lattice"] == shape)
        axes[0, column].set_title(f"{shape} vertices, {links} links")
        axes[0, column].set_xscale("log", base=2)
        axes[0, column].set_xlabel(r"Bond dimension $\chi$")
        axes[1, column].set_xscale("log")
        axes[1, column].set_yscale("log")
        axes[1, column].invert_xaxis()  # more accurate to the right
        axes[1, column].set_xlabel("Target relative error")
    axes[0, 0].set_ylabel("Relative energy error")
    axes[1, 0].set_ylabel("Wall time to reach it [s]")
    axes[0, -1].legend(fontsize=10)
    figure.savefig(args.out)
    print(f"saved {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="run the scan, appending to --out")
    run_parser.add_argument("--lattices", default="4x4,5x5,6x6")
    run_parser.add_argument("--h", default="1,3,6")
    run_parser.add_argument("--chis", default="8,16,32,64,128")
    run_parser.add_argument("--max-sweeps", type=int, default=40)
    run_parser.add_argument("--out", default="z2_benchmark.jsonl")
    plot_parser = commands.add_parser("plot", help="plot a scan")
    plot_parser.add_argument("results")
    plot_parser.add_argument("--out", default="z2_benchmark.png")
    args = parser.parse_args()
    run(args) if args.command == "run" else plot(args)


if __name__ == "__main__":
    main()
