"""Plot the results of ``benchmark_heisenberg_crossover.py``.

Left: wall time against the fault probability ``lam`` of the light cone, for
the sampling estimator run to its target standard error and for the noisy
Heisenberg MPO at two operator bonds. Right: the error of each, against the
density matrix where there is one and against the MPO at the largest bond
otherwise. Circles are depolarizing noise, squares idle amplitude damping.

Run with::

    python examples/scripts/noise/plot_heisenberg_crossover.py results.npz
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RED, YELLOW, BLUE = "#FFAEB0", "#FDFFAE", "#AEC0FF"
INK = "#211715"
MARKERS = {"depolarizing": "o", "damping": "s"}


def _style(marker, face):
    return dict(
        marker=marker,
        markersize=8,
        markeredgecolor=INK,
        markerfacecolor=face,
        linestyle="none",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path, nargs="+")
    parser.add_argument("--small-bond", type=int, default=16)
    parser.add_argument("--bond", type=int, default=64)
    args = parser.parse_args()
    data = [np.load(path) for path in args.results]

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for d in data:
        caps = list(d["mpo_bond_cap"][0])
        small, large = caps.index(args.small_bond), caps.index(args.bond)
        for i in range(len(d["lam"])):
            lam, marker = d["lam"][i], MARKERS[str(d["noise"][i])]
            exact = d["exact"][i]
            reference = exact if np.isfinite(exact) else d["mpo_mean"][i][-1]
            left.plot(lam, d["sampling_time"][i], **_style(marker, RED))
            left.plot(lam, d["mpo_time"][i][large], **_style(marker, BLUE))
            left.plot(lam, d["mpo_time"][i][small], **_style(marker, YELLOW))
            right.plot(
                lam,
                (
                    max(abs(d["sampling_mean"][i] - exact), d["sampling_stderr"][i])
                    if np.isfinite(exact)
                    else d["sampling_stderr"][i]
                ),
                **_style(marker, RED),
            )
            if np.isfinite(exact):
                right.plot(
                    lam,
                    abs(d["mpo_mean"][i][large] - reference),
                    **_style(marker, BLUE),
                )
            right.plot(
                lam, abs(d["mpo_mean"][i][small] - reference), **_style(marker, YELLOW)
            )

    for ax in (left, right):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"$\lambda$, fault probability in the light cone")
        ax.spines[["top", "right"]].set_visible(False)
    left.set_ylabel("time (s)")
    right.set_ylabel("error")
    right.set_ylim(1e-8, 10)
    handles = [
        plt.Line2D([], [], label="sampling, to target error", **_style("o", RED)),
        plt.Line2D([], [], label=rf"MPO, $\chi = {args.bond}$", **_style("o", BLUE)),
        plt.Line2D(
            [], [], label=rf"MPO, $\chi = {args.small_bond}$", **_style("o", YELLOW)
        ),
        plt.Line2D([], [], label="depolarizing", **_style("o", "white")),
        plt.Line2D([], [], label="+ idle damping", **_style("s", "white")),
    ]
    left.legend(handles=handles, frameon=False, fontsize=9)
    output = args.results[0].with_name(args.results[0].stem + "_crossover.pdf")
    fig.savefig(output)
    fig.savefig(output.with_suffix(".png"), dpi=140)
    print(f"saved to {output}")


if __name__ == "__main__":
    main()
