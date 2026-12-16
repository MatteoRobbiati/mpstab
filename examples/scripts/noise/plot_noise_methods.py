"""Plot the results of ``benchmark_noise_methods.py``.

Left: wall time against the total fault probability ``lam`` in the light cone.
Right: weight of the sampled ``k >= 2`` stratum against ``lam``. One color per
width, circles for ``Z`` on the middle qubit and squares for the
magnetization; the amplitude-damping cases are drawn hollow.

Run with::

    python examples/scripts/noise/plot_noise_methods.py benchmark_noise_methods.npz
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RED, YELLOW, BLUE = "#FFAEB0", "#FDFFAE", "#AEC0FF"
INK = "#211715"
MARKERS = {"Zmid": "o", "Zsum": "s"}


def _style(marker, face):
    return dict(
        marker=marker,
        markersize=8,
        markeredgecolor=INK,
        markerfacecolor=face,
        linestyle="none",
    )


def _marker(marker, face, label):
    return plt.Line2D([], [], label=label, **_style(marker, face))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path)
    args = parser.parse_args()
    data = np.load(args.results)

    widths = sorted(set(data["nqubits"].tolist()))
    colors = dict(zip(widths, [RED, YELLOW, BLUE]))
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for i in range(len(data["nqubits"])):
        damping = data["noise"][i] == "damping"
        face = "none" if damping else colors[int(data["nqubits"][i])]
        style = _style(MARKERS[str(data["observable"][i])], face)
        left.plot(data["lam"][i], data["time"][i], **style)
        right.plot(data["lam"][i], data["stratum_weights"][i][2], **style)

    for ax in (left, right):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"$\lambda$, fault probability in the light cone")
        ax.spines[["top", "right"]].set_visible(False)
    left.set_ylabel("time (s)")
    right.set_ylabel(r"weight of $k \geq 2$")

    handles = [_marker("o", colors[n], f"n = {n}") for n in widths]
    handles += [
        _marker("o", "white", "Z middle"),
        _marker("s", "white", "magnetization"),
    ]
    handles.append(_marker("s", "none", "+ idle damping (hollow)"))
    left.legend(handles=handles, frameon=False, fontsize=9)
    output = args.results.with_suffix(".pdf")
    fig.savefig(output)
    print(f"saved to {output}")


if __name__ == "__main__":
    main()
