"""Time to a target error, from the results of ``benchmark_paulipropagation.py``.

The reference of each case is the density matrix where it ran. Otherwise it
is the MPO at its largest bond, split halfway, accepted only when it moved by
less than ``AGREEMENT`` from the next smaller bond; the table also gives how
far the tightest PauliPropagation setting is from it. Cases without an
accepted reference are skipped and listed. A method reaches an
error ``eps`` at the wall time of its fastest setting within ``eps`` of the
reference (for sampling, whose error is statistical, of its fastest run with
a standard error within ``eps``).

The figure has one panel per scan: time to ``--eps`` against circuit depth,
and against noise strength. The table prints every case.

Run with::

    python examples/scripts/noise/plot_paulipropagation.py results.jsonl --eps 1e-4
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

RED, YELLOW, BLUE = "#FFAEB0", "#FDFFAE", "#AEC0FF"
INK, GRAY = "#211715", "#d9d8d3"
AGREEMENT = 1e-5
STYLES = {
    "mpo": dict(marker="s", markerfacecolor=BLUE, label="mpstab, noisy MPO"),
    "sampling": dict(marker="D", markerfacecolor=YELLOW, label="mpstab, sampling + CV"),
    "pp": dict(marker="o", markerfacecolor=RED, label="PauliPropagation.jl"),
    "dm": dict(marker="v", markerfacecolor=GRAY, label="density matrix"),
}


def load(path):
    cases = {}
    for line in Path(path).read_text().splitlines():
        record = json.loads(line)
        key = (record["n"], record["steps"], record["scale"], record["obs"])
        cases.setdefault(key, {})[record["method"]] = record
    return cases


def reference(methods):
    """``(value, source)`` of a case, or ``(None, reason)``."""
    if "value" in methods.get("dm", {}):
        return methods["dm"]["value"], "dm"
    if "grid" not in methods.get("mpo", {}):
        return None, "no mpo"
    split = max(r["split"] for r in methods["mpo"]["grid"])
    bonds = sorted(
        (r for r in methods["mpo"]["grid"] if r["split"] == split),
        key=lambda r: r["bond"],
    )
    best, previous = bonds[-1], bonds[-2]
    if abs(best["value"] - previous["value"]) > AGREEMENT:
        return None, "mpo not converged in bond"
    pp = [r for r in methods.get("pp", {}).get("grid", []) if r["max_weight"] == "Inf"]
    if not pp:
        return best["value"], "mpo, no pp"
    tightest = min(pp, key=lambda r: r["min_abs_coeff"])
    return best["value"], f"mpo, pp off {abs(tightest['value'] - best['value']):.0e}"


def time_to(methods, method, ref, eps):
    record = methods.get(method, {})
    if method == "dm":
        return record.get("wall_s", np.nan)
    if method == "sampling":
        runs = [r for r in record.get("runs", []) if r["stderr"] <= eps]
        return min((r["wall_s"] for r in runs), default=np.nan)
    grid = [r for r in record.get("grid", []) if abs(r["value"] - ref) <= eps]
    return min((r["wall_s"] for r in grid), default=np.nan)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path)
    parser.add_argument("--eps", type=float, default=1e-4)
    args = parser.parse_args()
    cases = load(args.results)

    rows = []
    print(f"{'case':>28} | {'reference':>18} | " + " ".join(f"{m:>9}" for m in STYLES))
    for key in sorted(cases):
        ref, source = reference(cases[key])
        if ref is None:
            print(f"{str(key):>28} | skipped: {source}")
            continue
        times = {m: time_to(cases[key], m, ref, args.eps) for m in STYLES}
        rows.append((key, times))
        print(
            f"{str(key):>28} | {source:>18} | "
            + " ".join(f"{times[m]:9.3g}" for m in STYLES)
        )

    scans = [
        (
            "steps",
            lambda k: k[0] == 20 and k[2] == 1.0 and k[3] == "ZZ_mid",
            1,
            "steps",
        ),
        (
            "scale",
            lambda k: k[0] == 20 and k[1] == 8 and k[3] == "ZZ_mid",
            2,
            "noise scale",
        ),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, (_, select, column, label) in zip(axes, scans):
        chosen = sorted((k, t) for k, t in rows if select(k))
        x = [k[column] for k, _ in chosen]
        for method, style in STYLES.items():
            y = [t[method] for _, t in chosen]
            if np.all(np.isnan(y)):
                continue
            ax.plot(
                x,
                y,
                linestyle="-",
                color=INK,
                markeredgecolor=INK,
                markersize=8,
                linewidth=1.2,
                **style,
            )
        ax.set_yscale("log")
        ax.set_xlabel(label)
        ax.set_ylabel(rf"time to error $\leq$ {args.eps:g} (s)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].set_xscale("log")
    axes[0].set_title("20 qubits, ZZ middle, noise x1", fontsize=11)
    axes[1].set_title("20 qubits, ZZ middle, 8 steps", fontsize=11)
    axes[0].legend(frameon=False, fontsize=9)
    output = args.results.with_name(args.results.stem + f"_eps{args.eps:g}.png")
    fig.savefig(output, dpi=140)
    print(f"saved to {output}")


if __name__ == "__main__":
    main()
