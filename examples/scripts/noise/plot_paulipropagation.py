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
and against noise strength; with ``--scaling``, against the number of
qubits instead, one panel per noise family and one color per noise
strength. The table prints every case.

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
    "qulacs_dm": dict(marker="v", markerfacecolor=GRAY, label="qulacs density matrix"),
    "dmpo": dict(marker="P", markerfacecolor=YELLOW, label="density MPO, no frame"),
    "aer_mps": dict(marker="X", markerfacecolor=YELLOW, label="Aer MPS trajectories"),
}


def load(path):
    cases = {}
    for line in Path(path).read_text().splitlines():
        record = json.loads(line)
        key = (
            record["n"],
            record["steps"],
            record["scale"],
            record["obs"],
            record.get("noise", "pauli"),
            record.get("circuit", "chain"),
        )
        cases.setdefault(key, {})[record["method"]] = record
    return cases


def reference(methods):
    """``(value, source)`` of a case, or ``(None, reason)``."""
    for exact in ("dm", "qulacs_dm"):
        if "value" in methods.get(exact, {}):
            return methods[exact]["value"], "dm"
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
    if method.endswith("dm"):
        return record.get("wall_s", np.nan)
    if method == "sampling":
        runs = [r for r in record.get("runs", []) if r["stderr"] <= eps]
        return min((r["wall_s"] for r in runs), default=np.nan)
    # Trajectories also need their standard error within eps.
    grid = [
        r
        for r in record.get("grid", [])
        if abs(r["value"] - ref) <= eps and r.get("stderr", 0.0) <= eps
    ]
    return min((r["wall_s"] for r in grid), default=np.nan)


#: Line colors: darker shades of the palette's blue and red, so a line reads
#: on white; markers keep the pastel fill.
LINES = {
    "mpo": dict(color="#5b78d6", fill=BLUE, marker="s", label="mpstab (noisy MPO)"),
    "pp": dict(color="#d0606b", fill=RED, marker="o", label="PauliPropagation.jl"),
    "dm": dict(color="#8c8b86", fill=GRAY, marker="v", label="density matrix"),
}
FAMILIES = {"pauli": "depolarizing (Pauli)", "damping": "amplitude damping"}
SCALES = (0.1, 1.0, 3.0)


#: Floor of the error axis: smaller errors, exact zeros included, sit on it.
ERROR_FLOOR = 1e-12


def errors(methods, ref, source):
    """
    The accuracy of a case: the MPO's error against the reference at bond 64,
    split halfway, and ``sqrt(1 - fidelity)``, which needs no reference: the
    truncations discard that relative norm, so an expectation value moves by
    about that much; the best error PauliPropagation reached within its
    budget.
    """
    grid = methods.get("mpo", {}).get("grid", [])
    standard = [r for r in grid if r["bond"] == 64 and r["split"] == 0.5]
    out = dict(mpo=np.nan, truncation=np.nan, pp=np.nan, dm_reference=source == "dm")
    if standard:
        # Against the MPO at a larger bond the error says nothing: skip it.
        if source == "dm":
            out["mpo"] = abs(standard[0]["value"] - ref)
        out["truncation"] = np.sqrt(max(1.0 - standard[0]["fidelity"], 0.0))
    pp = methods.get("pp", {}).get("grid", [])
    if pp:
        out["pp"] = min(abs(r["value"] - ref) for r in pp)
    return out


def _decorate(ax, widths):
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(widths, [str(w) for w in widths])
    ax.minorticks_off()
    ax.grid(True, which="major", color="#ecebe7", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(labelsize=9)


def _line(ax, points, method, **overrides):
    if not points:
        return
    line = LINES[method]
    n, y = zip(*points)
    style = dict(
        color=line["color"],
        linestyle="-",
        linewidth=2.0,
        marker=line["marker"],
        markersize=7,
        markerfacecolor=line["fill"],
        markeredgecolor=line["color"],
        zorder=3,
    )
    style.update(overrides)
    ax.plot(n, y, **style)


def _box(box, title, chosen, eps, xlabel, unit, times):
    """
    One framed case: time to ``eps`` on top and, below it on the same x, the
    errors: the MPO's against the reference, its truncation estimate
    ``sqrt(1 - fidelity)``, and the best PauliPropagation reached.
    ``chosen`` holds ``(x, times, accuracy)`` sorted by ``x``.
    """
    box.suptitle(title, fontsize=11, fontweight="bold")
    ax, low = box.subplots(
        2, 1, sharex=True, gridspec_kw=dict(height_ratios=[3, 2], hspace=0.05)
    )
    xs = [x for x, _, _ in chosen] or [1]
    for method in LINES:
        points = [(x, t[method]) for x, t, _ in chosen if np.isfinite(t[method])]
        if method == "dm":
            _line(
                ax,
                points,
                method,
                linestyle="--",
                linewidth=1.2,
                markersize=5,
                zorder=2,
            )
        else:
            _line(ax, points, method)
    both = [
        (x, t) for x, t, _ in chosen if np.isfinite(t["mpo"]) and np.isfinite(t["pp"])
    ]
    if both:
        x, t = both[-1]
        ratio = t["pp"] / t["mpo"]
        winner = "mpstab" if ratio > 1 else "PP"
        factor = ratio if ratio > 1 else 1 / ratio
        ax.text(
            0.03,
            0.95,
            f"{x} {unit}: {winner} {factor:.0f}× faster",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=9,
            color=INK,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#d9d8d3"),
        )
    if times:
        ax.set_ylim(min(times) / 2, max(times) * 2)
    _decorate(ax, xs)
    ax.set_ylabel(r"time to $\varepsilon$ (s)", fontsize=9)
    ax.tick_params(labelbottom=False)

    def series(key):
        return [
            (x, max(a[key], ERROR_FLOOR)) for x, _, a in chosen if np.isfinite(a[key])
        ]

    beyond = [x for x, _, a in chosen if not a["dm_reference"]]
    if beyond:
        low.axvspan(min(beyond) * 0.97, max(xs) * 1.1, color="#efede7", zorder=0)
    low.axhline(eps, color="#8c8b86", linewidth=1, linestyle="--", zorder=1)
    _line(low, series("mpo"), "mpo", markersize=6)
    _line(
        low,
        series("truncation"),
        "mpo",
        linestyle=":",
        linewidth=1.6,
        markersize=6,
        markerfacecolor="white",
    )
    _line(low, series("pp"), "pp", markersize=6)
    low.set_ylim(ERROR_FLOOR / 3, 1)
    _decorate(low, xs)
    low.set_yticks([1e-12, 1e-8, 1e-4, 1])
    low.set_ylabel("|error|", fontsize=9)
    low.set_xlabel(xlabel, fontsize=9)


def _legend(fig, eps):
    handles = [
        plt.Line2D(
            [],
            [],
            color=LINES["mpo"]["color"],
            marker="s",
            markerfacecolor=BLUE,
            label=r"mpstab, noisy MPO (errors: $\chi=64$)",
        ),
        plt.Line2D(
            [],
            [],
            color=LINES["mpo"]["color"],
            marker="s",
            linestyle=":",
            markerfacecolor="white",
            label=r"mpstab truncation estimate, $\sqrt{1-\mathrm{fidelity}}$",
        ),
        plt.Line2D(
            [],
            [],
            color=LINES["pp"]["color"],
            marker="o",
            markerfacecolor=RED,
            label="PauliPropagation.jl (errors: tightest setting run)",
        ),
        plt.Line2D(
            [],
            [],
            color=LINES["dm"]["color"],
            marker="v",
            linestyle="--",
            markerfacecolor=GRAY,
            label="density matrix (check)",
        ),
        plt.Line2D(
            [],
            [],
            color="#8c8b86",
            linestyle="--",
            label=rf"target $\varepsilon = {eps:g}$",
        ),
        plt.matplotlib.patches.Patch(
            color="#efede7",
            label=r"no density matrix: reference is the MPO at $\chi=128$",
        ),
    ]
    fig.legend(
        handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=9.5
    )


def _boxes(panels, rows, accuracy, eps, shape, title, output):
    """A grid of framed boxes, one per panel ``(title, select, x, xlabel, unit)``."""
    times = [t[m] for _, t in rows for m in LINES if np.isfinite(t[m])]
    fig = plt.figure(figsize=(4.35 * shape[1], 4.8 * shape[0]), layout="constrained")
    boxes = fig.subfigures(
        *shape,
        wspace=0.03,
        hspace=0.04,
        edgecolor="#cfcdc6",
        linewidth=1.2,
        facecolor="#fcfbf8",
        squeeze=False,
    )
    for box, (name, select, column, xlabel, unit) in zip(boxes.flat, panels):
        chosen = sorted((k[column], t, accuracy[k]) for k, t in rows if select(k))
        _box(box, name, chosen, eps, xlabel, unit, times)
    _legend(fig, eps)
    fig.suptitle(title, fontsize=13)
    fig.savefig(output, dpi=140)


def plot_scaling(rows, accuracy, eps, output):
    """Time to ``eps`` and accuracy against width: noise family by row, strength by column."""
    panels = [
        (
            f"{family_title}, noise ×{scale:g}",
            lambda k, f=family, s=scale: k[4] == f and k[2] == s and k[5] == "chain",
            0,
            "qubits",
            "qubits",
        )
        for family, family_title in FAMILIES.items()
        for scale in SCALES
    ]
    _boxes(
        panels,
        rows,
        accuracy,
        eps,
        (len(FAMILIES), len(SCALES)),
        rf"mpstab vs PauliPropagation.jl, kicked Ising, 6 steps, $ZZ$ in the middle:"
        rf" time to |error| $\leq$ {eps:g} and accuracy",
        output,
    )


#: The stress cases of the benchmark: ``(title, select, x column, label, unit)``.
STRESS = [
    (
        "2D lattice, depolarizing",
        lambda k: k[5] == "square" and k[4] == "pauli",
        0,
        "qubits (4 steps)",
        "qubits",
    ),
    (
        "2D lattice, amplitude damping",
        lambda k: k[5] == "square" and k[4] == "damping",
        0,
        "qubits (4 steps)",
        "qubits",
    ),
    (
        "strong depolarizing, noise ×10",
        lambda k: k[5] == "chain" and k[2] == 10 and k[4] == "pauli",
        0,
        "qubits",
        "qubits",
    ),
    (
        "strong depolarizing, noise ×30",
        lambda k: k[5] == "chain" and k[2] == 30,
        0,
        "qubits",
        "qubits",
    ),
    (
        "strong damping, noise ×10",
        lambda k: k[5] == "chain" and k[2] == 10 and k[4] == "damping",
        0,
        "qubits",
        "qubits",
    ),
    (
        "deep circuits, 10 qubits",
        lambda k: k[5] == "chain" and k[0] == 10 and k[2] == 1 and k[3] == "ZZ_mid",
        1,
        "steps",
        "steps",
    ),
    ("random angles, depolarizing", lambda k: k[5] == "random", 0, "qubits", "qubits"),
    (
        r"global observable $\sum_q Z_q / n$",
        lambda k: k[3] == "Z_avg",
        0,
        "qubits",
        "qubits",
    ),
]


def plot_stress(rows, accuracy, eps, output):
    """Time to ``eps`` and accuracy on the cases chosen to favour PauliPropagation."""
    _boxes(
        STRESS,
        rows,
        accuracy,
        eps,
        (2, 4),
        rf"mpstab vs PauliPropagation.jl on harder cases: time to |error| $\leq$ {eps:g} and accuracy",
        output,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("results", type=Path)
    parser.add_argument("--eps", type=float, default=1e-4)
    parser.add_argument("--scaling", action="store_true")
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    cases = load(args.results)

    rows, accuracy = [], {}
    print(f"{'case':>48} | {'reference':>18} | " + " ".join(f"{m:>9}" for m in STYLES))
    for key in sorted(cases):
        ref, source = reference(cases[key])
        if ref is None:
            print(f"{str(key):>48} | skipped: {source}")
            continue
        times = {m: time_to(cases[key], m, ref, args.eps) for m in STYLES}
        rows.append((key, times))
        accuracy[key] = errors(cases[key], ref, source)
        print(
            f"{str(key):>48} | {source:>18} | "
            + " ".join(f"{times[m]:9.3g}" for m in STYLES)
        )

    if args.scaling or args.stress:
        kind = "scaling" if args.scaling else "stress"
        output = args.results.with_name(
            args.results.stem + f"_{kind}_eps{args.eps:g}.png"
        )
        (plot_scaling if args.scaling else plot_stress)(
            rows, accuracy, args.eps, output
        )
        print(f"saved to {output}")
        return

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
